# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Audio recording and silence-detection module for TuxVox.

Provides the :class:`Recorder` class which captures 16 kHz mono float32
microphone audio via ``sounddevice``, optionally emits live audio chunks and
RMS levels for streaming preview / auto-stop on silence, and persists captured
audio to a temporary WAV file via ``soundfile``.
"""

from __future__ import annotations

import gc
import os
import tempfile
import threading
from typing import Callable

import numpy as np
import sounddevice as sd
import soundfile as sf

from tuxvox.logger import logger


class SilenceDetector:
    """Detect trailing silence after speech onset using chunk RMS energy.

    Waits until at least one chunk exceeds *rms_threshold* (speech onset) so
    that recording does not auto-stop before the user begins speaking. Once
    speech has been detected, continuous silence lasting at least
    *silence_duration_sec* fires *on_silence_timeout* once.
    """

    def __init__(
        self,
        silence_duration_sec: float = 2.0,
        rms_threshold: float = 0.015,
        on_silence_timeout: Callable[[], None] | None = None,
    ) -> None:
        self._silence_duration_sec = max(0.3, float(silence_duration_sec))
        self._rms_threshold = max(0.001, float(rms_threshold))
        self._on_silence_timeout = on_silence_timeout
        self._speech_detected = False
        self._silent_elapsed = 0.0
        self._triggered = False

    def reset(self) -> None:
        """Reset detector state for a new recording session."""
        self._speech_detected = False
        self._silent_elapsed = 0.0
        self._triggered = False

    @property
    def speech_detected(self) -> bool:
        return self._speech_detected

    @property
    def silent_elapsed(self) -> float:
        return self._silent_elapsed

    @property
    def triggered(self) -> bool:
        return self._triggered

    def process_chunk(self, rms: float, chunk_duration_sec: float) -> bool:
        """Update silence state with a new audio chunk's RMS level.

        Returns:
            ``True`` on the exact call that triggers the silence timeout,
            otherwise ``False``.
        """
        if self._triggered or chunk_duration_sec <= 0.0:
            return False

        if rms >= self._rms_threshold:
            self._speech_detected = True
            self._silent_elapsed = 0.0
            return False

        if not self._speech_detected:
            return False

        self._silent_elapsed += chunk_duration_sec
        if self._silent_elapsed >= self._silence_duration_sec:
            self._triggered = True
            if self._on_silence_timeout is not None:
                try:
                    self._on_silence_timeout()
                except Exception as exc:
                    logger.error("SilenceDetector callback failed: %s", exc)
            return True

        return False


class Recorder:
    """Captures audio from a microphone and persists it as a WAV file."""

    # ------------------------------------------------------------------
    # Class / static helpers
    # ------------------------------------------------------------------

    @staticmethod
    def list_devices() -> list[dict]:
        """Return a list of available audio *input* devices."""
        devices: list[dict] = []
        try:
            all_devs = sd.query_devices()
        except Exception:
            logger.exception("Failed to query audio devices")
            return devices

        for idx, dev in enumerate(all_devs):
            max_in: int = dev.get("max_input_channels", 0)  # type: ignore[union-attr]
            if max_in > 0:
                devices.append(
                    {
                        "index": idx,
                        "name": dev["name"],  # type: ignore[index]
                        "channels": max_in,
                    }
                )

        logger.debug("Found %d input device(s)", len(devices))
        return devices

    @staticmethod
    def resolve_device(device: int | str | None) -> int | str | None:
        """Resolve a device setting (name or index) to a sounddevice input index.

        Prioritises exact name match among input devices so that saved device
        names persist across system reboots when numeric indices change.
        """
        if device is None or (isinstance(device, str) and device.lower() == "default"):
            return None

        if isinstance(device, int):
            return device

        if isinstance(device, str):
            for dev in Recorder.list_devices():
                if dev["name"] == device:
                    return dev["index"]

            try:
                return int(device)
            except ValueError:
                pass

        return device

    # ------------------------------------------------------------------
    # Instance lifecycle
    # ------------------------------------------------------------------

    def __init__(self) -> None:
        """Initialise the recorder with empty state."""
        self._stream: sd.InputStream | None = None
        self._buffer: list[np.ndarray] = []
        self._buf_lock = threading.Lock()
        self._sample_rate: int = 16_000
        self._temp_path: str | None = None

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def start(
        self,
        device: int | str | None = None,
        sample_rate: int = 16_000,
        chunk_callback: Callable[[np.ndarray], None] | None = None,
        level_callback: Callable[[float, float], None] | None = None,
    ) -> None:
        """Begin capturing audio from the given device.

        Args:
            device: Device index (int), device name (str), or ``None`` /
                ``'default'`` to use the system default input device.
            sample_rate: Sampling rate in Hz (default 16 000 Hz).
            chunk_callback: Optional callback receiving each 1-D float32 mono
                audio chunk as it arrives.
            level_callback: Optional callback receiving ``(rms, duration_sec)``
                for each incoming chunk (used for silence detection / meters).
        """
        if self._stream is not None:
            raise RuntimeError("Recording is already in progress — call stop() first.")

        resolved_device = self.resolve_device(device)
        self._sample_rate = sample_rate
        with self._buf_lock:
            self._buffer = []

        def _audio_callback(
            indata: np.ndarray,
            frames: int,  # noqa: ARG001
            time_info: object,  # noqa: ARG001
            status: sd.CallbackFlags,
        ) -> None:
            if status:
                logger.warning("Audio callback status: %s", status)
            chunk = indata.copy()
            with self._buf_lock:
                self._buffer.append(chunk)

            mono = chunk[:, 0] if chunk.ndim > 1 else chunk
            if level_callback is not None and mono.size > 0:
                rms = float(np.sqrt(np.mean(mono**2)))
                dur = float(mono.shape[0]) / float(sample_rate)
                try:
                    level_callback(rms, dur)
                except Exception as exc:
                    logger.debug("level_callback error: %s", exc)

            if chunk_callback is not None and mono.size > 0:
                try:
                    chunk_callback(mono)
                except Exception as exc:
                    logger.debug("chunk_callback error: %s", exc)

        try:
            self._stream = sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=resolved_device,
                callback=_audio_callback,
            )
            self._stream.start()
            logger.info(
                "Recording started (device=%s [resolved=%s], rate=%d Hz)",
                device if device is not None else "default",
                resolved_device if resolved_device is not None else "default",
                sample_rate,
            )
        except Exception as exc:
            self._stream = None
            with self._buf_lock:
                self._buffer = []
            logger.error("Failed to open audio stream: %s", exc)
            raise OSError(f"Could not open audio input device: {exc}") from exc

    def get_audio_snapshot(self) -> np.ndarray:
        """Return a 1-D float32 copy of all audio captured so far."""
        with self._buf_lock:
            if not self._buffer:
                return np.empty(0, dtype=np.float32)
            audio = np.concatenate(self._buffer, axis=0)
        if audio.ndim > 1:
            return audio[:, 0].astype(np.float32, copy=False)
        return audio.astype(np.float32, copy=False)

    def stop(self) -> str:
        """Stop recording and write captured audio to a temporary WAV file."""
        if self._stream is None:
            raise RuntimeError("No recording in progress — call start() first.")

        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            logger.exception("Error while stopping audio stream")
        finally:
            self._stream = None

        with self._buf_lock:
            if not self._buffer:
                raise RuntimeError("Recording buffer is empty — no audio was captured.")
            audio_data: np.ndarray = np.concatenate(self._buffer, axis=0)

        duration_s = len(audio_data) / self._sample_rate
        logger.info(
            "Recording stopped — %.2f s of audio captured (%d samples)",
            duration_s,
            len(audio_data),
        )

        self._temp_path = tempfile.mktemp(suffix=".wav", prefix="sf_audio_")
        try:
            sf.write(self._temp_path, audio_data, self._sample_rate)
            logger.info("Audio written to %s", self._temp_path)
        except Exception as exc:
            logger.error("Failed to write WAV file: %s", exc)
            raise

        return self._temp_path

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def cleanup(self) -> None:
        """Delete the temporary WAV file and release memory."""
        if self._temp_path and os.path.isfile(self._temp_path):
            try:
                os.remove(self._temp_path)
                logger.info("Deleted temp file: %s", self._temp_path)
            except OSError:
                logger.exception("Could not delete temp file: %s", self._temp_path)
        else:
            logger.debug("No temp file to delete (path=%s)", self._temp_path)

        self._temp_path = None
        with self._buf_lock:
            self._buffer = []
        logger.debug("Buffer cleared")

        gc.collect()
        logger.debug("gc.collect() called")

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_recording(self) -> bool:
        """Return ``True`` if the recorder is actively capturing audio."""
        return self._stream is not None

    @property
    def duration(self) -> float:
        """Return the current recording duration in seconds."""
        with self._buf_lock:
            if not self._buffer:
                return 0.0
            total_samples = sum(chunk.shape[0] for chunk in self._buffer)
        return total_samples / self._sample_rate
