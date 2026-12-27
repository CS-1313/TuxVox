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

"""Unified ONNX speech-to-text engine for TuxVox (Parakeet + Whisper via sherpa-onnx).

Supports:
  - NVIDIA Parakeet (110M TDT, Unified 0.6B true streaming + offline, TDT 0.6B v3 Multilingual)
  - OpenAI Whisper ONNX (Tiny, Tiny.en, Base, Small, Large-v3-Turbo Quantized)
  - Speech Memory Lifecycle: Cold Start / Dump (default) and Keep Warm with Idle Timeout
  - Live Streaming Preview (true online streaming for Parakeet Unified, rolling preview +
    final accuracy pass for offline models)
  - Contraction- and hyphen-safe punctuation stripping before Catchwords
"""

from __future__ import annotations

import gc
import os
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from tuxvox.logger import logger
from tuxvox.models import (
    ModelManager,
    SpeechModelSpec,
    get_speech_model_spec,
    resolve_speech_model_id,
)

# ------------------------------------------------------------------
# Data classes
# ------------------------------------------------------------------


@dataclass
class WordInfo:
    """Timing and confidence metadata for a single word."""

    word: str
    start: float
    end: float
    probability: float


@dataclass
class TranscriptionResult:
    """Container for the output of a speech transcription run."""

    text: str
    words: list[WordInfo] = field(default_factory=list)
    duration: float = 0.0
    language: str = ""


# ------------------------------------------------------------------
# Audio helpers (pure soundfile + numpy, zero ffmpeg)
# ------------------------------------------------------------------


def resample_to_16k(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Resample a 1-D float32 mono waveform to 16 kHz if needed."""
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono[:, 0]
    if sample_rate == 16_000 or mono.size == 0:
        return np.ascontiguousarray(mono, dtype=np.float32)

    target_len = max(1, int(round(mono.shape[0] * (16_000.0 / float(sample_rate)))))
    x_old = np.linspace(0.0, 1.0, num=mono.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    resampled = np.interp(x_new, x_old, mono).astype(np.float32)
    return np.ascontiguousarray(resampled, dtype=np.float32)


def load_audio_16k_mono(audio_path: str) -> np.ndarray:
    """Read an audio file via ``soundfile`` and return 16 kHz mono float32 samples."""
    import soundfile as sf

    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    return resample_to_16k(data[:, 0], int(sr))


def chunk_audio_for_whisper(
    samples: np.ndarray,
    sample_rate: int = 16_000,
    max_chunk_sec: float = 28.0,
    search_window_sec: float = 4.0,
) -> list[np.ndarray]:
    """Split long audio into silence-aware <=28s windows for Whisper ONNX.

    Whisper ONNX encoders accept at most 30 seconds of audio per call.
    Splitting near the lowest-energy 100 ms frame inside ``[24s, 28s]``
    avoids clipping mid-word on long dictations.
    """
    mono = np.asarray(samples, dtype=np.float32)
    max_samples = int(max_chunk_sec * sample_rate)
    if mono.size <= max_samples:
        return [mono] if mono.size > 0 else []

    frame_len = max(1, int(0.1 * sample_rate))  # 100 ms frames
    search_samples = int(min(search_window_sec, max_chunk_sec * 0.5) * sample_rate)

    chunks: list[np.ndarray] = []
    start = 0
    total = mono.size

    while start < total:
        end = start + max_samples
        if end >= total:
            chunks.append(mono[start:total])
            break

        win_start = max(start + frame_len, end - search_samples)
        best_split = end
        best_energy = float("inf")

        for pos in range(win_start, end - frame_len + 1, frame_len):
            frame = mono[pos : pos + frame_len]
            energy = float(np.mean(frame * frame))
            if energy < best_energy:
                best_energy = energy
                best_split = pos + frame_len // 2

        chunks.append(mono[start:best_split])
        start = best_split

    return chunks


# ------------------------------------------------------------------
# Contraction- and hyphen-safe punctuation stripping
# ------------------------------------------------------------------

# Matches:
#   - leading/standalone apostrophes/hyphens not preceded by \w
#   - trailing/standalone apostrophes/hyphens not followed by \w
#   - any non-word, non-whitespace character other than apostrophe or hyphen
_STRIP_PUNCT_RE = re.compile(r"(?<!\w)['’\-]+|['’\-]+(?!\w)|[^\w\s'’\-]")
_DASH_SEPARATORS_RE = re.compile(r"[—–]+|-{2,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_CATCHWORD_BOUNDARY_PUNCT = r"[.,!?;:…—–\-]"


def _is_pure_punctuation(text: str) -> bool:
    """Return ``True`` only when every character is real Unicode punctuation (not emojis/symbols)."""
    return bool(text) and all(unicodedata.category(ch).startswith("P") for ch in text)


def strip_punctuation_safe(text: str) -> str:
    """Strip punctuation while preserving contractions and hyphenated words.

    Examples:
        - ``"That's a well-known fact!"`` -> ``"That's a well-known fact"``
        - ``"Dr. Smith said: 'It works!'"`` -> ``"Dr Smith said It works"``
        - ``"Wait—really--yes!"`` -> ``"Wait really yes"``
    """
    if not text:
        return ""
    # Replace em-dash / en-dash / multi-hyphen separators with spaces first
    cleaned = _DASH_SEPARATORS_RE.sub(" ", text)
    cleaned = _STRIP_PUNCT_RE.sub("", cleaned)
    # Collapse redundant horizontal whitespace per line while preserving newlines
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in cleaned.splitlines()]
    return "\n".join(lines).strip()


# ------------------------------------------------------------------
# Streaming Session
# ------------------------------------------------------------------


class StreamingSession:
    """Live streaming dictation session for Test Field.

    - For true streaming models (``Parakeet Unified 0.6B``), feeds audio chunks
      incrementally into ``sherpa_onnx.OnlineRecognizer`` for instant partials.
    - For offline models (``Parakeet 110M``, ``Parakeet TDT 0.6B v3``,
      ``Whisper``), decodes periodic rolling previews while recording and runs
      a final full-buffer accuracy pass on :meth:`finish`.
    """

    def __init__(
        self,
        transcriber: Transcriber,
        spec: SpeechModelSpec,
        recognizer: Any,
        language: str | None = None,
    ) -> None:
        self._transcriber = transcriber
        self._spec = spec
        self._recognizer = recognizer
        self._language = language
        self._lock = threading.Lock()
        self._chunks: list[np.ndarray] = []
        self._online_stream: Any = None
        self._finished = False
        self._last_text = ""

        if spec.backend == "nemo_parakeet_unified_online":
            self._online_stream = recognizer.create_stream()

    @property
    def is_true_streaming(self) -> bool:
        return self._spec.backend == "nemo_parakeet_unified_online"

    def feed_chunk(self, samples: np.ndarray, sample_rate: int = 16_000) -> str | None:
        """Feed a live audio chunk into the session.

        For true streaming models, returns the latest partial transcript string
        immediately. For offline models, buffers the chunk and returns ``None``
        (call :meth:`decode_preview` on a background timer).
        """
        if self._finished:
            return None

        mono = resample_to_16k(samples, sample_rate)
        if mono.size == 0:
            return None

        with self._lock:
            self._chunks.append(mono)
            if self._online_stream is not None:
                self._online_stream.accept_waveform(16_000, mono)
                while self._recognizer.is_ready(self._online_stream):
                    self._recognizer.decode_stream(self._online_stream)
                text = self._extract_online_text(self._online_stream)
                self._last_text = text
                return text

        return None

    def decode_preview(self) -> str:
        """Decode a live preview from buffered audio (used for offline models)."""
        if self._finished:
            return self._last_text

        with self._lock:
            if self._online_stream is not None:
                return self._last_text
            if not self._chunks:
                return ""
            audio = np.concatenate(self._chunks, axis=0)

        # Avoid wasting CPU on tiny <0.35s slivers
        if audio.size < int(0.35 * 16_000):
            return self._last_text

        # For Whisper live preview, decode the full buffer if <=28s, or the
        # latest 28s tail for snappy preview updates (final pass decodes all).
        if self._spec.backend == "whisper_offline" and audio.size > int(28.0 * 16_000):
            preview_audio = audio[-int(28.0 * 16_000) :]
        else:
            preview_audio = audio

        try:
            text, _lang = self._transcriber._decode_offline_array(
                self._recognizer, self._spec, preview_audio
            )
            self._last_text = text
            return text
        except Exception as exc:
            logger.debug("Live preview decode skipped: %s", exc)
            return self._last_text

    def finish(
        self,
        punctuation: bool = True,
        catchwords_mode: bool = False,
        catchwords: list[dict] | None = None,
    ) -> TranscriptionResult:
        """Finalize the streaming session and run the final accuracy pass."""
        t0 = time.monotonic()
        with self._lock:
            if self._finished:
                return TranscriptionResult(text=self._last_text, duration=0.0)
            self._finished = True
            chunks = list(self._chunks)
            online_stream = self._online_stream
            self._online_stream = None

        detected_lang = self._language or (
            "en" if self._spec.language_mode == "english_only" else ""
        )
        raw_text = ""

        try:
            if online_stream is not None:
                # Pad 0.4s trailing silence so the streaming encoder flushes final tokens
                tail_silence = np.zeros(int(0.4 * 16_000), dtype=np.float32)
                online_stream.accept_waveform(16_000, tail_silence)
                online_stream.input_finished()
                while self._recognizer.is_ready(online_stream):
                    self._recognizer.decode_stream(online_stream)
                raw_text = self._extract_online_text(online_stream)
            elif chunks:
                full_audio = np.concatenate(chunks, axis=0)
                raw_text, detected = self._transcriber._decode_offline_array(
                    self._recognizer, self._spec, full_audio
                )
                if detected:
                    detected_lang = detected

            final_text = Transcriber.apply_postprocessing(
                text=raw_text.strip(),
                words=[],
                punctuation=punctuation,
                catchwords_mode=catchwords_mode,
                catchwords=catchwords,
            )
            elapsed = time.monotonic() - t0
            logger.info(
                'Transcription complete (%.2fs): "%s"',
                elapsed,
                final_text[:120] + ("…" if len(final_text) > 120 else ""),
            )
            return TranscriptionResult(
                text=final_text,
                words=[],
                duration=elapsed,
                language=detected_lang,
            )
        finally:
            self._chunks.clear()
            self._transcriber._finish_lifecycle_turn()

    def abort(self) -> None:
        """Abort a streaming session cleanly without running final inference."""
        with self._lock:
            self._finished = True
            self._online_stream = None
            self._chunks.clear()
        self._transcriber._finish_lifecycle_turn()

    def _extract_online_text(self, stream: Any) -> str:
        res = self._recognizer.get_result(stream)
        if isinstance(res, str):
            return res.strip()
        return str(getattr(res, "text", "")).strip()


# ------------------------------------------------------------------
# Unified ONNX Transcriber
# ------------------------------------------------------------------


class Transcriber:
    """Unified Parakeet + Whisper ONNX transcriber with configurable memory lifecycle."""

    def __init__(
        self,
        model_manager: ModelManager | None = None,
        num_threads: int | None = None,
        lifecycle_mode: str = "cold_start",
        idle_timeout_sec: int = 300,
    ) -> None:
        self._model_manager = model_manager or ModelManager()
        cpu_count = os.cpu_count() or 2
        self._num_threads = num_threads or max(1, min(4, cpu_count // 2 or 1))

        self._lock = threading.RLock()
        self._recognizer: Any = None
        self._loaded_model_id: str | None = None
        self._loaded_language: str | None = None
        self._lifecycle_mode: str = lifecycle_mode
        self._idle_timeout_sec: int = max(15, int(idle_timeout_sec))
        self._idle_timer: threading.Timer | None = None
        self._on_unload_callback: Callable[[], None] | None = None

    # ------------------------------------------------------------------
    # Lifecycle management
    # ------------------------------------------------------------------

    @property
    def model_manager(self) -> ModelManager:
        return self._model_manager

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._recognizer is not None

    @property
    def loaded_model_id(self) -> str | None:
        with self._lock:
            return self._loaded_model_id

    def set_on_unload_callback(self, callback: Callable[[], None] | None) -> None:
        """Register an optional callback invoked whenever a resident model unloads."""
        self._on_unload_callback = callback

    def configure_lifecycle(self, mode: str, idle_timeout_sec: int = 300) -> None:
        """Update speech memory lifecycle (``'cold_start'`` or ``'keep_warm'``)."""
        with self._lock:
            self._lifecycle_mode = "keep_warm" if mode == "keep_warm" else "cold_start"
            self._idle_timeout_sec = max(15, int(idle_timeout_sec))
            if self._lifecycle_mode == "cold_start":
                self.unload()
            elif self._recognizer is not None:
                self._schedule_idle_unload()

    def unload(self) -> None:
        """Explicitly unload any cached recognizer and reclaim RAM."""
        was_loaded = False
        with self._lock:
            self._cancel_idle_timer()
            if self._recognizer is not None:
                was_loaded = True
                self._recognizer = None
                self._loaded_model_id = None
                self._loaded_language = None
        if was_loaded:
            gc.collect()
            logger.info("Speech model unloaded. gc.collect() called.")
            if self._on_unload_callback is not None:
                try:
                    self._on_unload_callback()
                except Exception as exc:
                    logger.debug("on_unload callback error: %s", exc)

    def _cancel_idle_timer(self) -> None:
        if self._idle_timer is not None:
            self._idle_timer.cancel()
            self._idle_timer = None

    def _schedule_idle_unload(self) -> None:
        self._cancel_idle_timer()
        timer = threading.Timer(self._idle_timeout_sec, self._on_idle_timeout)
        timer.daemon = True
        timer.start()
        self._idle_timer = timer

    def _on_idle_timeout(self) -> None:
        logger.info("Speech model idle timeout reached (%ds) — unloading.", self._idle_timeout_sec)
        self.unload()

    def _finish_lifecycle_turn(self) -> None:
        with self._lock:
            if self._lifecycle_mode == "keep_warm" and self._recognizer is not None:
                self._schedule_idle_unload()
                return
        self.unload()

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------

    @staticmethod
    def _effective_language(spec: SpeechModelSpec, language: str | None) -> str:
        """Resolve the effective language code for *spec*."""
        if spec.language_mode == "english_only":
            return "en"
        if spec.language_mode == "multilingual_auto":
            return ""
        if not language or language == "auto":
            return ""
        return language

    def preload(
        self,
        model_name: str,
        language: str | None = None,
        download_callback: Callable[[int, int, str], None] | None = None,
    ) -> tuple[SpeechModelSpec, Any]:
        """Ensure *model_name* is downloaded and loaded into memory.

        Returns:
            ``(spec, recognizer)`` ready for inference.
        """
        model_id = resolve_speech_model_id(model_name)
        spec = get_speech_model_spec(model_id)
        eff_lang = self._effective_language(spec, language)

        with self._lock:
            self._cancel_idle_timer()
            if (
                self._recognizer is not None
                and self._loaded_model_id == spec.id
                and (spec.backend != "whisper_offline" or self._loaded_language == eff_lang)
            ):
                logger.debug("Reusing warm speech model: %s", spec.name)
                return spec, self._recognizer

            # Unload previous model if switching models/languages
            if self._recognizer is not None:
                self._recognizer = None
                self._loaded_model_id = None
                self._loaded_language = None
                gc.collect()

        # Download if missing (outside lock so downloads don't block other queries)
        files = self._model_manager.resolve_speech_model_files(spec.id)
        if files is None:
            self._model_manager.download_speech_model(
                spec.id,
                progress_callback=download_callback,
            )
            files = self._model_manager.resolve_speech_model_files(spec.id)
            if files is None:
                raise RuntimeError(f"Speech model '{spec.name}' files could not be resolved.")

        logger.info("Loading ONNX speech model: %s (%s)...", spec.name, spec.backend)
        t_start = time.monotonic()

        recognizer = self._build_recognizer(spec, files, eff_lang)
        elapsed = time.monotonic() - t_start
        logger.info("Speech model '%s' loaded in %.2fs", spec.name, elapsed)

        with self._lock:
            self._recognizer = recognizer
            self._loaded_model_id = spec.id
            self._loaded_language = eff_lang
            if self._lifecycle_mode == "keep_warm":
                self._schedule_idle_unload()

        return spec, recognizer

    def _build_recognizer(
        self,
        spec: SpeechModelSpec,
        files: dict[str, str],
        effective_language: str,
    ) -> Any:
        """Instantiate the matching ``sherpa_onnx`` recognizer."""
        import sherpa_onnx

        if spec.backend == "whisper_offline":
            return sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=files["encoder"],
                decoder=files["decoder"],
                tokens=files["tokens"],
                language=effective_language,
                task="transcribe",
                num_threads=self._num_threads,
                provider="cpu",
                decoding_method="greedy_search",
            )

        if spec.backend == "nemo_transducer_offline":
            return sherpa_onnx.OfflineRecognizer.from_transducer(
                encoder=files["encoder"],
                decoder=files["decoder"],
                joiner=files["joiner"],
                tokens=files["tokens"],
                num_threads=self._num_threads,
                provider="cpu",
                decoding_method="greedy_search",
                model_type="nemo_transducer",
            )

        if spec.backend == "nemo_parakeet_unified_online":
            return sherpa_onnx.OnlineRecognizer.from_transducer(
                encoder=files["encoder"],
                decoder=files["decoder"],
                joiner=files["joiner"],
                tokens=files["tokens"],
                num_threads=self._num_threads,
                sample_rate=16_000,
                feature_dim=80,
                decoding_method="greedy_search",
                provider="cpu",
            )

        raise RuntimeError(f"Unsupported speech backend: {spec.backend}")

    # ------------------------------------------------------------------
    # Public transcription API
    # ------------------------------------------------------------------

    def create_streaming_session(
        self,
        model_name: str,
        language: str | None = None,
        download_callback: Callable[[int, int, str], None] | None = None,
    ) -> StreamingSession:
        """Preload *model_name* and start a live :class:`StreamingSession`."""
        spec, recognizer = self.preload(
            model_name=model_name,
            language=language,
            download_callback=download_callback,
        )
        return StreamingSession(
            transcriber=self,
            spec=spec,
            recognizer=recognizer,
            language=self._effective_language(spec, language),
        )

    def transcribe(
        self,
        audio_path: str,
        model_name: str,
        language: str | None = None,
        punctuation: bool = True,
        catchwords_mode: bool = False,
        catchwords: list[dict] | None = None,
        download_callback: Callable[[int, int, str], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe an audio file using the selected ONNX speech model."""
        samples = load_audio_16k_mono(audio_path)
        return self.transcribe_samples(
            samples=samples,
            sample_rate=16_000,
            model_name=model_name,
            language=language,
            punctuation=punctuation,
            catchwords_mode=catchwords_mode,
            catchwords=catchwords,
            download_callback=download_callback,
        )

    def transcribe_samples(
        self,
        samples: np.ndarray,
        sample_rate: int = 16_000,
        model_name: str = "whisper-base",
        language: str | None = None,
        punctuation: bool = True,
        catchwords_mode: bool = False,
        catchwords: list[dict] | None = None,
        download_callback: Callable[[int, int, str], None] | None = None,
    ) -> TranscriptionResult:
        """Transcribe an in-memory waveform using the selected ONNX speech model."""
        mono = resample_to_16k(samples, sample_rate)
        spec: SpeechModelSpec | None = None

        try:
            spec, recognizer = self.preload(
                model_name=model_name,
                language=language,
                download_callback=download_callback,
            )

            logger.info("Transcription started (%s).", spec.name)
            t_start = time.monotonic()

            if spec.backend == "nemo_parakeet_unified_online":
                raw_text = self._decode_online_full_buffer(recognizer, mono)
                detected_lang = "en"
            else:
                raw_text, detected_lang = self._decode_offline_array(recognizer, spec, mono)

            elapsed = time.monotonic() - t_start
            final_text = self.apply_postprocessing(
                text=raw_text.strip(),
                words=[],
                punctuation=punctuation,
                catchwords_mode=catchwords_mode,
                catchwords=catchwords,
            )

            logger.info(
                'Transcription complete (%.2fs): "%s"',
                elapsed,
                final_text[:120] + ("…" if len(final_text) > 120 else ""),
            )

            return TranscriptionResult(
                text=final_text,
                words=[],
                duration=elapsed,
                language=detected_lang or self._effective_language(spec, language),
            )

        except MemoryError:
            name = spec.name if spec else model_name
            logger.critical(
                "Out of memory while using model '%s'. Try a smaller model or free system RAM.",
                name,
            )
            raise MemoryError(
                f"Insufficient memory to run speech model '{name}'. "
                "Please switch to a smaller model (e.g. Parakeet 110M or Whisper Tiny)."
            ) from None

        except Exception:
            logger.exception("Error during ONNX transcription")
            raise

        finally:
            self._finish_lifecycle_turn()

    # ------------------------------------------------------------------
    # Internal decoding helpers
    # ------------------------------------------------------------------

    def _decode_online_full_buffer(self, recognizer: Any, samples: np.ndarray) -> str:
        """Decode a complete 16 kHz mono buffer via ``OnlineRecognizer``."""
        if samples.size == 0:
            return ""
        stream = recognizer.create_stream()
        # Feed in 0.5s chunks for steady memory usage, then flush tail silence
        step = 8_000
        for start in range(0, samples.size, step):
            stream.accept_waveform(16_000, samples[start : start + step])
            while recognizer.is_ready(stream):
                recognizer.decode_stream(stream)
        tail = np.zeros(int(0.4 * 16_000), dtype=np.float32)
        stream.accept_waveform(16_000, tail)
        stream.input_finished()
        while recognizer.is_ready(stream):
            recognizer.decode_stream(stream)
        res = recognizer.get_result(stream)
        if isinstance(res, str):
            return res.strip()
        return str(getattr(res, "text", "")).strip()

    def _decode_offline_array(
        self,
        recognizer: Any,
        spec: SpeechModelSpec,
        samples: np.ndarray,
    ) -> tuple[str, str]:
        """Decode a 16 kHz mono array via ``OfflineRecognizer``."""
        if samples.size == 0:
            return "", ""

        chunks = (
            chunk_audio_for_whisper(samples, sample_rate=16_000)
            if spec.backend == "whisper_offline"
            else [samples]
        )

        texts: list[str] = []
        detected_lang = ""

        for chunk in chunks:
            if chunk.size == 0:
                continue
            stream = recognizer.create_stream()
            stream.accept_waveform(16_000, chunk)
            recognizer.decode_stream(stream)
            res = stream.result
            part = str(getattr(res, "text", "")).strip()
            if part:
                texts.append(part)
            lang = str(getattr(res, "lang", "")).strip()
            if lang and not detected_lang:
                detected_lang = lang

        return " ".join(texts).strip(), detected_lang

    # ------------------------------------------------------------------
    # Post-processing (Contraction-Safe Punctuation Stripping + Catchwords)
    # ------------------------------------------------------------------

    @staticmethod
    def apply_postprocessing(
        text: str,
        words: list[WordInfo],
        punctuation: bool = True,
        catchwords_mode: bool = False,
        catchwords: list[dict] | None = None,
    ) -> str:
        """Apply contraction-safe punctuation stripping followed by Catchwords."""
        if not punctuation:
            text = strip_punctuation_safe(text)
            for wi in words:
                wi.word = strip_punctuation_safe(wi.word)

        if catchwords_mode and catchwords:
            active_cws = [
                cw
                for cw in catchwords
                if cw.get("enabled", True) and cw.get("phrase") and cw.get("replacement")
            ]
            active_cws.sort(key=lambda x: len(x["phrase"]), reverse=True)

            for cw in active_cws:
                p = cw["phrase"].strip()
                if not punctuation:
                    p = strip_punctuation_safe(p)
                if not p:
                    continue
                r = cw["replacement"]

                is_pure_punct = _is_pure_punctuation(r)
                escaped_p = re.escape(p)
                escaped_r = r.replace("\\", "\\\\")

                if is_pure_punct:
                    # Consume preceding horizontal spaces and pause/terminal punctuation
                    # (e.g. "been, question mark" -> "been?", "doing? question mark" -> "doing?"),
                    # plus trailing punctuation, without eating emojis or newlines.
                    pattern = (
                        r"(?i)(?:[ \t]|"
                        + _CATCHWORD_BOUNDARY_PUNCT
                        + r")*(?<!\w)"
                        + escaped_p
                        + r"(?!\w)"
                        + _CATCHWORD_BOUNDARY_PUNCT
                        + r"*"
                    )
                    text = re.sub(pattern, escaped_r, text)
                else:
                    # Non-punctuation Catchwords (words, emails, emojis) preserve natural
                    # preceding whitespace/punctuation and trailing punctuation.
                    pattern = r"(?i)(?<!\w)" + escaped_p + r"(?!\w)"
                    text = re.sub(pattern, escaped_r, text)

        return text
