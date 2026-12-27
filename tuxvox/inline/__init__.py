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

"""Inline Mode orchestration for TuxVox.

Contains the InlineManager which ties together global hotkeys,
overlay error/fallback UI, audio chimes, and inline typing.
"""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, GLib

from tuxvox.inline.hotkey_manager import HotkeyManager
from tuxvox.inline.inline_typer import InlineTyper
from tuxvox.inline.overlay_window import OverlayWindow
from tuxvox.inline import chime
from tuxvox.logger import logger
from tuxvox.models import get_speech_model_spec, resolve_speech_model_id
from tuxvox.recorder import SilenceDetector

if TYPE_CHECKING:
    from tuxvox.app_window import AppWindow
    from tuxvox.config import Config


class InlineManager:
    """Orchestrates Inline Mode features (global hotkey, inline typing)."""

    def __init__(self, config: Config, app_window: AppWindow, app: Adw.Application) -> None:
        """Initialise the InlineManager."""
        self._config = config
        self._app_window = app_window
        self._app = app

        self.hotkey_mgr = HotkeyManager()
        from tuxvox.inline.wayland_portal import WaylandPortal

        self.wayland_portal = WaylandPortal(self._config)
        self.inline_typer = InlineTyper(self.wayland_portal)

        self.overlay: OverlayWindow | None = None
        self._silence_detector: SilenceDetector | None = None

        self.enabled = False

    def enable(self) -> None:
        """Enable Inline Mode, registering the global hotkey."""
        if self.enabled:
            return

        logger.info("Enabling Inline Mode.")
        self.enabled = True

        # Initialize UI components
        if not self.overlay:
            self.overlay = OverlayWindow()

        # Register hotkey
        hotkey = self._config.get("global_hotkey")
        if hotkey:
            err = self.hotkey_mgr.register(hotkey, self._on_hotkey_triggered)
            if err:
                logger.error(f"Failed to register hotkey: {err}")

        # Warn early if no inline typing backend is available, so the user
        # knows to run the setup script.
        ok, msg = self.inline_typer.inline_backend_status()
        if not ok:
            logger.warning("Inline typing unavailable: %s", msg)

    def disable(self) -> None:
        """Disable Inline Mode, unregistering hotkeys and hiding overlay."""
        if not self.enabled:
            return

        logger.info("Disabling Inline Mode.")
        self.enabled = False

        self.hotkey_mgr.unregister()

        if self.overlay:
            self.overlay.hide_overlay()

    def cleanup(self) -> None:
        """Clean up all resources during application shutdown."""
        self.disable()
        if self.overlay:
            self.overlay.destroy()
            self.overlay = None

    # -- Hotkey trigger flow --------------------------------------------------

    def _on_hotkey_triggered(self) -> None:
        """Called by HotkeyManager from a background thread."""
        GLib.idle_add(self._handle_hotkey_main_thread)

    def _on_auto_silence_stop(self) -> bool:
        """Stop an active inline recording automatically when silence timeout fires."""
        if (
            self.enabled
            and self._app_window._is_recording
            and not self._app_window._is_transcribing
        ):
            logger.info("Inline Mode auto-stopping recording after silence.")
            self._stop_inline_recording()
        return False

    def _stop_inline_recording(self) -> None:
        """Stop recording and dispatch finalized transcription for Inline Mode."""
        self._app_window._is_recording = False
        self._silence_detector = None
        chime.play("stop")
        if self.overlay:
            self.overlay.set_state("transcribing")

        try:
            audio_path = self._app_window._recorder.stop()
            self._app_window._is_transcribing = True
            thread = threading.Thread(
                target=self._transcribe_background,
                args=(audio_path,),
                daemon=True,
            )
            thread.start()
        except Exception as e:
            logger.error(f"Failed to stop recording via hotkey: {e}")
            self._app_window._is_transcribing = False
            self._app_window._recorder.cleanup()
            chime.play("error")
            if self.overlay:
                self.overlay.set_state("error", message=str(e))
                self.overlay.show_overlay()
                GLib.timeout_add(2000, self.overlay.hide_overlay)

    def _handle_hotkey_main_thread(self) -> bool:
        """Process hotkey trigger on the GTK main thread."""
        if not self.enabled or not self.overlay:
            return False

        if self._app_window._is_transcribing:
            logger.warning("Hotkey ignored: transcription currently in progress.")
            return False

        if self._app_window._is_recording:
            self._stop_inline_recording()
        else:
            # Verify the selected speech model is installed before recording
            model_id = resolve_speech_model_id(self._config.get("model"))
            if not self._app_window._transcriber.model_manager.is_speech_model_installed(model_id):
                spec = get_speech_model_spec(model_id)
                msg = f"Download {spec.name} in Engines tab first"
                logger.warning("Inline Mode blocked: %s", msg)
                chime.play("error")
                self.overlay.set_state("error", message=msg)
                self.overlay.show_overlay()
                GLib.timeout_add(3000, self.overlay.hide_overlay)
                return False

            # Start recording
            success, err_msg = self.inline_typer.save_focused_window()
            if not success:
                logger.warning(f"Failed to save focused window: {err_msg}")

            try:
                mic = self._config.get("microphone")
                level_cb = None
                if self._config.get("auto_stop_silence"):
                    detector = SilenceDetector(
                        silence_duration_sec=float(
                            self._config.get("silence_duration_sec") or 2.0
                        ),
                        rms_threshold=float(self._config.get("silence_rms_threshold") or 0.015),
                        on_silence_timeout=lambda: GLib.idle_add(self._on_auto_silence_stop),
                    )
                    self._silence_detector = detector
                    level_cb = detector.process_chunk
                else:
                    self._silence_detector = None

                if hasattr(self._app_window, "pause_mic_test"):
                    self._app_window.pause_mic_test()
                self._app_window._recorder.start(device=mic, level_callback=level_cb)
                self._app_window._is_recording = True

                chime.play("start")
                self.overlay.set_state("listening")
                # In inline mode the overlay must NOT be shown: presenting a
                # window steals focus from the target app on Wayland, which
                # would send the typed text nowhere. Audio chimes provide
                # feedback instead.

            except Exception as e:
                logger.error(f"Failed to start recording via hotkey: {e}")
                self._silence_detector = None
                chime.play("error")
                self.overlay.set_state("error", message=str(e))
                self.overlay.show_overlay()
                GLib.timeout_add(2000, self.overlay.hide_overlay)

        return False

    def _post_process_for_inline(self, text: str) -> str:
        """Extension hook run after STT + Catchwords before InlineTyper.

        When Experimental Local AI Cleaning + Auto-Groom + an installed Active AI
        Model are configured, runs whole-input Broom proofreading synchronously
        on the background worker thread and falls back cleanly to *text* on any
        safeguard rejection, cancellation, or error.
        """
        if not text or not text.strip():
            return text
        if not self._config.get("ai_cleaning_enabled"):
            return text
        if not self._config.get("ai_auto_groom"):
            return text

        ai_model = self._config.get("ai_model") or ""
        ai_engine = getattr(self._app_window, "_ai_engine", None)
        if not ai_model or ai_engine is None:
            return text
        if not ai_engine.model_manager.is_ai_model_installed(ai_model):
            return text

        try:
            from tuxvox.ai_safeguards import AIVerdict

            ai_engine.configure_lifecycle(
                mode=self._config.get("ai_memory_lifecycle") or "cold_start",
                idle_timeout_sec=int(self._config.get("ai_idle_timeout_sec") or 300),
            )
            ai_engine.configure_guardrail(self._config.get("ai_resource_guardrail") or "smart")
            profile = self._config.get("ai_broom_profile") or {}
            res = ai_engine.run_broom_auto(
                text=text,
                model_id=ai_model,
                profile=profile,
            )
            log_ai = getattr(self._app_window, "log_session_ai_result", None)
            if callable(log_ai):
                log_ai(res, source="Inline Auto-Groom")
            if res.verdict == AIVerdict.ACCEPTED and res.final_text.strip():
                logger.info(
                    "Inline Auto-Groom accepted (sim=%.0f%%, gen=%.2fs).",
                    res.similarity * 100,
                    res.gen_time_sec,
                )
                return res.final_text.strip()
            logger.info("Inline Auto-Groom kept original text (verdict=%s).", res.verdict)
        except Exception as exc:
            logger.warning("Inline Auto-Groom failed (falling back to original text): %s", exc)
        return text

    def _transcribe_background(self, audio_path: str) -> None:
        """Run unified ONNX transcription in the background (finalized utterance only)."""
        try:
            model_id = resolve_speech_model_id(self._config.get("model"))
            language = self._config.get("language")
            punctuation = bool(self._config.get("punctuation", True))
            catchwords_mode = bool(self._config.get("catchwords_mode", False))
            catchwords = self._config.get("catchwords")

            self._app_window._transcriber.configure_lifecycle(
                mode=self._config.get("speech_memory_lifecycle") or "cold_start",
                idle_timeout_sec=int(self._config.get("speech_idle_timeout_sec") or 300),
            )

            result = self._app_window._transcriber.transcribe(
                audio_path=audio_path,
                model_name=model_id,
                language=language if language != "auto" else None,
                punctuation=punctuation,
                catchwords_mode=catchwords_mode,
                catchwords=catchwords,
            )

            spec = get_speech_model_spec(model_id)
            log_stt = getattr(self._app_window, "log_session_stt", None)
            if callable(log_stt):
                log_stt(
                    source="Inline STT",
                    model_name=spec.name,
                    text=result.text,
                    duration_sec=result.duration,
                    catchwords_used=catchwords_mode,
                    delivery="Finalized" if result.text.strip() else "No speech detected",
                )

            final_text = self._post_process_for_inline(result.text)
            GLib.idle_add(self._on_transcription_complete, final_text)

        except Exception as e:
            logger.error(f"Background transcription failed: {e}")
            GLib.idle_add(self._on_transcription_error, str(e))

        finally:
            self._app_window._recorder.cleanup()

    def _on_transcription_complete(self, text: str) -> bool:
        """Handle completed transcription on the main thread."""
        self._app_window._is_transcribing = False

        if not self.overlay:
            return False

        if not text.strip():
            chime.play("error")
            self.overlay.set_state("error", message="No speech detected")
            self.overlay.show_overlay()
            GLib.timeout_add(2000, self.overlay.hide_overlay)
            return False

        text_to_type = text + " "
        success, err_msg = self.inline_typer.type_text(text_to_type)
        if not success:
            logger.warning(f"Inline typing failed, falling back to panel: {err_msg}")
            log_note = getattr(self._app_window, "log_session_note", None)
            if callable(log_note):
                log_note(f"[Inline Delivery] Typing failed ({err_msg}) — fell back to Test Field.")
            chime.play("error")
            self._app_window.append_transcription_text(text, mode="Panel Mode")
            self._app_window.flash_taskbar()
            self.overlay.set_state("done_panel")
            self.overlay.show_overlay()
            GLib.timeout_add(1500, self.overlay.hide_overlay)
        else:
            # Success: text was typed into the focused app. Do NOT show
            # the overlay (it would steal focus). A chime confirms it.
            chime.play("done")
            self._app_window.save_transcription_history(text, mode="Inline Mode")
        return False

    def _on_transcription_error(self, message: str) -> bool:
        """Handle transcription error on the main thread."""
        self._app_window._is_transcribing = False
        chime.play("error")
        if self.overlay:
            self.overlay.set_state("error", message=message)
            self.overlay.show_overlay()
            GLib.timeout_add(3000, self.overlay.hide_overlay)
        return False
