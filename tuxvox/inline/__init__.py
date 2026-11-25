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

    def _handle_hotkey_main_thread(self) -> bool:
        """Process hotkey trigger on the GTK main thread."""
        if not self.enabled or not self.overlay:
            return False

        if self._app_window._is_transcribing:
            logger.warning("Hotkey ignored: transcription currently in progress.")
            return False

        if self._app_window._is_recording:
            # Stop recording
            self._app_window._is_recording = False
            chime.play("stop")
            self.overlay.set_state("transcribing")

            try:
                audio_path = self._app_window._recorder.stop()
                thread = threading.Thread(
                    target=self._transcribe_background,
                    args=(audio_path,),
                    daemon=True,
                )
                thread.start()
            except Exception as e:
                logger.error(f"Failed to stop recording via hotkey: {e}")
                self._app_window._recorder.cleanup()
                chime.play("error")
                self.overlay.set_state("error", message=str(e))
                self.overlay.show_overlay()
                GLib.timeout_add(2000, self.overlay.hide_overlay)
        else:
            # Start recording
            success, err_msg = self.inline_typer.save_focused_window()
            if not success:
                logger.warning(f"Failed to save focused window: {err_msg}")

            try:
                mic = self._config.get("microphone")
                self._app_window._recorder.start(device=mic)
                self._app_window._is_recording = True

                chime.play("start")
                self.overlay.set_state("listening")
                # In inline mode the overlay must NOT be shown: presenting a
                # window steals focus from the target app on Wayland, which
                # would send the typed text nowhere. Audio chimes provide
                # feedback instead.

            except Exception as e:
                logger.error(f"Failed to start recording via hotkey: {e}")
                chime.play("error")
                self.overlay.set_state("error", message=str(e))
                self.overlay.show_overlay()
                GLib.timeout_add(2000, self.overlay.hide_overlay)

        return False

    def _transcribe_background(self, audio_path: str) -> None:
        """Run Whisper transcription in the background."""
        try:
            model_key = self._config.get("model")
            language = self._config.get("language")
            punctuation = self._config.get("punctuation")
            catchwords_mode = self._config.get("catchwords_mode")
            catchwords = self._config.get("catchwords")

            from tuxvox.system_info import MODEL_INFO

            info = MODEL_INFO.get(model_key, {})
            model_name = info.get("internal_name", model_key)

            result = self._app_window._transcriber.transcribe(
                audio_path=audio_path,
                model_name=model_name,
                language=language if language != "auto" else None,
                word_timestamps=False,
                punctuation=punctuation,
                catchwords_mode=catchwords_mode,
                catchwords=catchwords,
            )

            GLib.idle_add(self._on_transcription_complete, result.text)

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
