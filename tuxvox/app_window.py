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

"""Unified 5-tab main application window for TuxVox.

Houses the native libadwaita top-tab shell:
  1. Test Field (default landing tab)
  2. Custom (50/50 Catchwords | Custom Prompts)
  3. Engines (50/50 Speech Engines | AI Engines)
  4. Settings (50/50 Speech Settings | AI Settings)
  5. Setup (Readiness Checklist, Log Viewer, Update & Uninstall)
"""

from __future__ import annotations

import os
from datetime import datetime

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, GLib, Gtk

from tuxvox.ai_engine import AIEngine
from tuxvox.config import Config
from tuxvox.logger import logger
from tuxvox.paths import get_repo_root
from tuxvox.recorder import Recorder
from tuxvox.transcriber import Transcriber


class AppWindow(Adw.ApplicationWindow):
    """Unified main window for TuxVox."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)

        self._config = Config()
        self._config.load()
        self._recorder = Recorder()
        self._transcriber = Transcriber(
            lifecycle_mode=self._config.get("speech_memory_lifecycle") or "cold_start",
            idle_timeout_sec=int(self._config.get("speech_idle_timeout_sec") or 300),
        )
        self._transcriber.set_on_unload_callback(lambda: GLib.idle_add(self.refresh_memory_status))
        self._ai_engine = AIEngine(
            model_manager=self._transcriber.model_manager,
            lifecycle_mode=self._config.get("ai_memory_lifecycle") or "cold_start",
            idle_timeout_sec=int(self._config.get("ai_idle_timeout_sec") or 300),
            guardrail_mode=self._config.get("ai_resource_guardrail") or "smart",
        )
        self._ai_engine.set_on_status_change(lambda: GLib.idle_add(self.refresh_ai_memory_status))

        # Shared recording / transcription flags (also inspected by InlineManager)
        self._is_recording = False
        self._is_transcribing = False

        self.set_default_size(860, 680)
        self.set_size_request(520, 480)
        self.set_title("TuxVox")

        self._build_ui()

        # Always land on Test Field
        self._view_stack.set_visible_child_name("test_field")

        # Handle first-launch onboarding
        if not self._config.get("has_completed_onboarding"):
            from tuxvox.onboarding import show_onboarding_dialog

            def on_open_setup():
                self._config.set("has_completed_onboarding", True)
                self.switch_to_tab("setup")

            GLib.idle_add(show_onboarding_dialog, self, on_open_setup)

        # Handle Inline Mode
        self._inline_manager = None
        if self._config.get("inline_mode"):
            self.toggle_inline_mode(True)

        # Automatically pause the live Settings mic level meter whenever the
        # window loses focus, is minimized, or is hidden to the background.
        self.connect("notify::is-active", self._on_window_activity_changed)
        self.connect("notify::visible", self._on_window_activity_changed)

    # ── UI Construction ──────────────────────────────────────────────

    def _build_ui(self) -> None:
        from tuxvox.ui.custom_tab import CustomTab
        from tuxvox.ui.engines_tab import EnginesTab
        from tuxvox.ui.settings_tab import SettingsTab
        from tuxvox.ui.setup_tab import SetupTab
        from tuxvox.ui.test_field_tab import TestFieldTab

        self._toast_overlay = Adw.ToastOverlay()
        toolbar_view = Adw.ToolbarView()

        # Header bar with top 5-tab ViewSwitcher
        header = Adw.HeaderBar()

        self._view_stack = Adw.ViewStack()
        self._view_stack.connect("notify::visible-child-name", self._on_top_tab_changed)

        # Instantiate all 5 tabs
        self._test_field_tab = TestFieldTab(self)
        self._engines_tab = EnginesTab(self)
        self._settings_tab = SettingsTab(self)
        self._custom_tab = CustomTab(self)
        self._setup_tab = SetupTab(self)

        # Preserve direct references used by InlineManager and existing unit tests
        self._text_buffer = self._test_field_tab.text_buffer
        self._text_view = self._test_field_tab.text_view

        pages = [
            ("test_field", "Test Field", "document-edit-symbolic", self._test_field_tab),
            ("custom", "Custom", "edit-find-replace-symbolic", self._custom_tab),
            ("engines", "Engines", "drive-harddisk-symbolic", self._engines_tab),
            ("settings", "Settings", "preferences-system-symbolic", self._settings_tab),
            ("setup", "Setup", "emblem-ok-symbolic", self._setup_tab),
        ]
        for name, title, icon, widget in pages:
            page = self._view_stack.add_titled_with_icon(widget, name, title, icon)
            page.set_needs_attention(False)

        # Top ViewSwitcher (wide policy)
        self._switcher = Adw.ViewSwitcher()
        self._switcher.set_stack(self._view_stack)
        self._switcher.set_policy(Adw.ViewSwitcherPolicy.WIDE)
        header.set_title_widget(self._switcher)

        # Compact brand title + TuxVox logo on the start of the header bar
        brand_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        brand_box.set_margin_start(4)
        brand_label = Gtk.Label(label="TuxVox")
        brand_label.add_css_class("heading")
        brand_box.append(brand_label)

        svg_path = os.path.join(get_repo_root(), "data", "org.tuxvox.TuxVox.svg")
        if os.path.isfile(svg_path):
            brand_icon = Gtk.Image.new_from_file(svg_path)
        else:
            brand_icon = Gtk.Image.new_from_icon_name("org.tuxvox.TuxVox")
        brand_icon.set_pixel_size(24)
        brand_box.append(brand_icon)
        header.pack_start(brand_box)

        toolbar_view.add_top_bar(header)
        toolbar_view.set_content(self._view_stack)

        # Bottom ViewSwitcherBar for narrow window widths
        self._switcher_bar = Adw.ViewSwitcherBar()
        self._switcher_bar.set_stack(self._view_stack)
        self._switcher_bar.set_reveal(False)
        toolbar_view.add_bottom_bar(self._switcher_bar)

        # Responsive breakpoint so narrow screens switch cleanly to bottom bar
        if hasattr(Adw, "Breakpoint") and hasattr(Adw, "BreakpointCondition"):
            try:
                cond = Adw.BreakpointCondition.parse("max-width: 680sp")
                bp = Adw.Breakpoint.new(cond)
                bp.add_setter(self._switcher_bar, "reveal", True)
                bp.add_setter(header, "title-widget", Adw.WindowTitle.new("TuxVox", ""))
                self.add_breakpoint(bp)
            except Exception as exc:
                logger.debug("Breakpoint setup skipped: %s", exc)

        self._toast_overlay.set_child(toolbar_view)
        self.set_content(self._toast_overlay)

    # ── Navigation & Cross-Tab Sync ──────────────────────────────────

    def switch_to_tab(self, tab_name: str, subtab: str | None = None) -> None:
        """Navigate directly to one of the 5 top-level tabs (and optional subtab)."""
        self._view_stack.set_visible_child_name(tab_name)
        if subtab:
            if tab_name == "engines":
                self._engines_tab.set_subtab(subtab)
            elif tab_name == "settings":
                self._settings_tab.set_subtab(subtab)
            elif tab_name == "custom":
                self._custom_tab.set_subtab(subtab)

    def _on_window_activity_changed(self, *_args) -> None:
        """Pause the Settings live mic meter whenever the window is unfocused or hidden."""
        if not hasattr(self, "_settings_tab") or not hasattr(self, "_view_stack"):
            return
        active_tab = self._view_stack.get_visible_child_name()
        is_focused_and_visible = bool(self.get_visible() and self.is_active())
        self._settings_tab.set_tab_visible(active_tab == "settings" and is_focused_and_visible)

    def _on_top_tab_changed(self, stack: Adw.ViewStack, _pspec) -> None:
        active = stack.get_visible_child_name()
        is_focused_and_visible = bool(self.get_visible() and self.is_active())
        self._settings_tab.set_tab_visible(active == "settings" and is_focused_and_visible)
        if active == "setup":
            self._setup_tab.refresh_ui_state()
        elif active == "engines":
            self._engines_tab.refresh_ui_state()
        elif active == "settings":
            self._settings_tab.refresh_ui_state()
        elif active == "test_field":
            self._test_field_tab.reset_to_voice_tab()
            self._test_field_tab.refresh_ui_state()

    def pause_mic_test(self) -> None:
        """Stop the Settings mic-test stream before recording."""
        if hasattr(self, "_settings_tab"):
            self._settings_tab.stop_mic_test()

    def notify_model_changed(self) -> None:
        """Propagate active speech model changes across all tabs."""
        self.refresh_all_views()

    def notify_ai_toggle_changed(self) -> None:
        """Propagate Experimental Local AI toggle changes across all tabs."""
        if not self._config.get("ai_cleaning_enabled"):
            self._ai_engine.eject()
        self.refresh_all_views()

    def notify_ai_model_changed(self) -> None:
        """Propagate Active AI Model changes across all tabs."""
        self.refresh_all_views()

    def refresh_all_views(self) -> None:
        """Refresh UI state across all 5 tabs."""
        if hasattr(self, "_test_field_tab"):
            self._test_field_tab.refresh_ui_state()
            if not self._is_recording and not self._is_transcribing:
                self._test_field_tab.set_status_ready()
        if hasattr(self, "_engines_tab"):
            self._engines_tab.refresh_ui_state()
        if hasattr(self, "_settings_tab"):
            self._settings_tab.refresh_ui_state()
        if hasattr(self, "_custom_tab"):
            self._custom_tab.refresh_ui_state()
        if hasattr(self, "_setup_tab"):
            self._setup_tab.refresh_ui_state()

    def refresh_memory_status(self) -> bool:
        """Update resident speech model status in Settings."""
        if hasattr(self, "_settings_tab"):
            self._settings_tab.refresh_memory_status()
        return False

    def refresh_ai_memory_status(self) -> bool:
        """Update resident AI model status in Settings."""
        if hasattr(self, "_settings_tab"):
            self._settings_tab.refresh_ai_memory_status()
        return False

    def log_session_stt(
        self,
        source: str,
        model_name: str,
        text: str,
        duration_sec: float = 0.0,
        catchwords_used: bool = False,
        delivery: str = "",
    ) -> None:
        """Thread-safe bridge to record an STT run in the Test Field Session Log."""
        if hasattr(self, "_test_field_tab"):
            GLib.idle_add(
                self._test_field_tab.log_stt_event,
                source,
                model_name,
                text,
                duration_sec,
                catchwords_used,
                delivery,
            )

    def log_session_ai_result(self, result, source: str = "") -> None:
        """Thread-safe bridge to record a Local AI run (e.g. Inline Auto-Groom) in Session Log."""
        if hasattr(self, "_test_field_tab"):
            GLib.idle_add(self._test_field_tab.log_ai_result_entry, result, source)

    def log_session_note(self, block: str) -> None:
        """Thread-safe bridge to append a diagnostic note to the Session Log."""
        if hasattr(self, "_test_field_tab"):
            GLib.idle_add(self._test_field_tab.append_session_log_entry, block)

    def open_autoconfig_mic(self) -> None:
        self._settings_tab.open_autoconfig_mic_dialog()

    def open_uinput_setup_dialog(self) -> None:
        self._settings_tab.show_uinput_setup_dialog(required=False)

    def show_toast(self, message: str, timeout: int = 3) -> None:
        """Display a native libadwaita toast notification."""
        if hasattr(self, "_toast_overlay"):
            toast = Adw.Toast.new(message)
            toast.set_timeout(timeout)
            self._toast_overlay.add_toast(toast)

    def show_error_dialog(self, title: str, message: str) -> None:
        """Show a simple error alert dialog."""
        dialog = Adw.AlertDialog.new(title, message)
        dialog.add_response("ok", "OK")
        dialog.set_default_response("ok")
        dialog.set_close_response("ok")
        dialog.present(self)

    def _set_status_ready(self) -> None:
        """Backward-compatible helper called by append_transcription_text & tests."""
        if hasattr(self, "_test_field_tab"):
            self._test_field_tab.set_status_ready()

    # ── Inline Mode Management ───────────────────────────────────────

    def toggle_inline_mode(self, active: bool) -> None:
        """Enable or disable Inline Mode features."""
        if active:
            if not self._inline_manager:
                from tuxvox.inline import InlineManager

                self._inline_manager = InlineManager(
                    config=self._config, app_window=self, app=self.get_application()
                )
            self._inline_manager.enable()
        else:
            if self._inline_manager:
                self._inline_manager.disable()

    # ── History Saving ───────────────────────────────────────────────

    def save_transcription_history(self, text: str, mode: str = "Panel Mode") -> None:
        """Save transcription text to daily history file with timestamp and mode."""
        if not self._config.get("save_history") or not text or not text.strip():
            return

        history_path = self._config.get("history_path") or os.path.expanduser("~/Documents/TuxVox")

        try:
            os.makedirs(history_path, exist_ok=True)
            now = datetime.now()
            filename = now.strftime("tuxvox_%Y-%m-%d.txt")
            filepath = os.path.join(history_path, filename)
            timestamp_str = now.strftime("%Y-%m-%d %H:%M:%S")

            with open(filepath, "a", encoding="utf-8") as f:
                f.write(f"[{timestamp_str}][{mode}]\n{text.strip()}\n\n")

            logger.info("Transcription (%s) saved to %s", mode, filepath)
        except Exception as e:
            logger.error("Failed to save transcription history: %s", e)

    # ── Public API for Inline Mode Fallback ──────────────────────────

    def append_transcription_text(self, text: str, mode: str = "Panel Mode") -> None:
        """Append transcribed text to the Test Field editor (used by InlineManager fallback)."""
        if not text.strip():
            return

        insert_iter = self._text_buffer.get_iter_at_mark(self._text_buffer.get_insert())
        if self._text_buffer.get_char_count() > 0:
            if not self._config.get("paragraph_mode"):
                self._text_buffer.insert(insert_iter, "\n\n")

        insert_iter = self._text_buffer.get_iter_at_mark(self._text_buffer.get_insert())
        self._text_buffer.insert(insert_iter, text.strip())

        insert_iter = self._text_buffer.get_iter_at_mark(self._text_buffer.get_insert())
        self._text_view.scroll_to_iter(insert_iter, 0.0, False, 0.0, 1.0)

        self._set_status_ready()
        logger.info("Text appended via inline hotkey fallback pipeline.")
        self.save_transcription_history(text, mode=mode)

    def flash_taskbar(self) -> None:
        """Flash the taskbar entry to notify user of new text."""
        try:
            self.set_urgency_hint(True)
            GLib.timeout_add(3000, self._clear_urgency)
        except AttributeError:
            pass  # GTK4 does not support urgency hints

    def _clear_urgency(self) -> bool:
        try:
            self.set_urgency_hint(False)
        except AttributeError:
            pass
        return False

    # ── Close Request Handling ───────────────────────────────────────

    def do_close_request(self) -> bool:
        """Preserve 'Keep Running in Background / Quit Fully' when Inline Mode is active."""
        self.pause_mic_test()
        if self._config.get("inline_mode") and self._config.get("background_on_close"):
            self._show_close_dialog()
            return True
        self._transcriber.unload()
        self._ai_engine.eject()
        return False

    def _show_close_dialog(self) -> None:
        dialog = Adw.AlertDialog.new(
            "Keep Running in Background?",
            "TuxVox can keep running in the background so your Inline Mode hotkeys "
            "keep working. Or you can fully quit out of the application.",
        )
        dialog.add_response("keep", "Keep Running in Background")
        dialog.add_response("quit", "Quit Fully")
        dialog.set_response_appearance("quit", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_default_response("keep")
        dialog.set_close_response("keep")
        dialog.connect("response", self._on_close_dialog_response)
        dialog.present(self)

    def _on_close_dialog_response(self, _dialog: Adw.AlertDialog, response: str) -> None:
        if response == "quit":
            self._transcriber.unload()
            self._ai_engine.eject()
            if self._inline_manager:
                self._inline_manager.cleanup()
            app = self.get_application()
            if app:
                app.quit()
        else:
            self.set_visible(False)
