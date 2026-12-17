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

"""Setup & Diagnostics tab for TuxVox.

Displays a live readiness checklist (Microphone, /dev/uinput Inline Mode,
Speech Engine Ready, Local AI status), in-app scrollable View Log + Copy Log
actions, Update & Help tools, and clean uninstall guidance.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gdk, GLib, Gtk

from tuxvox import __version__
from tuxvox.ai_engine import is_llama_cpp_available
from tuxvox.logger import get_full_log, get_redacted_log, logger
from tuxvox.models import (
    get_ai_model_display_name,
    get_speech_model_spec,
    resolve_speech_model_id,
)
from tuxvox.paths import get_repo_root
from tuxvox.recorder import Recorder
from tuxvox.ui.widgets import LogViewerWindow

if TYPE_CHECKING:
    from tuxvox.app_window import AppWindow


class SetupTab(Gtk.Box):
    """Tab 5: Setup — Live Readiness Checklist, Diagnostics, Updates & Uninstall."""

    def __init__(self, app_window: AppWindow) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self._win = app_window
        self._config = app_window._config
        self._log_viewer: LogViewerWindow | None = None

        page = Adw.PreferencesPage()
        self._build_checklist_group(page)
        self._build_diagnostics_group(page)
        self._build_maintenance_group(page)

        self.append(page)
        self.refresh_ui_state()

    # ── Live Readiness Checklist ─────────────────────────────────────

    def _build_checklist_group(self, page: Adw.PreferencesPage) -> None:
        group = Adw.PreferencesGroup(
            title="System Readiness Checklist",
            description="Verify microphone, inline typing permissions, and offline speech models.",
        )

        refresh_btn = Gtk.Button(label="Refresh Checks")
        refresh_btn.add_css_class("flat")
        refresh_btn.connect("clicked", lambda *_: self.refresh_ui_state(show_toast=True))
        group.set_header_suffix(refresh_btn)

        # 1. Microphone
        self._mic_row = Adw.ActionRow(title="Microphone")
        mic_btn = Gtk.Button(label="Auto-Configure", valign=Gtk.Align.CENTER)
        mic_btn.connect("clicked", lambda *_: self._win.open_autoconfig_mic())
        self._mic_row.add_suffix(mic_btn)
        group.add(self._mic_row)

        # 2. /dev/uinput (Inline Mode)
        self._uinput_row = Adw.ActionRow(title="Inline Typing (/dev/uinput)")
        uinput_btn = Gtk.Button(label="Setup Guide", valign=Gtk.Align.CENTER)
        uinput_btn.connect("clicked", lambda *_: self._win.open_uinput_setup_dialog())
        self._uinput_row.add_suffix(uinput_btn)
        group.add(self._uinput_row)

        # 3. Speech Engine Ready
        self._speech_row = Adw.ActionRow(title="Speech Engine")
        engines_btn = Gtk.Button(label="Open Engines", valign=Gtk.Align.CENTER)
        engines_btn.connect("clicked", lambda *_: self._win.switch_to_tab("engines", "speech"))
        self._speech_row.add_suffix(engines_btn)
        group.add(self._speech_row)

        # 4. Experimental Local AI
        self._ai_row = Adw.ActionRow(title="Local AI Cleaning (Experimental)")
        ai_btn = Gtk.Button(label="AI Settings", valign=Gtk.Align.CENTER)
        ai_btn.connect("clicked", lambda *_: self._win.switch_to_tab("settings", "ai"))
        self._ai_row.add_suffix(ai_btn)
        group.add(self._ai_row)

        page.add(group)

    # ── Diagnostics & In-App Log Viewer ──────────────────────────────

    def _build_diagnostics_group(self, page: Adw.PreferencesPage) -> None:
        log_group = Adw.PreferencesGroup(
            title="Diagnostics &amp; Logs",
            description=(
                "Inspect logs live inside TuxVox or copy a full / privacy-redacted log "
                "(replaces transcribed speech with [REDACTED])."
            ),
        )

        # View Log
        view_row = Adw.ActionRow(
            title="View Diagnostic Log",
            subtitle="Open a scrollable monospace log viewer with Full / Redacted toggle.",
        )
        view_btn = Gtk.Button(label="View Log", valign=Gtk.Align.CENTER)
        view_btn.add_css_class("suggested-action")
        view_btn.connect("clicked", self._on_view_log_clicked)
        view_row.add_suffix(view_btn)
        log_group.add(view_row)

        # Copy Redacted Log
        redacted_row = Adw.ActionRow(
            title="Copy Redacted Log",
            subtitle="Copies diagnostic logs with transcribed speech replaced by [REDACTED].",
        )
        self._redacted_btn = Gtk.Button(label="Copy", valign=Gtk.Align.CENTER)
        self._redacted_btn.connect("clicked", self._on_copy_redacted_log)
        redacted_row.add_suffix(self._redacted_btn)
        log_group.add(redacted_row)

        # Copy Full Log
        full_row = Adw.ActionRow(
            title="Copy Full Log",
            subtitle="Copies the complete diagnostic log including transcribed text.",
        )
        self._full_btn = Gtk.Button(label="Copy", valign=Gtk.Align.CENTER)
        self._full_btn.connect("clicked", self._on_copy_full_log)
        full_row.add_suffix(self._full_btn)
        log_group.add(full_row)

        page.add(log_group)

    # ── Update, Help & Clean Uninstall ───────────────────────────────

    def _build_maintenance_group(self, page: Adw.PreferencesPage) -> None:
        maint_group = Adw.PreferencesGroup(
            title="Update, Help &amp; Uninstall",
            description=f"TuxVox v{__version__} · AGPLv3 · 100% offline and CPU-only.",
        )

        # Update TuxVox
        update_row = Adw.ActionRow(
            title="Update TuxVox",
            subtitle="View terminal command to pull and install the latest updates from GitHub.",
        )
        upd_btn = Gtk.Button(label="View Command", valign=Gtk.Align.CENTER)
        upd_btn.connect("clicked", self._on_view_update_clicked)
        update_row.add_suffix(upd_btn)
        maint_group.add(update_row)

        # Report a Bug
        bug_row = Adw.ActionRow(
            title="Report a Bug on GitHub",
            subtitle="Opens the GitHub new issue form in your default browser.",
        )
        bug_btn = Gtk.Button(icon_name="external-link-symbolic", valign=Gtk.Align.CENTER)
        bug_btn.connect("clicked", self._on_report_bug)
        bug_row.add_suffix(bug_btn)
        maint_group.add(bug_row)

        # Clean Uninstall
        uninstall_row = Adw.ActionRow(
            title="Uninstall TuxVox",
            subtitle=(
                "Cleanly removes .venv, ~/.config/tuxvox, ~/.local/share/tuxvox (models), "
                "and desktop entries via uninstall.sh."
            ),
        )
        uninst_btn = Gtk.Button(label="Uninstall Guide", valign=Gtk.Align.CENTER)
        uninst_btn.connect("clicked", self._on_view_uninstall_clicked)
        uninstall_row.add_suffix(uninst_btn)
        maint_group.add(uninstall_row)

        page.add(maint_group)

    # ── Live Checklist Refresh ───────────────────────────────────────

    def refresh_ui_state(self, show_toast: bool = False) -> None:
        # 1. Microphone check
        devices = Recorder.list_devices()
        mic = self._config.get("microphone") or "default"
        if devices:
            self._mic_row.set_title("✅  Microphone Ready")
            self._mic_row.set_subtitle(f"Active: {mic} ({len(devices)} input device(s) detected)")
        else:
            self._mic_row.set_title("⚠️  No Microphone Detected")
            self._mic_row.set_subtitle("Connect a microphone and click Refresh Checks.")

        # 2. /dev/uinput + evdev check
        try:
            import evdev  # noqa: F401

            evdev_ok = True
        except Exception:
            evdev_ok = False
        uinput_writable = os.access("/dev/uinput", os.W_OK)

        if evdev_ok and uinput_writable:
            self._uinput_row.set_title("✅  Inline Typing Ready (/dev/uinput)")
            self._uinput_row.set_subtitle(
                "evdev installed and /dev/uinput is writable for global hotkey and typing."
            )
        elif not evdev_ok:
            self._uinput_row.set_title("⚠️  evdev Package Missing")
            self._uinput_row.set_subtitle(
                "Re-run ./setup.sh to install evdev for Wayland/X11 Inline Mode."
            )
        else:
            self._uinput_row.set_title("ℹ️  Inline Typing Permissions Needed (Optional)")
            self._uinput_row.set_subtitle(
                "/dev/uinput is not writable yet — click Setup Guide if you want Inline Mode."
            )

        # 3. Speech Engine check
        model_id = resolve_speech_model_id(self._config.get("model"))
        spec = get_speech_model_spec(model_id)
        installed = self._win._transcriber.model_manager.is_speech_model_installed(model_id)
        if installed:
            size_mb = self._win._transcriber.model_manager.get_installed_size_mb(model_id)
            self._speech_row.set_title(f"✅  Speech Engine Ready: {spec.name}")
            self._speech_row.set_subtitle(
                f"Installed offline ({size_mb:.0f} MB) · {spec.languages_summary}"
            )
        else:
            self._speech_row.set_title(f"⚠️  Speech Model Not Downloaded: {spec.name}")
            self._speech_row.set_subtitle(
                f"~{spec.download_size_mb} MB download needed — click Open Engines or Start Recording."
            )

        # 4. Experimental Local AI check
        ai_on = bool(self._config.get("ai_cleaning_enabled"))
        if not ai_on:
            self._ai_row.set_title("🔒  Local AI Cleaning: Off (Pure-STT Mode)")
            self._ai_row.set_subtitle(
                "Lightweight pure speech-to-text mode — zero LLM downloads or RAM usage."
            )
        elif not is_llama_cpp_available():
            self._ai_row.set_title("⚠️  Local AI Runtime Missing (llama-cpp-python)")
            self._ai_row.set_subtitle(
                "Re-run ./setup.sh to install the prebuilt CPU llama-cpp-python wheel."
            )
        else:
            ai_model = self._config.get("ai_model") or ""
            mgr = self._win._transcriber.model_manager
            if ai_model and mgr.is_ai_model_installed(ai_model):
                sz = mgr.get_ai_installed_size_mb(ai_model)
                name = GLib.markup_escape_text(get_ai_model_display_name(ai_model))
                self._ai_row.set_title(f"✅  Local AI Ready: {name}")
                self._ai_row.set_subtitle(f"Embedded llama.cpp ready offline ({sz:.0f} MB GGUF).")
            else:
                self._ai_row.set_title("ℹ️  Local AI Enabled — Select or Download a Model")
                self._ai_row.set_subtitle(
                    "Open Engines → AI Engines to download a GGUF model or import a local .gguf."
                )

        if show_toast:
            self._win.show_toast("Readiness checks refreshed")

    # ── Dialog & Log Actions ─────────────────────────────────────────

    def _on_view_log_clicked(self, _btn: Gtk.Button) -> None:
        if self._log_viewer is not None:
            self._log_viewer.refresh()
            self._log_viewer.present()
            return
        self._log_viewer = LogViewerWindow(parent=self._win)
        self._log_viewer.connect("close-request", self._on_log_viewer_closed)
        self._log_viewer.present()

    def _on_log_viewer_closed(self, *_args) -> bool:
        self._log_viewer = None
        return False

    def _on_copy_full_log(self, _btn: Gtk.Button) -> None:
        Gdk.Display.get_default().get_clipboard().set(get_full_log())
        self._full_btn.set_label("Copied!")
        GLib.timeout_add(1500, lambda: self._full_btn.set_label("Copy") or False)
        logger.info("Full diagnostic log copied to clipboard.")

    def _on_copy_redacted_log(self, _btn: Gtk.Button) -> None:
        Gdk.Display.get_default().get_clipboard().set(get_redacted_log())
        self._redacted_btn.set_label("Copied!")
        GLib.timeout_add(1500, lambda: self._redacted_btn.set_label("Copy") or False)
        logger.info("Redacted diagnostic log copied to clipboard.")

    def _on_view_update_clicked(self, _btn: Gtk.Button) -> None:
        cmd = "curl -sSL https://raw.githubusercontent.com/CS-1313/TuxVox/main/install.sh | bash"
        self._show_command_dialog(
            title="Update TuxVox",
            body=(
                "1. Copy the command below.\n"
                "2. Fully quit TuxVox (choose Quit Fully if Inline Mode is on).\n"
                "3. Run it in a terminal to update and relaunch TuxVox."
            ),
            cmd=cmd,
            toast_msg="Copied update command to clipboard.",
        )

    def _on_view_uninstall_clicked(self, _btn: Gtk.Button) -> None:
        script_path = os.path.join(get_repo_root(), "uninstall.sh")
        cmd = f"bash {script_path}"
        self._show_command_dialog(
            title="Uninstall TuxVox",
            body=(
                "Close TuxVox first, then run uninstall.sh in your terminal to cleanly "
                "remove the virtual environment, settings, downloaded models, and desktop launcher "
                "(with optional uinput cleanup):"
            ),
            cmd=cmd,
            toast_msg="Copied uninstall command to clipboard.",
        )

    def _show_command_dialog(self, title: str, body: str, cmd: str, toast_msg: str) -> None:
        dialog = Adw.AlertDialog.new(title, body)
        cmd_label = Gtk.Label(label=cmd, selectable=True, wrap=True, xalign=0.0)
        cmd_label.add_css_class("card")
        cmd_label.add_css_class("dim-label")
        cmd_label.set_margin_top(12)
        dialog.set_extra_child(cmd_label)
        dialog.add_response("close", "Close")
        dialog.add_response("copy", "Copy Command")
        dialog.set_response_appearance("copy", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("copy")
        dialog.set_close_response("close")
        dialog.connect("response", self._on_cmd_dialog_response, cmd, toast_msg)
        dialog.present(self._win)

    def _on_cmd_dialog_response(
        self, _dialog: Adw.AlertDialog, response: str, cmd: str, toast_msg: str
    ) -> None:
        if response == "copy":
            Gdk.Display.get_default().get_clipboard().set(cmd)
            self._win.show_toast(toast_msg)

    def _on_report_bug(self, _btn: Gtk.Button) -> None:
        Gtk.show_uri(
            self._win,
            "https://github.com/CS-1313/TuxVox/issues/new?template=bug_report.md",
            Gdk.CURRENT_TIME,
        )
