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

"""Engines tab (50/50 Speech Engines | AI Engines) for TuxVox."""

from __future__ import annotations

import threading
import time
from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, GLib, Gtk

from tuxvox.logger import logger
from tuxvox.models import (
    AI_MODELS,
    SPEECH_MODELS,
    AIModelSpec,
    DownloadCancelledError,
    SpeechModelSpec,
    evaluate_ram_suitability,
    get_ai_model_display_name,
    resolve_speech_model_id,
)
from tuxvox.paths import get_cleanup_models_dir, get_speech_models_dir
from tuxvox.system_info import get_system_info, recommend_model
from tuxvox.ui.widgets import SegmentedTabs

if TYPE_CHECKING:
    from tuxvox.app_window import AppWindow


class EnginesTab(Gtk.Box):
    """Tab 2: Engines — 50% Speech Engines (Parakeet + Whisper) | 50% AI Engines (GGUF)."""

    def __init__(self, app_window: AppWindow) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self._win = app_window
        self._config = app_window._config
        self._model_manager = app_window._transcriber.model_manager
        self._sys_info = get_system_info()

        # Track active downloads: model_id -> cancel Event
        self._active_downloads: dict[str, threading.Event] = {}
        self._active_ai_downloads: dict[str, threading.Event] = {}
        self._pulse_timers: dict[str, int] = {}
        self._speech_row_widgets: dict[str, dict[str, Gtk.Widget]] = {}
        self._ai_row_widgets: dict[str, dict[str, Gtk.Widget]] = {}
        self._local_ai_rows: list[Adw.ActionRow] = []

        self._tabs = SegmentedTabs()
        self._speech_page = self._build_speech_engines_page()
        self._ai_page = self._build_ai_engines_page()

        self._tabs.add_tab("speech", "Speech Engines", self._speech_page)
        self._tabs.add_tab("ai", "AI Engines", self._ai_page)
        self.append(self._tabs)

        self.refresh_ui_state()

    def set_subtab(self, name: str) -> None:
        self._tabs.set_active_tab(name)

    def is_speech_download_active(self, model_id: str) -> bool:
        """Return True if *model_id* currently has a speech download in progress."""
        resolved = resolve_speech_model_id(model_id)
        return resolved in self._active_downloads or self._model_manager.is_speech_download_active(
            resolved
        )

    def _start_pulse_timer(self, key: str, bar: Gtk.ProgressBar) -> None:
        """Keep a progress bar smoothly pulsing during connecting/extracting/verifying."""
        if key in self._pulse_timers:
            return
        bar.set_pulse_step(0.15)
        bar.pulse()

        def _tick() -> bool:
            if key not in self._pulse_timers or not bar.get_visible():
                self._pulse_timers.pop(key, None)
                return False
            bar.pulse()
            return True

        self._pulse_timers[key] = GLib.timeout_add(120, _tick)

    def _stop_pulse_timer(self, key: str) -> None:
        timer_id = self._pulse_timers.pop(key, None)
        if timer_id is not None:
            GLib.source_remove(timer_id)

    # ── Left 50%: Speech Engines (Parakeet + Whisper) ────────────────

    def _build_speech_engines_page(self) -> Gtk.Widget:
        page = Adw.PreferencesPage()

        hw_group = Adw.PreferencesGroup(
            title="Speech Recognition Models (ONNX)",
            description=(
                f"Downloaded models are stored in {get_speech_models_dir()}. "
                "All inference runs 100% offline on your CPU."
            ),
        )
        ram_gb = self._sys_info["ram_gb"]
        cores = self._sys_info["cpu_cores"]
        hw_row = Adw.ActionRow(
            title=f"System Hardware: {ram_gb:.1f} GB RAM · {cores} CPU threads",
            subtitle="Auto-detect selects a model tuned for your hardware.",
        )
        rec_btn = Gtk.Button(label="Recommend", valign=Gtk.Align.CENTER)
        rec_btn.add_css_class("suggested-action")
        rec_btn.connect("clicked", self._on_recommend_clicked)
        hw_row.add_suffix(rec_btn)
        hw_group.add(hw_row)
        page.add(hw_group)

        parakeet_group = Adw.PreferencesGroup(
            title="Parakeet Family (NVIDIA NeMo ONNX)",
            description="Ultra-fast CPU transcription with native punctuation and capitalization.",
        )
        for spec in SPEECH_MODELS.values():
            if spec.family == "parakeet":
                parakeet_group.add(self._build_speech_model_row(spec))
        page.add(parakeet_group)

        whisper_group = Adw.PreferencesGroup(
            title="Whisper Family (OpenAI Whisper ONNX)",
            description="Broad multilingual coverage across 99+ languages.",
        )
        for spec in SPEECH_MODELS.values():
            if spec.family == "whisper":
                whisper_group.add(self._build_speech_model_row(spec))
        page.add(whisper_group)

        return page

    def _build_speech_model_row(self, spec: SpeechModelSpec) -> Adw.ActionRow:
        ram_gb = float(self._sys_info["ram_gb"])
        suit_level, suit_label = evaluate_ram_suitability(spec.min_ram_gb, ram_gb)

        subtitle = (
            f"{spec.download_size_mb} MB · {spec.speed_label} · {spec.quality_stars} · "
            f"{spec.languages_summary}\n{spec.description}"
        )
        row = Adw.ActionRow(
            title=GLib.markup_escape_text(spec.name),
            subtitle=GLib.markup_escape_text(subtitle),
        )
        row.set_subtitle_lines(4)

        suffix_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        suffix_box.set_valign(Gtk.Align.CENTER)

        ram_badge = Gtk.Label(label=suit_label)
        ram_badge.add_css_class("caption")
        ram_badge.add_css_class(f"badge-{suit_level}")
        suffix_box.append(ram_badge)

        progress_bar = Gtk.ProgressBar()
        progress_bar.set_size_request(150, -1)
        progress_bar.set_valign(Gtk.Align.CENTER)
        progress_bar.set_show_text(True)
        progress_bar.set_visible(False)
        suffix_box.append(progress_bar)

        cancel_btn = Gtk.Button(label="Cancel", valign=Gtk.Align.CENTER)
        cancel_btn.add_css_class("destructive-action")
        cancel_btn.set_visible(False)
        cancel_btn.connect("clicked", self._on_cancel_download_clicked, spec.id)
        suffix_box.append(cancel_btn)

        primary_btn = Gtk.Button(valign=Gtk.Align.CENTER)
        primary_btn.connect("clicked", self._on_primary_action_clicked, spec.id)
        suffix_box.append(primary_btn)

        delete_btn = Gtk.Button(
            icon_name="user-trash-symbolic",
            valign=Gtk.Align.CENTER,
            tooltip_text="Delete downloaded model files",
        )
        delete_btn.add_css_class("flat")
        delete_btn.connect("clicked", self._on_delete_model_clicked, spec.id)
        suffix_box.append(delete_btn)

        row.add_suffix(suffix_box)

        self._speech_row_widgets[spec.id] = {
            "row": row,
            "progress": progress_bar,
            "cancel": cancel_btn,
            "primary": primary_btn,
            "delete": delete_btn,
        }
        return row

    # ── Right 50%: AI Engines (Embedded llama.cpp + Local .gguf) ─────

    def _build_ai_engines_page(self) -> Gtk.Widget:
        self._ai_stack = Gtk.Stack()
        self._ai_stack.set_vexpand(True)

        # Gate view when Local AI Cleaning is OFF
        gate_page = Adw.StatusPage(
            icon_name="applications-science-symbolic",
            title="Local AI Cleaning is Off",
            description=(
                "TuxVox is running in lightweight Pure-STT mode with zero LLM memory "
                "overhead. Enable Experimental Local AI Cleaning in Settings to unlock "
                "local GGUF proofreading models."
            ),
        )
        enable_btn = Gtk.Button(label="Open AI Settings")
        enable_btn.add_css_class("pill")
        enable_btn.add_css_class("suggested-action")
        enable_btn.set_halign(Gtk.Align.CENTER)
        enable_btn.connect("clicked", lambda *_: self._win.switch_to_tab("settings", "ai"))
        gate_page.set_child(enable_btn)
        self._ai_stack.add_named(gate_page, "gate")

        # Full AI Catalog & Local Import view
        catalog_page = Adw.PreferencesPage()

        import_group = Adw.PreferencesGroup(
            title="Local AI Models (Embedded llama.cpp)",
            description=(
                f"Downloaded and imported .gguf models are stored under {get_cleanup_models_dir()}. "
                "All inference runs 100% offline on your CPU."
            ),
        )
        import_row = Adw.ActionRow(
            title="Import Local .gguf Model",
            subtitle="Choose any local text-only .gguf file to copy into managed storage.",
        )
        self._import_btn = Gtk.Button(label="Import .gguf…", valign=Gtk.Align.CENTER)
        self._import_btn.add_css_class("suggested-action")
        self._import_btn.connect("clicked", self._on_import_gguf_clicked)
        import_row.add_suffix(self._import_btn)
        import_group.add(import_row)
        catalog_page.add(import_group)

        # Dynamic group for user-imported local GGUF models
        self._local_ai_group = Adw.PreferencesGroup(
            title="Imported Local Models",
            description="Custom .gguf files imported from disk.",
        )
        self._local_ai_group.set_visible(False)
        catalog_page.add(self._local_ai_group)

        # Curated models separated cleanly: Non-Thinking first (recommended), Thinking below
        non_thinking_group = Adw.PreferencesGroup(
            title="Non-Thinking Models (Recommended for Most Users)",
            description=(
                "Fastest and most consistent for dictation cleanup and custom prompts. "
                "Ordered from lightest to highest capacity."
            ),
        )
        non_thinking_specs = sorted(
            [spec for spec in AI_MODELS.values() if not spec.supports_thinking],
            key=lambda s: s.download_size_mb,
        )
        for spec in non_thinking_specs:
            non_thinking_group.add(self._build_ai_model_row(spec))
        catalog_page.add(non_thinking_group)

        thinking_group = Adw.PreferencesGroup(
            title="Thinking / Reasoning Models (Experimental / Advanced)",
            description=(
                "Emit internal reasoning steps before answering. Slower on CPU and more "
                "finicky than non-thinking models; best for complex restructuring."
            ),
        )
        thinking_specs = sorted(
            [spec for spec in AI_MODELS.values() if spec.supports_thinking],
            key=lambda s: s.download_size_mb,
        )
        for spec in thinking_specs:
            thinking_group.add(self._build_ai_model_row(spec))
        catalog_page.add(thinking_group)

        self._ai_stack.add_named(catalog_page, "catalog")
        return self._ai_stack

    def _build_ai_model_row(self, spec: AIModelSpec) -> Adw.ActionRow:
        ram_gb = float(self._sys_info["ram_gb"])
        suit_level, suit_label = evaluate_ram_suitability(spec.min_ram_gb, ram_gb)

        subtitle = f"{spec.download_size_mb} MB ({spec.quant})\n{spec.description}"
        row = Adw.ActionRow(
            title=GLib.markup_escape_text(spec.name),
            subtitle=GLib.markup_escape_text(subtitle),
        )
        row.set_subtitle_lines(3)

        suffix_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        suffix_box.set_valign(Gtk.Align.CENTER)

        ram_badge = Gtk.Label(label=suit_label)
        ram_badge.add_css_class("caption")
        ram_badge.add_css_class(f"badge-{suit_level}")
        suffix_box.append(ram_badge)

        progress_bar = Gtk.ProgressBar()
        progress_bar.set_size_request(150, -1)
        progress_bar.set_valign(Gtk.Align.CENTER)
        progress_bar.set_show_text(True)
        progress_bar.set_visible(False)
        suffix_box.append(progress_bar)

        cancel_btn = Gtk.Button(label="Cancel", valign=Gtk.Align.CENTER)
        cancel_btn.add_css_class("destructive-action")
        cancel_btn.set_visible(False)
        cancel_btn.connect("clicked", self._on_cancel_ai_download_clicked, spec.id)
        suffix_box.append(cancel_btn)

        primary_btn = Gtk.Button(valign=Gtk.Align.CENTER)
        primary_btn.connect("clicked", self._on_ai_primary_action_clicked, spec.id)
        suffix_box.append(primary_btn)

        delete_btn = Gtk.Button(
            icon_name="user-trash-symbolic",
            valign=Gtk.Align.CENTER,
            tooltip_text="Delete downloaded GGUF file",
        )
        delete_btn.add_css_class("flat")
        delete_btn.connect("clicked", self._on_delete_ai_model_clicked, spec.id)
        suffix_box.append(delete_btn)

        row.add_suffix(suffix_box)

        self._ai_row_widgets[spec.id] = {
            "row": row,
            "progress": progress_bar,
            "cancel": cancel_btn,
            "primary": primary_btn,
            "delete": delete_btn,
        }
        return row

    # ── State Sync ───────────────────────────────────────────────────

    def refresh_ui_state(self) -> None:
        """Refresh installed/active badges for Speech & AI Models and gate visibility."""
        # Speech Models
        active_speech_id = resolve_speech_model_id(self._config.get("model"))
        for model_id, widgets in self._speech_row_widgets.items():
            in_tab_dl = model_id in self._active_downloads
            external_dl = (not in_tab_dl) and self._model_manager.is_speech_download_active(
                model_id
            )
            downloading = in_tab_dl or external_dl
            installed = self._model_manager.is_speech_model_installed(model_id)
            is_active = model_id == active_speech_id

            progress: Gtk.ProgressBar = widgets["progress"]  # type: ignore[assignment]
            cancel: Gtk.Button = widgets["cancel"]  # type: ignore[assignment]
            primary: Gtk.Button = widgets["primary"]  # type: ignore[assignment]
            delete: Gtk.Button = widgets["delete"]  # type: ignore[assignment]

            progress.set_visible(downloading)
            cancel.set_visible(in_tab_dl)
            primary.set_visible(not downloading)

            if external_dl:
                progress.set_text("Downloading…")
                self._start_pulse_timer(f"speech:{model_id}", progress)
            elif not downloading:
                self._stop_pulse_timer(f"speech:{model_id}")

            primary.remove_css_class("suggested-action")
            if is_active and installed:
                primary.set_label("Active ✓")
                primary.set_sensitive(False)
                primary.set_tooltip_text("Currently active speech model")
            elif installed:
                primary.set_label("Select")
                primary.add_css_class("suggested-action")
                primary.set_sensitive(True)
                primary.set_tooltip_text("Switch to this speech model")
            else:
                primary.set_label("Download")
                primary.add_css_class("suggested-action")
                primary.set_sensitive(True)
                primary.set_tooltip_text(
                    "Download active speech model"
                    if is_active
                    else "Download and select this speech model"
                )

            delete.set_visible(installed and not downloading)

        # AI Gate & Models
        ai_enabled = bool(self._config.get("ai_cleaning_enabled"))
        self._ai_stack.set_visible_child_name("catalog" if ai_enabled else "gate")

        active_ai_id = self._config.get("ai_model") or ""
        for model_id, widgets in self._ai_row_widgets.items():
            downloading = model_id in self._active_ai_downloads
            installed = self._model_manager.is_ai_model_installed(model_id)
            is_active = model_id == active_ai_id

            progress = widgets["progress"]  # type: ignore[assignment]
            cancel = widgets["cancel"]  # type: ignore[assignment]
            primary = widgets["primary"]  # type: ignore[assignment]
            delete = widgets["delete"]  # type: ignore[assignment]

            progress.set_visible(downloading)
            cancel.set_visible(downloading)
            primary.set_visible(not downloading)

            primary.remove_css_class("suggested-action")
            if is_active and installed:
                primary.set_label("Active ✓")
                primary.set_sensitive(False)
            elif installed:
                primary.set_label("Select")
                primary.add_css_class("suggested-action")
                primary.set_sensitive(True)
            else:
                primary.set_label("Download")
                primary.add_css_class("suggested-action")
                primary.set_sensitive(True)

            delete.set_visible(installed and not downloading)

        self._refresh_imported_ai_rows(active_ai_id)

    def _refresh_imported_ai_rows(self, active_ai_id: str) -> None:
        for row in self._local_ai_rows:
            self._local_ai_group.remove(row)
        self._local_ai_rows.clear()

        local_models = [m for m in self._model_manager.list_installed_ai_models() if m["is_local"]]
        self._local_ai_group.set_visible(bool(local_models))

        for item in local_models:
            mid = item["id"]
            is_active = mid == active_ai_id
            row = Adw.ActionRow(
                title=GLib.markup_escape_text(item["name"]),
                subtitle=GLib.markup_escape_text(f"{item['size_mb']:.0f} MB · Local GGUF"),
            )

            btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
            btn_box.set_valign(Gtk.Align.CENTER)

            sel_btn = Gtk.Button(label="Active ✓" if is_active else "Select")
            if is_active:
                sel_btn.set_sensitive(False)
            else:
                sel_btn.add_css_class("suggested-action")
                sel_btn.connect("clicked", lambda _b, m=mid: self._select_ai_model(m))
            btn_box.append(sel_btn)

            del_btn = Gtk.Button(
                icon_name="user-trash-symbolic",
                tooltip_text="Delete imported GGUF model",
            )
            del_btn.add_css_class("flat")
            del_btn.connect("clicked", self._on_delete_ai_model_clicked, mid)
            btn_box.append(del_btn)

            row.add_suffix(btn_box)
            self._local_ai_group.add(row)
            self._local_ai_rows.append(row)

    # ── Speech Model Actions ─────────────────────────────────────────

    def _on_primary_action_clicked(self, _btn: Gtk.Button, model_id: str) -> None:
        if self._model_manager.is_speech_model_installed(model_id):
            self._select_model(model_id)
        else:
            self._start_download(model_id)

    def _select_model(self, model_id: str, show_toast: bool = True) -> None:
        self._config.set("model", model_id)
        spec = SPEECH_MODELS[model_id]
        logger.info("Active speech model changed to: %s (%s)", spec.name, model_id)
        self._win.notify_model_changed()
        if show_toast:
            self._win.show_toast(f"Selected {spec.name}")

    def _start_download(self, model_id: str) -> None:
        if model_id in self._active_downloads or self._model_manager.is_speech_download_active(
            model_id
        ):
            return
        spec = SPEECH_MODELS[model_id]
        cancel_event = threading.Event()
        self._active_downloads[model_id] = cancel_event
        self.refresh_ui_state()

        widgets = self._speech_row_widgets.get(model_id)
        if widgets:
            bar: Gtk.ProgressBar = widgets["progress"]  # type: ignore[assignment]
            bar.set_fraction(0.0)
            bar.set_text("Connecting…")
            self._start_pulse_timer(f"speech:{model_id}", bar)

        self._win.show_toast(f"Downloading {spec.name}…")

        thread = threading.Thread(
            target=self._download_worker,
            args=(model_id, cancel_event),
            daemon=True,
        )
        thread.start()

    def _download_worker(self, model_id: str, cancel_event: threading.Event) -> None:
        spec = SPEECH_MODELS[model_id]
        last_emit = [0.0]
        last_phase = [""]

        def on_progress(current: int, total: int, phase: str) -> None:
            now = time.monotonic()
            phase_changed = phase != last_phase[0]
            done = total > 0 and current >= total
            if phase_changed or done or (now - last_emit[0]) >= 0.1:
                last_emit[0] = now
                last_phase[0] = phase
                GLib.idle_add(self._update_row_progress, model_id, current, total, phase)

        try:
            self._model_manager.download_speech_model(
                model_id=model_id,
                progress_callback=on_progress,
                cancel_event=cancel_event,
            )
            GLib.idle_add(self._on_download_finished, model_id, None)
        except DownloadCancelledError:
            GLib.idle_add(self._on_download_finished, model_id, "cancelled")
        except Exception as exc:
            logger.error("Failed downloading '%s': %s", spec.name, exc)
            GLib.idle_add(self._on_download_finished, model_id, str(exc))

    def _update_row_progress(self, model_id: str, current: int, total: int, phase: str) -> bool:
        if model_id not in self._active_downloads:
            return False
        widgets = self._speech_row_widgets.get(model_id)
        if not widgets:
            return False
        bar: Gtk.ProgressBar = widgets["progress"]  # type: ignore[assignment]
        pulse_key = f"speech:{model_id}"
        if phase == "connecting":
            bar.set_text("Connecting…")
            self._start_pulse_timer(pulse_key, bar)
        elif phase == "extracting":
            bar.set_text("Extracting…")
            self._start_pulse_timer(pulse_key, bar)
        elif total > 0:
            self._stop_pulse_timer(pulse_key)
            frac = min(1.0, max(0.0, current / total))
            mb_cur = current / (1024 * 1024)
            bar.set_fraction(frac)
            bar.set_text(f"{int(frac * 100)}% ({mb_cur:.0f} MB)")
        else:
            mb_cur = current / (1024 * 1024)
            bar.set_text(f"{mb_cur:.0f} MB…")
            self._start_pulse_timer(pulse_key, bar)
        return False

    def _on_download_finished(self, model_id: str, error: str | None) -> bool:
        self._active_downloads.pop(model_id, None)
        self._stop_pulse_timer(f"speech:{model_id}")
        widgets = self._speech_row_widgets.get(model_id)
        if widgets:
            bar: Gtk.ProgressBar = widgets["progress"]  # type: ignore[assignment]
            bar.set_fraction(0.0)
            bar.set_text("")
        spec = SPEECH_MODELS[model_id]

        if error == "cancelled":
            self._win.show_toast(f"Cancelled {spec.name} download")
        elif error:
            self._win.show_error_dialog("Download Failed", f"{spec.name}: {error}")
        else:
            self._select_model(model_id, show_toast=False)
            self._win.show_toast(f"Downloaded and selected {spec.name}")

        self.refresh_ui_state()
        self._win.refresh_all_views()
        return False

    def _on_cancel_download_clicked(self, _btn: Gtk.Button, model_id: str) -> None:
        ev = self._active_downloads.get(model_id)
        if ev:
            ev.set()

    def _on_delete_model_clicked(self, _btn: Gtk.Button, model_id: str) -> None:
        spec = SPEECH_MODELS[model_id]
        size_mb = self._model_manager.get_installed_size_mb(model_id)
        dialog = Adw.AlertDialog.new(
            f"Delete {spec.name}?",
            f"This removes {size_mb:.0f} MB from managed model storage. You can re-download anytime.",
        )
        dialog.add_response("cancel", "Cancel")
        dialog.add_response("delete", "Delete")
        dialog.set_response_appearance("delete", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        dialog.connect("response", self._on_delete_confirmed, model_id)
        dialog.present(self._win)

    def _on_delete_confirmed(self, _dialog: Adw.AlertDialog, response: str, model_id: str) -> None:
        if response != "delete":
            return
        if self._win._transcriber.loaded_model_id == model_id:
            self._win._transcriber.unload()
        self._model_manager.delete_speech_model(model_id)
        self.refresh_ui_state()
        self._win.refresh_all_views()
        self._win.show_toast(f"Deleted {SPEECH_MODELS[model_id].name}")

    def _on_recommend_clicked(self, _btn: Gtk.Button) -> None:
        info = self._sys_info
        model_id, explanation = recommend_model(float(info["ram_gb"]), int(info["cpu_cores"]))
        spec = SPEECH_MODELS[model_id]
        dialog = Adw.AlertDialog.new(
            f"Recommended: {spec.name}",
            f"Your system has {info['ram_gb']:.1f} GB RAM and {info['cpu_cores']} CPU threads.\n\n"
            f"{explanation}",
        )
        dialog.add_response("close", "OK")
        dialog.add_response(
            "apply",
            (
                "Select and Download"
                if not self._model_manager.is_speech_model_installed(model_id)
                else "Select Model"
            ),
        )
        dialog.set_response_appearance("apply", Adw.ResponseAppearance.SUGGESTED)
        dialog.set_default_response("apply")
        dialog.set_close_response("close")
        dialog.connect("response", self._on_recommend_response, model_id)
        dialog.present(self._win)

    def _on_recommend_response(
        self, _dialog: Adw.AlertDialog, response: str, model_id: str
    ) -> None:
        if response != "apply":
            return
        if self._model_manager.is_speech_model_installed(model_id):
            self._select_model(model_id)
        else:
            self._start_download(model_id)

    # ── AI Model Actions (Download / Import / Select / Delete) ───────

    def _on_ai_primary_action_clicked(self, _btn: Gtk.Button, model_id: str) -> None:
        if self._model_manager.is_ai_model_installed(model_id):
            self._select_ai_model(model_id)
        else:
            self._start_ai_download(model_id)

    def _select_ai_model(self, model_id: str, show_toast: bool = True) -> None:
        self._config.set("ai_model", model_id)
        display = get_ai_model_display_name(model_id)
        logger.info("Active AI model changed to: %s (%s)", display, model_id)
        self._win.notify_ai_model_changed()
        if show_toast:
            self._win.show_toast(f"Selected AI model: {display}")

    def _start_ai_download(self, model_id: str) -> None:
        if model_id in self._active_ai_downloads or self._model_manager.is_ai_download_active(
            model_id
        ):
            return
        spec = AI_MODELS[model_id]
        cancel_event = threading.Event()
        self._active_ai_downloads[model_id] = cancel_event
        self.refresh_ui_state()

        widgets = self._ai_row_widgets.get(model_id)
        if widgets:
            bar: Gtk.ProgressBar = widgets["progress"]  # type: ignore[assignment]
            bar.set_fraction(0.0)
            bar.set_text("Connecting…")
            self._start_pulse_timer(f"ai:{model_id}", bar)

        self._win.show_toast(f"Downloading {spec.name}…")

        thread = threading.Thread(
            target=self._ai_download_worker,
            args=(model_id, cancel_event),
            daemon=True,
        )
        thread.start()

    def _ai_download_worker(self, model_id: str, cancel_event: threading.Event) -> None:
        spec = AI_MODELS[model_id]
        last_emit = [0.0]
        last_phase = [""]

        def on_progress(current: int, total: int, phase: str) -> None:
            now = time.monotonic()
            phase_changed = phase != last_phase[0]
            done = total > 0 and current >= total
            if phase_changed or done or (now - last_emit[0]) >= 0.1:
                last_emit[0] = now
                last_phase[0] = phase
                GLib.idle_add(self._update_ai_row_progress, model_id, current, total, phase)

        try:
            self._model_manager.download_ai_model(
                model_id=model_id,
                progress_callback=on_progress,
                cancel_event=cancel_event,
            )
            GLib.idle_add(self._on_ai_download_finished, model_id, None)
        except DownloadCancelledError:
            GLib.idle_add(self._on_ai_download_finished, model_id, "cancelled")
        except Exception as exc:
            logger.error("Failed downloading AI model '%s': %s", spec.name, exc)
            GLib.idle_add(self._on_ai_download_finished, model_id, str(exc))

    def _update_ai_row_progress(self, model_id: str, current: int, total: int, phase: str) -> bool:
        if model_id not in self._active_ai_downloads:
            return False
        widgets = self._ai_row_widgets.get(model_id)
        if not widgets:
            return False
        bar: Gtk.ProgressBar = widgets["progress"]  # type: ignore[assignment]
        pulse_key = f"ai:{model_id}"
        if phase == "connecting":
            bar.set_text("Connecting…")
            self._start_pulse_timer(pulse_key, bar)
        elif phase == "verifying":
            bar.set_text("Verifying…")
            self._start_pulse_timer(pulse_key, bar)
        elif total > 0:
            self._stop_pulse_timer(pulse_key)
            frac = min(1.0, max(0.0, current / total))
            mb_cur = current / (1024 * 1024)
            bar.set_fraction(frac)
            bar.set_text(f"{int(frac * 100)}% ({mb_cur:.0f} MB)")
        else:
            mb_cur = current / (1024 * 1024)
            bar.set_text(f"{mb_cur:.0f} MB…")
            self._start_pulse_timer(pulse_key, bar)
        return False

    def _on_ai_download_finished(self, model_id: str, error: str | None) -> bool:
        self._active_ai_downloads.pop(model_id, None)
        self._stop_pulse_timer(f"ai:{model_id}")
        widgets = self._ai_row_widgets.get(model_id)
        if widgets:
            bar: Gtk.ProgressBar = widgets["progress"]  # type: ignore[assignment]
            bar.set_fraction(0.0)
            bar.set_text("")
        spec = AI_MODELS[model_id]

        if error == "cancelled":
            self._win.show_toast(f"Cancelled {spec.name} download")
        elif error:
            self._win.show_error_dialog("AI Model Download Failed", f"{spec.name}: {error}")
        else:
            self._select_ai_model(model_id, show_toast=False)
            self._win.show_toast(f"Downloaded and selected {spec.name}")

        self.refresh_ui_state()
        self._win.refresh_all_views()
        return False

    def _on_cancel_ai_download_clicked(self, _btn: Gtk.Button, model_id: str) -> None:
        ev = self._active_ai_downloads.get(model_id)
        if ev:
            ev.set()

    def _on_import_gguf_clicked(self, _btn: Gtk.Button) -> None:
        dialog = Gtk.FileDialog()
        dialog.set_title("Import Local .gguf Model")

        gguf_filter = Gtk.FileFilter()
        gguf_filter.set_name("GGUF Models (*.gguf)")
        gguf_filter.add_pattern("*.gguf")
        gguf_filter.add_pattern("*.GGUF")
        filters = Gtk.FilterListModel() if False else None  # noqa: F841
        from gi.repository import Gio

        store = Gio.ListStore.new(Gtk.FileFilter)
        store.append(gguf_filter)
        dialog.set_filters(store)
        dialog.set_default_filter(gguf_filter)

        dialog.open(self._win, None, self._on_import_gguf_selected)

    def _on_import_gguf_selected(self, dialog: Gtk.FileDialog, result) -> None:
        try:
            gfile = dialog.open_finish(result)
            if not gfile:
                return
            path = gfile.get_path()
            if not path:
                return
        except GLib.Error:
            return

        self._import_btn.set_sensitive(False)
        self._import_btn.set_label("Importing…")

        def _worker():
            try:
                model_id, display = self._model_manager.import_local_gguf(path)
                GLib.idle_add(self._on_import_gguf_done, model_id, display, None)
            except Exception as exc:
                GLib.idle_add(self._on_import_gguf_done, "", "", str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_import_gguf_done(self, model_id: str, display: str, error: str | None) -> bool:
        self._import_btn.set_sensitive(True)
        self._import_btn.set_label("Import .gguf…")
        if error:
            self._win.show_error_dialog("Import Failed", error)
        else:
            self._select_ai_model(model_id)
            self._win.show_toast(f"Imported {display}")
        self.refresh_ui_state()
        self._win.refresh_all_views()
        return False

    def _on_delete_ai_model_clicked(self, _btn: Gtk.Button, model_id: str) -> None:
        display = get_ai_model_display_name(model_id)
        size_mb = self._model_manager.get_ai_installed_size_mb(model_id)
        dialog = Adw.AlertDialog.new(
            f"Delete {display}?",
            f"This removes {size_mb:.0f} MB from managed cleanup-models storage.",
        )
        dialog.add_response("cancel", "Cancel")
        dialog.add_response("delete", "Delete")
        dialog.set_response_appearance("delete", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        dialog.connect("response", self._on_delete_ai_confirmed, model_id)
        dialog.present(self._win)

    def _on_delete_ai_confirmed(
        self, _dialog: Adw.AlertDialog, response: str, model_id: str
    ) -> None:
        if response != "delete":
            return
        display = get_ai_model_display_name(model_id)
        if self._win._ai_engine.loaded_model_id == model_id:
            self._win._ai_engine.eject()
        self._model_manager.delete_ai_model(model_id)
        if self._config.get("ai_model") == model_id:
            self._config.set("ai_model", "")
        self.refresh_ui_state()
        self._win.refresh_all_views()
        self._win.show_toast(f"Deleted {display}")
