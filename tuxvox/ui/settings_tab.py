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

"""Settings tab (50/50 Speech Settings | AI Settings) for TuxVox."""

from __future__ import annotations

import copy
import os
import threading
import time
from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gdk, GLib, Gtk
import numpy as np
import sounddevice as sd

from tuxvox.config import DEFAULT_BROOM_SYSTEM_PROMPT, DEFAULT_CUSTOM_SYSTEM_PROMPT
from tuxvox.inline.hotkey_manager import (
    canonical_key_display,
    format_hotkey_display,
)
from tuxvox.logger import logger
from tuxvox.models import (
    get_ai_model_display_name,
    get_speech_model_spec,
    resolve_speech_model_id,
)
from tuxvox.paths import get_repo_root
from tuxvox.recorder import Recorder
from tuxvox.ui.widgets import AILogViewerWindow, ReadableComboRow, SegmentedTabs

if TYPE_CHECKING:
    from tuxvox.app_window import AppWindow

# Language list for multilingual Whisper models
LANGUAGES: list[tuple[str, str]] = [
    ("auto", "Auto-Detect"),
    ("en", "English"),
    ("es", "Spanish"),
    ("fr", "French"),
    ("de", "German"),
    ("it", "Italian"),
    ("pt", "Portuguese"),
    ("zh", "Chinese"),
    ("ja", "Japanese"),
    ("ko", "Korean"),
    ("ru", "Russian"),
    ("ar", "Arabic"),
    ("hi", "Hindi"),
    ("nl", "Dutch"),
    ("pl", "Polish"),
    ("sv", "Swedish"),
    ("tr", "Turkish"),
    ("uk", "Ukrainian"),
    ("vi", "Vietnamese"),
    ("th", "Thai"),
    ("id", "Indonesian"),
    ("cs", "Czech"),
    ("ro", "Romanian"),
    ("da", "Danish"),
    ("fi", "Finnish"),
    ("el", "Greek"),
    ("he", "Hebrew"),
    ("hu", "Hungarian"),
    ("no", "Norwegian"),
    ("sk", "Slovak"),
    ("ca", "Catalan"),
    ("hr", "Croatian"),
    ("bg", "Bulgarian"),
    ("ms", "Malay"),
    ("ta", "Tamil"),
    ("ur", "Urdu"),
]

_DICTATION_MODES: list[tuple[str, str]] = [
    ("live_streaming", "Live Streaming Preview"),
    ("transcribe_on_stop", "Transcribe on Stop"),
]

_LIFECYCLE_MODES: list[tuple[str, str]] = [
    ("cold_start", "Cold Start / Dump"),
    ("keep_warm", "Keep Warm (Idle Timeout)"),
]

_IDLE_TIMEOUT_OPTIONS: list[tuple[int, str]] = [
    (60, "1 minute"),
    (180, "3 minutes"),
    (300, "5 minutes"),
    (600, "10 minutes"),
    (900, "15 minutes"),
    (1800, "30 minutes"),
]

_CONTEXT_WINDOW_OPTIONS: list[int] = [1024, 2048, 3072, 4096, 8192]

_PROOFREADING_SCOPES: list[tuple[str, str]] = [
    ("sentence", "Sentence-by-Sentence"),
    ("whole", "Whole Input"),
]

_SENTENCE_REVIEW_MODES: list[tuple[str, str]] = [
    ("auto", "Auto (Skip Unchanged)"),
    ("granular", "Granular (Every Sentence)"),
]

_RESOURCE_GUARDRAIL_MODES: list[tuple[str, str]] = [
    ("smart", "Smart / Dynamic"),
    ("safe", "Safe / Reject"),
    ("none", "No Guardrails"),
]


class SettingsTab(Gtk.Box):
    """Tab 3: Settings — 50% Speech Settings | 50% AI Settings."""

    def __init__(self, app_window: AppWindow) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self._win = app_window
        self._config = app_window._config

        # Mic test state (only runs while Settings → Speech is visible & idle)
        self._test_stream: sd.InputStream | None = None
        self._test_audio_level: float = 0.0
        self._test_timer_id: int = 0
        self._is_visible_on_screen = False
        self._devices: list[dict] = []
        self._ai_model_ids: list[str] = [""]
        self._syncing_ai_ui = False
        self._ai_log_viewer: AILogViewerWindow | None = None

        self._tabs = SegmentedTabs()
        self._speech_page = self._build_speech_settings_page()
        self._ai_page = self._build_ai_settings_page()

        self._tabs.add_tab("speech", "Speech Settings", self._speech_page)
        self._tabs.add_tab("ai", "AI Settings", self._ai_page)
        self._tabs.connect_tab_changed(self._on_subtab_changed)
        self.append(self._tabs)

        self.refresh_ui_state()

    def set_subtab(self, name: str) -> None:
        self._tabs.set_active_tab(name)

    def set_tab_visible(self, visible: bool) -> None:
        """Notify SettingsTab whether it is the currently active top-level tab."""
        self._is_visible_on_screen = visible
        if visible and self._tabs.get_active_tab() == "speech" and not self._win._is_recording:
            self.start_mic_test()
        else:
            self.stop_mic_test()

    def _on_subtab_changed(self, subtab: str) -> None:
        if self._is_visible_on_screen and subtab == "speech" and not self._win._is_recording:
            self.start_mic_test()
        else:
            self.stop_mic_test()

    # ── Left 50%: Speech Settings ────────────────────────────────────

    def _build_speech_settings_page(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_hexpand(True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        clamp = Adw.Clamp(maximum_size=740)
        clamp.set_margin_start(16)
        clamp.set_margin_end(16)
        clamp.set_margin_top(8)
        clamp.set_margin_bottom(24)

        page = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=20)

        # ── Dictation Behavior Group ──
        dict_group = Adw.PreferencesGroup(
            title="Dictation Behavior",
            description="Control how speech is captured and displayed inside Test Field.",
        )
        page.append(dict_group)

        # Dictation Mode
        self._dictation_mode_combo = ReadableComboRow(
            title="Dictation Mode",
            subtitle=(
                "Live Streaming Preview (default) shows text as you speak and runs a final "
                "accuracy pass on stop. Inline Mode always waits for the finalized utterance."
            ),
            dropdown_width=235,
        )
        self._dictation_mode_combo.set_model(
            Gtk.StringList.new([lbl for _, lbl in _DICTATION_MODES])
        )
        cur_mode = self._config.get("dictation_mode") or "live_streaming"
        for i, (key, _) in enumerate(_DICTATION_MODES):
            if key == cur_mode:
                self._dictation_mode_combo.set_selected(i)
                break
        self._dictation_mode_combo.connect("notify::selected", self._on_dictation_mode_changed)
        dict_group.add(self._dictation_mode_combo)

        # Auto-Stop on Silence
        silence_on = bool(self._config.get("auto_stop_silence"))
        self._silence_switch = Adw.SwitchRow(
            title="Auto-Stop on Silence",
            subtitle=(
                "Automatically stop recording after you finish speaking and pause "
                "(works in both Test Field and Inline Mode)."
            ),
        )
        self._silence_switch.set_active(silence_on)
        self._silence_switch.connect("notify::active", self._on_silence_toggled)
        dict_group.add(self._silence_switch)

        # Silence Duration Slider
        dur_val = float(self._config.get("silence_duration_sec") or 2.0)
        self._silence_dur_row = Adw.ActionRow(
            title="Silence Duration",
            subtitle="How long to wait after speech stops before ending the recording.",
        )
        dur_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        dur_box.set_valign(Gtk.Align.CENTER)
        dur_box.set_size_request(220, -1)

        self._silence_dur_scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, 0.5, 5.0, 0.5
        )
        self._silence_dur_scale.set_hexpand(True)
        self._silence_dur_scale.set_draw_value(False)
        self._silence_dur_scale.set_value(dur_val)
        self._silence_dur_scale.connect("value-changed", self._on_silence_dur_changed)
        dur_box.append(self._silence_dur_scale)

        self._silence_dur_label = Gtk.Label(label=f"{dur_val:.1f} s")
        self._silence_dur_label.set_width_chars(5)
        self._silence_dur_label.add_css_class("dim-label")
        dur_box.append(self._silence_dur_label)

        self._silence_dur_row.add_suffix(dur_box)
        self._silence_dur_row.set_visible(silence_on)
        dict_group.add(self._silence_dur_row)

        # ── Speech Memory Lifecycle Group ──
        mem_group = Adw.PreferencesGroup(
            title="Speech Memory Lifecycle",
            description="Balance instant dictation responsiveness against zero idle RAM usage.",
        )
        page.append(mem_group)

        self._lifecycle_combo = ReadableComboRow(
            title="Model Memory Policy",
            subtitle=(
                "Cold Start / Dump (default) unloads immediately after every run to free RAM; "
                "Keep Warm caches until idle."
            ),
            dropdown_width=245,
        )
        self._lifecycle_combo.set_model(Gtk.StringList.new([lbl for _, lbl in _LIFECYCLE_MODES]))
        cur_lc = self._config.get("speech_memory_lifecycle") or "cold_start"
        for i, (key, _) in enumerate(_LIFECYCLE_MODES):
            if key == cur_lc:
                self._lifecycle_combo.set_selected(i)
                break
        self._lifecycle_combo.connect("notify::selected", self._on_lifecycle_changed)
        mem_group.add(self._lifecycle_combo)

        # Idle timeout selector (visible when Keep Warm)
        self._idle_timeout_combo = ReadableComboRow(
            title="Idle Unload Timeout",
            subtitle="Unload the speech model automatically after this period of inactivity.",
            dropdown_width=175,
        )
        self._idle_timeout_combo.set_model(
            Gtk.StringList.new([lbl for _, lbl in _IDLE_TIMEOUT_OPTIONS])
        )
        cur_timeout = int(self._config.get("speech_idle_timeout_sec") or 300)
        for i, (sec, _) in enumerate(_IDLE_TIMEOUT_OPTIONS):
            if sec == cur_timeout:
                self._idle_timeout_combo.set_selected(i)
                break
        self._idle_timeout_combo.connect("notify::selected", self._on_idle_timeout_changed)
        self._idle_timeout_combo.set_visible(cur_lc == "keep_warm")
        mem_group.add(self._idle_timeout_combo)

        # Live resident status + Unload Now
        self._mem_status_row = Adw.ActionRow(
            title="Resident Speech Model",
            subtitle="Unloaded (clean RAM)",
        )
        self._unload_btn = Gtk.Button(label="Unload Now", valign=Gtk.Align.CENTER)
        self._unload_btn.set_sensitive(False)
        self._unload_btn.connect("clicked", self._on_unload_now_clicked)
        self._mem_status_row.add_suffix(self._unload_btn)
        mem_group.add(self._mem_status_row)

        # ── Input & Language Group ──
        input_group = Adw.PreferencesGroup(
            title="Microphone &amp; Language",
            description="Configure your audio input device and language capabilities.",
        )
        page.append(input_group)

        self._devices = Recorder.list_devices()
        device_names = ["Default System Microphone"] + [d["name"] for d in self._devices]
        self._mic_combo = ReadableComboRow(
            title="Input Microphone",
            subtitle="Saved by device name so your choice survives reboots.",
            dropdown_width=260,
        )
        self._mic_combo.set_model(Gtk.StringList.new(device_names))

        current_mic = self._config.get("microphone")
        if current_mic == "default":
            self._mic_combo.set_selected(0)
        else:
            for i, d in enumerate(self._devices):
                if d["name"] == current_mic or str(d.get("index")) == str(current_mic):
                    self._mic_combo.set_selected(i + 1)
                    break
        self._mic_combo.connect("notify::selected", self._on_mic_changed)
        input_group.add(self._mic_combo)

        # Auto-Configure Microphone
        auto_cfg_row = Adw.ActionRow(
            title="Auto-Configure Microphone",
            subtitle="Tests all microphones and selects the clearest one while you speak.",
        )
        auto_cfg_btn = Gtk.Button(label="Auto-Configure", valign=Gtk.Align.CENTER)
        auto_cfg_btn.add_css_class("suggested-action")
        auto_cfg_btn.connect("clicked", lambda *_: self.open_autoconfig_mic_dialog())
        auto_cfg_row.add_suffix(auto_cfg_btn)
        input_group.add(auto_cfg_row)

        # Live Test Microphone bar
        self._mic_level_bar = Gtk.LevelBar()
        self._mic_level_bar.set_min_value(0.0)
        self._mic_level_bar.set_max_value(1.0)
        self._mic_level_bar.set_valign(Gtk.Align.CENTER)
        self._mic_level_bar.set_size_request(-1, 8)
        self._mic_level_bar.set_hexpand(True)

        test_row = Adw.ActionRow(
            title="Test Microphone",
            subtitle="Speak to verify TuxVox is receiving audio.",
        )
        level_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL)
        level_box.set_valign(Gtk.Align.CENTER)
        level_box.set_size_request(200, -1)
        level_box.append(self._mic_level_bar)
        test_row.add_suffix(level_box)
        input_group.add(test_row)

        # Spoken Language (capability-gated per active engine)
        self._lang_combo = ReadableComboRow(title="Spoken Language", dropdown_width=200)
        self._lang_combo.set_model(Gtk.StringList.new([name for _, name in LANGUAGES]))
        current_lang = self._config.get("language") or "auto"
        for i, (code, _) in enumerate(LANGUAGES):
            if code == current_lang:
                self._lang_combo.set_selected(i)
                break
        self._lang_combo.connect("notify::selected", self._on_language_changed)
        input_group.add(self._lang_combo)

        # ── Display & Formatting Group ──
        display_group = Adw.PreferencesGroup(
            title="Display &amp; Formatting",
            description="Customize punctuation, spacing, and text reveal behavior.",
        )
        page.append(display_group)

        self._punctuation_switch = Adw.SwitchRow(
            title="Include Punctuation",
            subtitle=(
                "When OFF, punctuation is stripped while safely preserving contractions "
                "(that's) and hyphenated words (well-known) before Catchwords run."
            ),
        )
        self._punctuation_switch.set_active(bool(self._config.get("punctuation", True)))
        self._punctuation_switch.connect("notify::active", self._on_punctuation_changed)
        display_group.add(self._punctuation_switch)

        self._paragraph_switch = Adw.SwitchRow(
            title="Paragraph Mode",
            subtitle="Append new dictations on the same line instead of starting a new paragraph.",
        )
        self._paragraph_switch.set_active(bool(self._config.get("paragraph_mode", True)))
        self._paragraph_switch.connect("notify::active", self._on_paragraph_changed)
        display_group.add(self._paragraph_switch)

        # ── History Group ──
        history_group = Adw.PreferencesGroup(
            title="History",
            description="Optionally save daily transcription logs locally on disk.",
        )
        page.append(history_group)

        save_hist = bool(self._config.get("save_history"))
        self._history_switch = Adw.SwitchRow(
            title="Save Transcriptions to File",
            subtitle="Writes timestamped Panel Mode and Inline Mode transcripts to daily text files.",
        )
        self._history_switch.set_active(save_hist)
        self._history_switch.connect("notify::active", self._on_history_toggled)
        history_group.add(self._history_switch)

        self._history_path_row = Adw.ActionRow(
            title="Save Location",
            subtitle=self._config.get("history_path") or "Not set",
        )
        browse_btn = Gtk.Button(label="Browse…", valign=Gtk.Align.CENTER)
        browse_btn.connect("clicked", self._on_browse_history_path)
        self._history_path_row.add_suffix(browse_btn)
        self._history_path_row.set_visible(save_hist)
        history_group.add(self._history_path_row)

        # ── Inline Mode Group ──
        self._build_inline_mode_group(page)

        clamp.set_child(page)
        scroll.set_child(clamp)
        return scroll

    def _build_inline_mode_group(self, page: Gtk.Box) -> None:
        inline_group = Adw.PreferencesGroup(
            title="Inline Mode",
            description=(
                "Dictate directly into any focused Linux application using a global shortcut. "
                "Always waits for the finalized utterance before typing."
            ),
        )
        page.append(inline_group)

        inline_active = bool(self._config.get("inline_mode"))
        self._inline_toggle = Adw.SwitchRow(
            title="Enable Inline Mode",
            subtitle="Types finalized speech straight into your active window via /dev/uinput.",
        )
        self._inline_toggle.set_active(inline_active)
        self._inline_toggle.connect("notify::active", self._on_inline_mode_toggled)
        inline_group.add(self._inline_toggle)

        current_hotkey = self._config.get("global_hotkey") or "ctrl+shift+l"
        self._hotkey_row = Adw.ActionRow(
            title="Record Shortcut",
            subtitle=format_hotkey_display(current_hotkey),
        )
        change_btn = Gtk.Button(label="Change", valign=Gtk.Align.CENTER)
        change_btn.connect("clicked", self._on_change_hotkey_clicked)
        self._hotkey_row.add_suffix(change_btn)
        self._hotkey_row.set_visible(inline_active)
        inline_group.add(self._hotkey_row)

        self._uinput_row = Adw.ActionRow(
            title="Inline Typing Permissions (/dev/uinput)",
            subtitle="View terminal command to configure uinput access.",
        )
        view_cmd_btn = Gtk.Button(label="View Command", valign=Gtk.Align.CENTER)
        view_cmd_btn.connect("clicked", lambda *_: self.show_uinput_setup_dialog(required=False))
        self._uinput_row.add_suffix(view_cmd_btn)
        self._uinput_row.set_visible(inline_active)
        inline_group.add(self._uinput_row)

    # ── Right 50%: AI Settings (Master Gate + Shared Header + Broom) ─

    def _build_ai_settings_page(self) -> Gtk.Widget:
        scroll = Gtk.ScrolledWindow()
        scroll.set_vexpand(True)
        scroll.set_hexpand(True)
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)

        clamp = Adw.Clamp(maximum_size=740)
        clamp.set_margin_start(16)
        clamp.set_margin_end(16)
        clamp.set_margin_top(8)
        clamp.set_margin_bottom(24)

        wrapper = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)

        # Master Opt-In Toggle always visible at top
        master_group = Adw.PreferencesGroup(
            title="Local AI Cleaning (Experimental)",
            description=(
                "Opt-in offline CPU proofreading powered by embedded llama.cpp (no Ollama, "
                "zero cloud APIs). Leave OFF for lightweight Pure-STT dictation."
            ),
        )
        self._ai_master_switch = Adw.SwitchRow(
            title="Enable Local AI Cleaning (Experimental)",
            subtitle="Unlocks AI Engines, AI Inspector terminal, Broom proofreading, and Auto-Groom.",
        )
        self._ai_master_switch.set_active(bool(self._config.get("ai_cleaning_enabled")))
        self._ai_master_switch.connect("notify::active", self._on_ai_master_toggled)
        master_group.add(self._ai_master_switch)
        wrapper.append(master_group)

        # Revealed when Local AI Cleaning is ON
        self._ai_body_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)

        # ── Shared Header (Active Model / Memory Lifecycle / Diagnostics) ──
        shared_group = Adw.PreferencesGroup(
            title="Shared AI Engine &amp; Lifecycle",
            description="Active model, memory lifecycle, and diagnostic logs shared across AI tools.",
        )

        # Active AI Model selector (supports Pure-STT fallback when None)
        self._ai_model_combo = ReadableComboRow(
            title="Active AI Model",
            subtitle="Choose an installed GGUF model, or leave on None for Pure-STT fallback.",
            dropdown_width=285,
        )
        self._ai_model_combo.connect("notify::selected", self._on_ai_model_combo_changed)
        shared_group.add(self._ai_model_combo)

        # AI Memory Lifecycle
        self._ai_lifecycle_combo = ReadableComboRow(
            title="AI Memory Lifecycle",
            subtitle=(
                "Cold Start / Dump (default) unloads immediately after every pass; "
                "Keep Warm caches until idle."
            ),
            dropdown_width=245,
        )
        self._ai_lifecycle_combo.set_model(
            Gtk.StringList.new([lbl for _, lbl in _LIFECYCLE_MODES])
        )
        cur_ai_lc = self._config.get("ai_memory_lifecycle") or "cold_start"
        for i, (key, _) in enumerate(_LIFECYCLE_MODES):
            if key == cur_ai_lc:
                self._ai_lifecycle_combo.set_selected(i)
                break
        self._ai_lifecycle_combo.connect("notify::selected", self._on_ai_lifecycle_changed)
        shared_group.add(self._ai_lifecycle_combo)

        # AI Idle Timeout (visible when Keep Warm)
        self._ai_idle_timeout_combo = ReadableComboRow(
            title="AI Idle Unload Timeout",
            subtitle="Automatically eject the AI model after this period of inactivity.",
            dropdown_width=175,
        )
        self._ai_idle_timeout_combo.set_model(
            Gtk.StringList.new([lbl for _, lbl in _IDLE_TIMEOUT_OPTIONS])
        )
        cur_ai_timeout = int(self._config.get("ai_idle_timeout_sec") or 300)
        for i, (sec, _) in enumerate(_IDLE_TIMEOUT_OPTIONS):
            if sec == cur_ai_timeout:
                self._ai_idle_timeout_combo.set_selected(i)
                break
        self._ai_idle_timeout_combo.connect("notify::selected", self._on_ai_idle_timeout_changed)
        self._ai_idle_timeout_combo.set_visible(cur_ai_lc == "keep_warm")
        shared_group.add(self._ai_idle_timeout_combo)

        # Resource & Context Guardrails (Smart / Dynamic | Safe / Reject | No Guardrails)
        self._ai_guardrail_combo = ReadableComboRow(
            title="Resource &amp; Context Guardrails",
            subtitle=(
                "Smart / Dynamic (default) auto-scales context up to 16,384 tokens or reroutes "
                "to a smaller installed .gguf on low RAM. Safe / Reject strictly enforces limits."
            ),
            dropdown_width=215,
        )
        self._ai_guardrail_combo.set_model(
            Gtk.StringList.new([lbl for _, lbl in _RESOURCE_GUARDRAIL_MODES])
        )
        cur_guard = self._config.get("ai_resource_guardrail") or "smart"
        for i, (key, _) in enumerate(_RESOURCE_GUARDRAIL_MODES):
            if key == cur_guard:
                self._ai_guardrail_combo.set_selected(i)
                break
        self._ai_guardrail_combo.connect("notify::selected", self._on_ai_guardrail_changed)
        shared_group.add(self._ai_guardrail_combo)

        # Resident AI Model status + safe abort-before-unload Eject button
        self._ai_mem_status_row = Adw.ActionRow(
            title="Resident AI Model",
            subtitle="Unloaded (0 MB AI model RAM)",
        )
        self._ai_eject_btn = Gtk.Button(label="Eject", valign=Gtk.Align.CENTER)
        self._ai_eject_btn.add_css_class("destructive-action")
        self._ai_eject_btn.set_sensitive(False)
        self._ai_eject_btn.set_tooltip_text("Safely aborts any active pass and unloads model RAM")
        self._ai_eject_btn.connect("clicked", self._on_ai_eject_clicked)
        self._ai_mem_status_row.add_suffix(self._ai_eject_btn)
        shared_group.add(self._ai_mem_status_row)

        # AI Diagnostic Log (View Log + Copy Log)
        ai_log_row = Adw.ActionRow(
            title="AI Diagnostic Log",
            subtitle="Inspect or copy AI pass timings, raw/final outputs, and safeguard verdicts.",
        )
        ai_log_btns = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        ai_log_btns.set_valign(Gtk.Align.CENTER)
        ai_view_btn = Gtk.Button(label="View Log")
        ai_view_btn.connect("clicked", self._on_view_ai_log_clicked)
        self._ai_copy_log_btn = Gtk.Button(label="Copy Log")
        self._ai_copy_log_btn.connect("clicked", self._on_copy_ai_log_clicked)
        ai_log_btns.append(ai_view_btn)
        ai_log_btns.append(self._ai_copy_log_btn)
        ai_log_row.add_suffix(ai_log_btns)
        shared_group.add(ai_log_row)

        self._ai_body_box.append(shared_group)

        # ── Inner 50/50 Broom | Custom Prompts Sub-Tabs ──
        inner_tabs = SegmentedTabs(margin_top=4, margin_sides=0)
        inner_tabs.add_tab("broom", "Broom", self._build_broom_profile_box())
        inner_tabs.add_tab("prompts", "Custom Prompts", self._build_custom_prompts_profile_box())
        self._ai_body_box.append(inner_tabs)

        wrapper.append(self._ai_body_box)
        clamp.set_child(wrapper)
        scroll.set_child(clamp)
        return scroll

    def _get_broom_profile(self) -> dict:
        return copy.deepcopy(self._config.get("ai_broom_profile") or {})

    def _update_broom_profile(self, key: str, value) -> None:
        prof = self._get_broom_profile()
        prof[key] = value
        self._config.set("ai_broom_profile", prof)

    def _update_broom_advanced(self, key: str, value) -> None:
        prof = self._get_broom_profile()
        adv = dict(prof.get("advanced") or {})
        adv[key] = value
        prof["advanced"] = adv
        self._config.set("ai_broom_profile", prof)

    def _get_custom_prompts_profile(self) -> dict:
        return copy.deepcopy(self._config.get("ai_custom_prompts_profile") or {})

    def _update_custom_prompts_profile(self, key: str, value) -> None:
        prof = self._get_custom_prompts_profile()
        prof[key] = value
        self._config.set("ai_custom_prompts_profile", prof)

    def _update_custom_prompts_advanced(self, key: str, value) -> None:
        prof = self._get_custom_prompts_profile()
        adv = dict(prof.get("advanced") or {})
        adv[key] = value
        prof["advanced"] = adv
        self._config.set("ai_custom_prompts_profile", prof)

    def _build_broom_profile_box(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        prof = self._get_broom_profile()
        adv = prof.get("advanced") or {}

        # ── Core Broom Controls ──
        core_group = Adw.PreferencesGroup(
            title="Broom Proofreading Settings",
            description="Controls local proofreading in Test Field and optional Inline Mode Auto-Groom.",
        )

        # Auto-Groom
        self._auto_groom_switch = Adw.SwitchRow(
            title="Auto-Groom After Dictation",
            subtitle=(
                "Automatically proofreads finalized speech right after Catchwords in both "
                "Test Field and Inline Mode (falls back safely if rejected)."
            ),
        )
        self._auto_groom_switch.set_active(bool(self._config.get("ai_auto_groom")))
        self._auto_groom_switch.connect("notify::active", self._on_auto_groom_toggled)
        core_group.add(self._auto_groom_switch)

        # Proofreading Scope (Sentence-by-Sentence default | Whole Input)
        cur_scope = prof.get("proofreading_scope") or "sentence"
        self._broom_scope_combo = ReadableComboRow(
            title="Proofreading Scope",
            subtitle=(
                "Sentence-by-Sentence (default) preserves exact newlines, merges short fragments "
                "(&lt;7 words), and steps through changes while keeping the model warm."
            ),
            dropdown_width=235,
        )
        self._broom_scope_combo.set_model(
            Gtk.StringList.new([lbl for _, lbl in _PROOFREADING_SCOPES])
        )
        for i, (key, _) in enumerate(_PROOFREADING_SCOPES):
            if key == cur_scope:
                self._broom_scope_combo.set_selected(i)
                break
        self._broom_scope_combo.connect("notify::selected", self._on_broom_scope_changed)
        core_group.add(self._broom_scope_combo)

        # Sentence Review Mode (Auto default | Granular)
        cur_rev_mode = prof.get("sentence_review_mode") or "auto"
        self._broom_review_mode_combo = ReadableComboRow(
            title="Sentence Review Mode",
            subtitle=(
                "Auto (default) skips sentences needing no edits; "
                "Granular pauses on every sentence."
            ),
            dropdown_width=245,
        )
        self._broom_review_mode_combo.set_model(
            Gtk.StringList.new([lbl for _, lbl in _SENTENCE_REVIEW_MODES])
        )
        for i, (key, _) in enumerate(_SENTENCE_REVIEW_MODES):
            if key == cur_rev_mode:
                self._broom_review_mode_combo.set_selected(i)
                break
        self._broom_review_mode_combo.connect(
            "notify::selected", self._on_broom_review_mode_changed
        )
        self._broom_review_mode_combo.set_visible(cur_scope == "sentence")
        core_group.add(self._broom_review_mode_combo)

        # Temperature (0.0 – 1.0, default 0.2)
        temp_val = float(prof.get("temperature", 0.2))
        temp_row = Adw.ActionRow(
            title="Temperature",
            subtitle="Lower values stay closer to your exact wording (default: 0.20).",
        )
        temp_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        temp_box.set_valign(Gtk.Align.CENTER)
        temp_box.set_size_request(210, -1)
        self._broom_temp_scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, 0.0, 1.0, 0.05
        )
        self._broom_temp_scale.set_hexpand(True)
        self._broom_temp_scale.set_draw_value(False)
        self._broom_temp_scale.set_value(temp_val)
        self._broom_temp_scale.connect("value-changed", self._on_broom_temp_changed)
        self._broom_temp_label = Gtk.Label(label=f"{temp_val:.2f}")
        self._broom_temp_label.set_width_chars(5)
        self._broom_temp_label.add_css_class("dim-label")
        temp_box.append(self._broom_temp_scale)
        temp_box.append(self._broom_temp_label)
        temp_row.add_suffix(temp_box)
        core_group.add(temp_row)

        # Similarity Threshold (0% – 100%, default 70%)
        sim_pct = int(round(float(prof.get("similarity_threshold", 0.70)) * 100))
        sim_row = Adw.ActionRow(
            title="Similarity Threshold",
            subtitle="Rejects hallucinated or conversational replies that drift below this match (default: 70%).",
        )
        sim_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        sim_box.set_valign(Gtk.Align.CENTER)
        sim_box.set_size_request(210, -1)
        self._broom_sim_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 100, 5)
        self._broom_sim_scale.set_hexpand(True)
        self._broom_sim_scale.set_draw_value(False)
        self._broom_sim_scale.set_value(sim_pct)
        self._broom_sim_scale.connect("value-changed", self._on_broom_sim_changed)
        self._broom_sim_label = Gtk.Label(label=f"{sim_pct}%")
        self._broom_sim_label.set_width_chars(5)
        self._broom_sim_label.add_css_class("dim-label")
        sim_box.append(self._broom_sim_scale)
        sim_box.append(self._broom_sim_label)
        sim_row.add_suffix(sim_box)
        core_group.add(sim_row)

        # Thinking Mode (default OFF — auto-bumps Context Window to 3072+ when ON)
        self._broom_thinking_switch = Adw.SwitchRow(
            title="Thinking Mode",
            subtitle="OFF by default. Turning ON allows reasoning tokens and auto-bumps Context Window to 3072+.",
        )
        self._broom_thinking_switch.set_active(bool(prof.get("thinking_mode", False)))
        self._broom_thinking_switch.connect("notify::active", self._on_broom_thinking_toggled)
        core_group.add(self._broom_thinking_switch)

        # Context Window
        self._broom_ctx_combo = ReadableComboRow(
            title="Context Window (Tokens)",
            subtitle="Larger contexts use more RAM; 3072+ recommended when Thinking Mode is ON.",
            dropdown_width=155,
        )
        self._broom_ctx_combo.set_model(
            Gtk.StringList.new([str(c) for c in _CONTEXT_WINDOW_OPTIONS])
        )
        cur_ctx = int(prof.get("context_window", 2048))
        for i, c in enumerate(_CONTEXT_WINDOW_OPTIONS):
            if c == cur_ctx:
                self._broom_ctx_combo.set_selected(i)
                break
        self._broom_ctx_combo.connect("notify::selected", self._on_broom_ctx_changed)
        core_group.add(self._broom_ctx_combo)

        # Generation Timeout (5 – 900s, generation only)
        timeout_val = float(prof.get("timeout_sec", 120))
        self._broom_timeout_spin = Adw.SpinRow.new_with_range(5.0, 900.0, 5.0)
        self._broom_timeout_spin.set_title("Generation Timeout (seconds)")
        self._broom_timeout_spin.set_subtitle(
            "Range 5–900s (up to 15 min). Measures token generation only — model load time is excluded."
        )
        self._broom_timeout_spin.set_value(timeout_val)
        self._broom_timeout_spin.connect("notify::value", self._on_broom_timeout_changed)
        core_group.add(self._broom_timeout_spin)

        box.append(core_group)

        # ── Proofreading System Prompt ──
        prompt_group = Adw.PreferencesGroup(
            title="Proofreading System Prompt",
            description="Instructions sent to the local LLM before the fenced user text.",
        )
        reset_btn = Gtk.Button(label="Reset to Default")
        reset_btn.add_css_class("flat")
        reset_btn.connect("clicked", self._on_reset_broom_prompt)
        prompt_group.set_header_suffix(reset_btn)

        self._broom_prompt_buffer = Gtk.TextBuffer()
        self._broom_prompt_buffer.set_text(
            prof.get("system_prompt") or DEFAULT_BROOM_SYSTEM_PROMPT
        )
        self._broom_prompt_buffer.connect("changed", self._on_broom_prompt_changed)

        prompt_view = Gtk.TextView(buffer=self._broom_prompt_buffer)
        prompt_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        prompt_view.set_top_margin(8)
        prompt_view.set_bottom_margin(8)
        prompt_view.set_left_margin(10)
        prompt_view.set_right_margin(10)

        prompt_scroll = Gtk.ScrolledWindow()
        prompt_scroll.set_child(prompt_view)
        prompt_scroll.set_min_content_height(115)
        prompt_scroll.set_max_content_height(180)
        prompt_scroll.add_css_class("card")
        prompt_group.add(prompt_scroll)
        box.append(prompt_group)

        # ── Collapsible Advanced Settings (unchecked by default) ──
        adv_group = Adw.PreferencesGroup()
        self._broom_adv_expander = Adw.ExpanderRow(
            title="Advanced Sampling &amp; Runtime Settings",
            subtitle="Unchecked by default. Exposes llama.cpp parameters cleanly supported by the binding.",
        )
        self._broom_adv_expander.set_show_enable_switch(True)
        adv_enabled = bool(prof.get("advanced_enabled", False))
        self._broom_adv_expander.set_enable_expansion(adv_enabled)
        self._broom_adv_expander.set_expanded(False)
        self._broom_adv_expander.connect("notify::enable-expansion", self._on_broom_adv_toggled)

        # Top-P
        top_p_spin = Adw.SpinRow.new_with_range(0.10, 1.00, 0.05)
        top_p_spin.set_digits(2)
        top_p_spin.set_title("Top-P")
        top_p_spin.set_value(float(adv.get("top_p", 0.95)))
        top_p_spin.connect(
            "notify::value",
            lambda r, _: self._update_broom_advanced("top_p", round(r.get_value(), 2)),
        )
        self._broom_adv_expander.add_row(top_p_spin)

        # Top-K
        top_k_spin = Adw.SpinRow.new_with_range(1, 200, 1)
        top_k_spin.set_title("Top-K")
        top_k_spin.set_value(float(adv.get("top_k", 40)))
        top_k_spin.connect(
            "notify::value", lambda r, _: self._update_broom_advanced("top_k", int(r.get_value()))
        )
        self._broom_adv_expander.add_row(top_k_spin)

        # Min-P
        min_p_spin = Adw.SpinRow.new_with_range(0.00, 0.50, 0.01)
        min_p_spin.set_digits(2)
        min_p_spin.set_title("Min-P")
        min_p_spin.set_value(float(adv.get("min_p", 0.05)))
        min_p_spin.connect(
            "notify::value",
            lambda r, _: self._update_broom_advanced("min_p", round(r.get_value(), 2)),
        )
        self._broom_adv_expander.add_row(min_p_spin)

        # Repeat Penalty
        rep_spin = Adw.SpinRow.new_with_range(1.00, 1.50, 0.05)
        rep_spin.set_digits(2)
        rep_spin.set_title("Repeat Penalty")
        rep_spin.set_value(float(adv.get("repeat_penalty", 1.10)))
        rep_spin.connect(
            "notify::value",
            lambda r, _: self._update_broom_advanced("repeat_penalty", round(r.get_value(), 2)),
        )
        self._broom_adv_expander.add_row(rep_spin)

        # Max Tokens (0 = Auto)
        max_tok_spin = Adw.SpinRow.new_with_range(0, 4096, 64)
        max_tok_spin.set_title("Max Tokens (0 = Auto)")
        max_tok_spin.set_value(float(adv.get("max_tokens", 0)))
        max_tok_spin.connect(
            "notify::value",
            lambda r, _: self._update_broom_advanced("max_tokens", int(r.get_value())),
        )
        self._broom_adv_expander.add_row(max_tok_spin)

        # CPU Threads (0 = Auto)
        threads_spin = Adw.SpinRow.new_with_range(0, 32, 1)
        threads_spin.set_title("CPU Threads (0 = Auto)")
        threads_spin.set_value(float(adv.get("threads", 0)))
        threads_spin.connect(
            "notify::value",
            lambda r, _: self._update_broom_advanced("threads", int(r.get_value())),
        )
        self._broom_adv_expander.add_row(threads_spin)

        adv_group.add(self._broom_adv_expander)
        box.append(adv_group)
        return box

    def _build_custom_prompts_profile_box(self) -> Gtk.Widget:
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=16)
        prof = self._get_custom_prompts_profile()
        adv = prof.get("advanced") or {}

        core_group = Adw.PreferencesGroup(
            title="Custom Prompts Profile Settings",
            description=(
                "Independent tuning profile used when running Custom Prompts in Test Field "
                "(separate from Broom)."
            ),
        )

        # Strip Commentary (Default: ON)
        self._cp_strip_switch = Adw.SwitchRow(
            title="Strip Commentary",
            subtitle=(
                "ON by default. Appends a recency-effect output-only guardrail at runtime "
                "without modifying your saved prompt text."
            ),
        )
        self._cp_strip_switch.set_active(bool(prof.get("strip_commentary", True)))
        self._cp_strip_switch.connect("notify::active", self._on_cp_strip_toggled)
        core_group.add(self._cp_strip_switch)

        # Temperature (0.0 – 1.0, default 0.6)
        temp_val = float(prof.get("temperature", 0.6))
        temp_row = Adw.ActionRow(
            title="Temperature",
            subtitle="Higher values allow more creative phrasing (default: 0.60).",
        )
        temp_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        temp_box.set_valign(Gtk.Align.CENTER)
        temp_box.set_size_request(210, -1)
        self._cp_temp_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0.0, 1.0, 0.05)
        self._cp_temp_scale.set_hexpand(True)
        self._cp_temp_scale.set_draw_value(False)
        self._cp_temp_scale.set_value(temp_val)
        self._cp_temp_scale.connect("value-changed", self._on_cp_temp_changed)
        self._cp_temp_label = Gtk.Label(label=f"{temp_val:.2f}")
        self._cp_temp_label.set_width_chars(5)
        self._cp_temp_label.add_css_class("dim-label")
        temp_box.append(self._cp_temp_scale)
        temp_box.append(self._cp_temp_label)
        temp_row.add_suffix(temp_box)
        core_group.add(temp_row)

        # Similarity Threshold (0% – 100%, default 0%)
        sim_pct = int(round(float(prof.get("similarity_threshold", 0.0)) * 100))
        sim_row = Adw.ActionRow(
            title="Similarity Threshold",
            subtitle="Default 0% allows creative rewrites, summaries, and expansions.",
        )
        sim_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        sim_box.set_valign(Gtk.Align.CENTER)
        sim_box.set_size_request(210, -1)
        self._cp_sim_scale = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 0, 100, 5)
        self._cp_sim_scale.set_hexpand(True)
        self._cp_sim_scale.set_draw_value(False)
        self._cp_sim_scale.set_value(sim_pct)
        self._cp_sim_scale.connect("value-changed", self._on_cp_sim_changed)
        self._cp_sim_label = Gtk.Label(label=f"{sim_pct}%")
        self._cp_sim_label.set_width_chars(5)
        self._cp_sim_label.add_css_class("dim-label")
        sim_box.append(self._cp_sim_scale)
        sim_box.append(self._cp_sim_label)
        sim_row.add_suffix(sim_box)
        core_group.add(sim_row)

        # Thinking Mode (independent from Broom)
        self._cp_thinking_switch = Adw.SwitchRow(
            title="Thinking Mode",
            subtitle="OFF by default. Turning ON auto-bumps Context Window to 3072+.",
        )
        self._cp_thinking_switch.set_active(bool(prof.get("thinking_mode", False)))
        self._cp_thinking_switch.connect("notify::active", self._on_cp_thinking_toggled)
        core_group.add(self._cp_thinking_switch)

        # Context Window (independent)
        self._cp_ctx_combo = ReadableComboRow(
            title="Context Window (Tokens)",
            subtitle="Independent context window for Custom Prompts.",
            dropdown_width=155,
        )
        self._cp_ctx_combo.set_model(Gtk.StringList.new([str(c) for c in _CONTEXT_WINDOW_OPTIONS]))
        cur_ctx = int(prof.get("context_window", 2048))
        for i, c in enumerate(_CONTEXT_WINDOW_OPTIONS):
            if c == cur_ctx:
                self._cp_ctx_combo.set_selected(i)
                break
        self._cp_ctx_combo.connect("notify::selected", self._on_cp_ctx_changed)
        core_group.add(self._cp_ctx_combo)

        # Generation Timeout (5 – 900s)
        timeout_val = float(prof.get("timeout_sec", 120))
        self._cp_timeout_spin = Adw.SpinRow.new_with_range(5.0, 900.0, 5.0)
        self._cp_timeout_spin.set_title("Generation Timeout (seconds)")
        self._cp_timeout_spin.set_subtitle(
            "Range 5–900s (generation only; model load time is excluded)."
        )
        self._cp_timeout_spin.set_value(timeout_val)
        self._cp_timeout_spin.connect("notify::value", self._on_cp_timeout_changed)
        core_group.add(self._cp_timeout_spin)

        box.append(core_group)

        # Custom Prompts System Prompt (editable Strip Commentary guardrail + Reset to Default)
        self._cp_prompt_group = Adw.PreferencesGroup(
            title="Custom Prompts System Prompt",
            description=(
                "Appended after your selected Custom Prompt when Strip Commentary is ON. "
                "Tweak freely or reset to the default guardrail anytime."
            ),
        )
        cp_reset_btn = Gtk.Button(label="Reset to Default")
        cp_reset_btn.add_css_class("flat")
        cp_reset_btn.connect("clicked", self._on_reset_cp_prompt)
        self._cp_prompt_group.set_header_suffix(cp_reset_btn)

        self._cp_prompt_buffer = Gtk.TextBuffer()
        cur_cp_suffix = prof.get("system_prompt_suffix")
        self._cp_prompt_buffer.set_text(
            DEFAULT_CUSTOM_SYSTEM_PROMPT if cur_cp_suffix is None else str(cur_cp_suffix)
        )
        self._cp_prompt_buffer.connect("changed", self._on_cp_prompt_changed)

        cp_prompt_view = Gtk.TextView(buffer=self._cp_prompt_buffer)
        cp_prompt_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        cp_prompt_view.set_top_margin(8)
        cp_prompt_view.set_bottom_margin(8)
        cp_prompt_view.set_left_margin(10)
        cp_prompt_view.set_right_margin(10)

        cp_prompt_scroll = Gtk.ScrolledWindow()
        cp_prompt_scroll.set_child(cp_prompt_view)
        cp_prompt_scroll.set_min_content_height(115)
        cp_prompt_scroll.set_max_content_height(180)
        cp_prompt_scroll.add_css_class("card")
        self._cp_prompt_group.add(cp_prompt_scroll)
        self._cp_prompt_group.set_visible(bool(prof.get("strip_commentary", True)))
        box.append(self._cp_prompt_group)

        # Collapsible Advanced Settings (independent, unchecked by default)
        adv_group = Adw.PreferencesGroup()
        self._cp_adv_expander = Adw.ExpanderRow(
            title="Advanced Sampling &amp; Runtime Settings",
            subtitle="Unchecked by default. Independent llama.cpp parameters for Custom Prompts.",
        )
        self._cp_adv_expander.set_show_enable_switch(True)
        self._cp_adv_expander.set_enable_expansion(bool(prof.get("advanced_enabled", False)))
        self._cp_adv_expander.set_expanded(False)
        self._cp_adv_expander.connect("notify::enable-expansion", self._on_cp_adv_toggled)

        top_p_spin = Adw.SpinRow.new_with_range(0.10, 1.00, 0.05)
        top_p_spin.set_digits(2)
        top_p_spin.set_title("Top-P")
        top_p_spin.set_value(float(adv.get("top_p", 0.95)))
        top_p_spin.connect(
            "notify::value",
            lambda r, _: self._update_custom_prompts_advanced("top_p", round(r.get_value(), 2)),
        )
        self._cp_adv_expander.add_row(top_p_spin)

        top_k_spin = Adw.SpinRow.new_with_range(1, 200, 1)
        top_k_spin.set_title("Top-K")
        top_k_spin.set_value(float(adv.get("top_k", 40)))
        top_k_spin.connect(
            "notify::value",
            lambda r, _: self._update_custom_prompts_advanced("top_k", int(r.get_value())),
        )
        self._cp_adv_expander.add_row(top_k_spin)

        min_p_spin = Adw.SpinRow.new_with_range(0.00, 0.50, 0.01)
        min_p_spin.set_digits(2)
        min_p_spin.set_title("Min-P")
        min_p_spin.set_value(float(adv.get("min_p", 0.05)))
        min_p_spin.connect(
            "notify::value",
            lambda r, _: self._update_custom_prompts_advanced("min_p", round(r.get_value(), 2)),
        )
        self._cp_adv_expander.add_row(min_p_spin)

        rep_spin = Adw.SpinRow.new_with_range(1.00, 1.50, 0.05)
        rep_spin.set_digits(2)
        rep_spin.set_title("Repeat Penalty")
        rep_spin.set_value(float(adv.get("repeat_penalty", 1.10)))
        rep_spin.connect(
            "notify::value",
            lambda r, _: self._update_custom_prompts_advanced(
                "repeat_penalty", round(r.get_value(), 2)
            ),
        )
        self._cp_adv_expander.add_row(rep_spin)

        max_tok_spin = Adw.SpinRow.new_with_range(0, 4096, 64)
        max_tok_spin.set_title("Max Tokens (0 = Auto)")
        max_tok_spin.set_value(float(adv.get("max_tokens", 0)))
        max_tok_spin.connect(
            "notify::value",
            lambda r, _: self._update_custom_prompts_advanced("max_tokens", int(r.get_value())),
        )
        self._cp_adv_expander.add_row(max_tok_spin)

        threads_spin = Adw.SpinRow.new_with_range(0, 32, 1)
        threads_spin.set_title("CPU Threads (0 = Auto)")
        threads_spin.set_value(float(adv.get("threads", 0)))
        threads_spin.connect(
            "notify::value",
            lambda r, _: self._update_custom_prompts_advanced("threads", int(r.get_value())),
        )
        self._cp_adv_expander.add_row(threads_spin)

        adv_group.add(self._cp_adv_expander)
        box.append(adv_group)
        return box

    # ── Capability Gating & Status Sync ──────────────────────────────

    def refresh_ui_state(self) -> None:
        """Update model capability gating, memory status, and AI controls."""
        model_id = resolve_speech_model_id(self._config.get("model"))
        spec = get_speech_model_spec(model_id)

        # Language capability gating
        if spec.language_mode == "multilingual_selectable":
            self._lang_combo.set_sensitive(True)
            self._lang_combo.set_subtitle(
                "Select your spoken language or use Auto-Detect (Whisper multilingual)."
            )
        elif spec.language_mode == "english_only":
            self._lang_combo.set_sensitive(False)
            self._lang_combo.set_subtitle(
                f"Locked to English — {spec.name} is an English-only model."
            )
        else:
            self._lang_combo.set_sensitive(False)
            self._lang_combo.set_subtitle(
                f"Automatic language detection (~25 European languages) handled natively by {spec.name}."
            )

        # AI section visibility & Active AI Model combo sync
        ai_on = bool(self._config.get("ai_cleaning_enabled"))
        self._ai_body_box.set_visible(ai_on)
        self._refresh_ai_model_combo()

        self.refresh_memory_status()
        self.refresh_ai_memory_status()

    def _refresh_ai_model_combo(self) -> None:
        installed = self._win._transcriber.model_manager.list_installed_ai_models()
        ids = [""] + [m["id"] for m in installed]
        labels = ["None (Pure-STT fallback)"] + [
            f"{m['name']} ({m['size_mb']:.0f} MB)" for m in installed
        ]

        cur_ai = self._config.get("ai_model") or ""
        if cur_ai and cur_ai not in ids:
            cur_ai = ""
            self._config.set("ai_model", "")

        self._syncing_ai_ui = True
        try:
            self._ai_model_ids = ids
            self._ai_model_combo.set_model(Gtk.StringList.new(labels))
            idx = ids.index(cur_ai) if cur_ai in ids else 0
            self._ai_model_combo.set_selected(idx)
        finally:
            self._syncing_ai_ui = False

    def refresh_memory_status(self) -> None:
        """Update the resident speech model memory row."""
        loaded_id = self._win._transcriber.loaded_model_id
        if loaded_id:
            spec = get_speech_model_spec(loaded_id)
            self._mem_status_row.set_subtitle(f"Loaded in RAM: {spec.name} (~{spec.ram_mb} MB)")
            self._unload_btn.set_sensitive(True)
        else:
            self._mem_status_row.set_subtitle("Unloaded (0 MB speech model RAM)")
            self._unload_btn.set_sensitive(False)

    def refresh_ai_memory_status(self) -> None:
        """Update the resident AI model memory row."""
        ai_engine = getattr(self._win, "_ai_engine", None)
        loaded_id = ai_engine.loaded_model_id if ai_engine else None
        if loaded_id:
            name = GLib.markup_escape_text(get_ai_model_display_name(loaded_id))
            self._ai_mem_status_row.set_subtitle(f"Loaded in RAM: {name}")
            self._ai_eject_btn.set_sensitive(True)
        else:
            self._ai_mem_status_row.set_subtitle("Unloaded (0 MB AI model RAM)")
            self._ai_eject_btn.set_sensitive(False)

    # ── Handlers: Speech Settings ────────────────────────────────────

    def _on_dictation_mode_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_DICTATION_MODES):
            key, _ = _DICTATION_MODES[idx]
            self._config.set("dictation_mode", key)
            logger.info("Dictation mode changed to: %s", key)
            self._win.refresh_all_views()

    def _on_silence_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._config.set("auto_stop_silence", active)
        self._silence_dur_row.set_visible(active)
        logger.info("Auto-Stop on Silence: %s", active)

    def _on_silence_dur_changed(self, scale: Gtk.Scale) -> None:
        val = round(scale.get_value() * 2.0) / 2.0
        self._silence_dur_label.set_text(f"{val:.1f} s")
        self._config.set("silence_duration_sec", val)

    def _on_lifecycle_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_LIFECYCLE_MODES):
            mode, _ = _LIFECYCLE_MODES[idx]
            self._config.set("speech_memory_lifecycle", mode)
            self._idle_timeout_combo.set_visible(mode == "keep_warm")
            self._win._transcriber.configure_lifecycle(
                mode=mode,
                idle_timeout_sec=int(self._config.get("speech_idle_timeout_sec") or 300),
            )
            self.refresh_memory_status()
            logger.info("Speech memory lifecycle set to: %s", mode)

    def _on_idle_timeout_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_IDLE_TIMEOUT_OPTIONS):
            sec, _ = _IDLE_TIMEOUT_OPTIONS[idx]
            self._config.set("speech_idle_timeout_sec", sec)
            self._win._transcriber.configure_lifecycle(
                mode=self._config.get("speech_memory_lifecycle") or "cold_start",
                idle_timeout_sec=sec,
            )

    def _on_unload_now_clicked(self, _btn: Gtk.Button) -> None:
        self._win._transcriber.unload()
        self.refresh_memory_status()
        self._win.show_toast("Speech model unloaded from RAM")

    def _on_mic_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if idx == 0:
            self._config.set("microphone", "default")
        elif 0 < idx <= len(self._devices):
            self._config.set("microphone", self._devices[idx - 1]["name"])
        if self._is_visible_on_screen and not self._win._is_recording:
            self.start_mic_test()
        self._win.refresh_all_views()

    def _on_language_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(LANGUAGES):
            code, _ = LANGUAGES[idx]
            self._config.set("language", code)
            logger.info("Language changed to: %s", code)

    def _on_punctuation_changed(self, switch: Adw.SwitchRow, _pspec) -> None:
        self._config.set("punctuation", switch.get_active())

    def _on_paragraph_changed(self, switch: Adw.SwitchRow, _pspec) -> None:
        self._config.set("paragraph_mode", switch.get_active())

    def _on_history_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._config.set("save_history", active)
        self._history_path_row.set_visible(active)

    def _on_browse_history_path(self, _btn: Gtk.Button) -> None:
        dialog = Gtk.FileDialog()
        dialog.set_title("Choose Save Location")
        dialog.select_folder(self._win, None, self._on_folder_selected)

    def _on_folder_selected(self, dialog: Gtk.FileDialog, result) -> None:
        try:
            folder = dialog.select_folder_finish(result)
            if folder:
                path = folder.get_path()
                self._config.set("history_path", path)
                self._history_path_row.set_subtitle(path)
                logger.info("History path set to: %s", path)
        except GLib.Error:
            pass

    # ── Handlers: AI Settings & Broom Profile ────────────────────────

    def _on_ai_master_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._config.set("ai_cleaning_enabled", active)
        self._ai_body_box.set_visible(active)
        logger.info("Experimental Local AI Cleaning: %s", "enabled" if active else "disabled")
        self._win.notify_ai_toggle_changed()

    def _on_ai_model_combo_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        if self._syncing_ai_ui:
            return
        idx = combo.get_selected()
        if 0 <= idx < len(self._ai_model_ids):
            model_id = self._ai_model_ids[idx]
            if model_id != (self._config.get("ai_model") or ""):
                self._config.set("ai_model", model_id)
                logger.info("Active AI model set to: %s", model_id or "(none)")
                self._win.notify_ai_model_changed()

    def _on_ai_lifecycle_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_LIFECYCLE_MODES):
            mode, _ = _LIFECYCLE_MODES[idx]
            self._config.set("ai_memory_lifecycle", mode)
            self._ai_idle_timeout_combo.set_visible(mode == "keep_warm")
            self._win._ai_engine.configure_lifecycle(
                mode=mode,
                idle_timeout_sec=int(self._config.get("ai_idle_timeout_sec") or 300),
            )
            self.refresh_ai_memory_status()

    def _on_ai_idle_timeout_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_IDLE_TIMEOUT_OPTIONS):
            sec, _ = _IDLE_TIMEOUT_OPTIONS[idx]
            self._config.set("ai_idle_timeout_sec", sec)
            self._win._ai_engine.configure_lifecycle(
                mode=self._config.get("ai_memory_lifecycle") or "cold_start",
                idle_timeout_sec=sec,
            )

    def _on_ai_guardrail_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_RESOURCE_GUARDRAIL_MODES):
            key, _ = _RESOURCE_GUARDRAIL_MODES[idx]
            self._config.set("ai_resource_guardrail", key)
            self._win._ai_engine.configure_guardrail(key)
            logger.info("AI resource guardrail mode set to: %s", key)

    def _on_ai_eject_clicked(self, _btn: Gtk.Button) -> None:
        self._ai_eject_btn.set_sensitive(False)

        def _worker():
            self._win._ai_engine.eject()
            GLib.idle_add(self._on_ai_eject_done)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_ai_eject_done(self) -> bool:
        self.refresh_ai_memory_status()
        self._win.show_toast("AI model safely ejected from RAM")
        return False

    def _on_view_ai_log_clicked(self, _btn: Gtk.Button) -> None:
        if self._ai_log_viewer is not None:
            self._ai_log_viewer.refresh()
            self._ai_log_viewer.present()
            return
        self._ai_log_viewer = AILogViewerWindow(
            parent=self._win,
            get_log_fn=self._win._ai_engine.get_ai_diagnostic_log,
        )
        self._ai_log_viewer.connect("close-request", self._on_ai_log_viewer_closed)
        self._ai_log_viewer.present()

    def _on_ai_log_viewer_closed(self, *_args) -> bool:
        self._ai_log_viewer = None
        return False

    def _on_copy_ai_log_clicked(self, _btn: Gtk.Button) -> None:
        text = self._win._ai_engine.get_ai_diagnostic_log()
        Gdk.Display.get_default().get_clipboard().set(text)
        self._ai_copy_log_btn.set_label("Copied!")
        GLib.timeout_add(1500, lambda: self._ai_copy_log_btn.set_label("Copy Log") or False)
        logger.info("AI diagnostic log copied to clipboard.")

    def _on_auto_groom_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._config.set("ai_auto_groom", active)
        logger.info("Auto-Groom toggled: %s", active)

    def _on_broom_temp_changed(self, scale: Gtk.Scale) -> None:
        val = round(scale.get_value() * 20.0) / 20.0
        self._broom_temp_label.set_text(f"{val:.2f}")
        self._update_broom_profile("temperature", val)

    def _on_broom_sim_changed(self, scale: Gtk.Scale) -> None:
        pct = int(round(scale.get_value() / 5.0) * 5)
        self._broom_sim_label.set_text(f"{pct}%")
        self._update_broom_profile("similarity_threshold", round(pct / 100.0, 2))

    def _on_broom_thinking_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._update_broom_profile("thinking_mode", active)
        if active:
            cur_ctx = int(self._get_broom_profile().get("context_window", 2048))
            if cur_ctx < 3072:
                self._update_broom_profile("context_window", 3072)
                idx = _CONTEXT_WINDOW_OPTIONS.index(3072)
                self._broom_ctx_combo.set_selected(idx)
                self._win.show_toast("Context Window bumped to 3072 for Thinking Mode")

    def _on_broom_ctx_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_CONTEXT_WINDOW_OPTIONS):
            self._update_broom_profile("context_window", _CONTEXT_WINDOW_OPTIONS[idx])

    def _on_broom_timeout_changed(self, spin: Adw.SpinRow, _pspec) -> None:
        val = max(5, min(900, int(round(spin.get_value()))))
        self._update_broom_profile("timeout_sec", val)

    def _on_broom_prompt_changed(self, buf: Gtk.TextBuffer) -> None:
        start = buf.get_start_iter()
        end = buf.get_end_iter()
        self._update_broom_profile("system_prompt", buf.get_text(start, end, True))

    def _on_reset_broom_prompt(self, _btn: Gtk.Button) -> None:
        self._broom_prompt_buffer.set_text(DEFAULT_BROOM_SYSTEM_PROMPT)
        self._update_broom_profile("system_prompt", DEFAULT_BROOM_SYSTEM_PROMPT)
        self._win.show_toast("Proofreading prompt reset to default")

    def _on_broom_adv_toggled(self, expander: Adw.ExpanderRow, _pspec) -> None:
        self._update_broom_profile("advanced_enabled", expander.get_enable_expansion())

    def _on_broom_scope_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_PROOFREADING_SCOPES):
            key, _ = _PROOFREADING_SCOPES[idx]
            self._update_broom_profile("proofreading_scope", key)
            self._broom_review_mode_combo.set_visible(key == "sentence")
            logger.info("Broom proofreading scope set to: %s", key)

    def _on_broom_review_mode_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_SENTENCE_REVIEW_MODES):
            key, _ = _SENTENCE_REVIEW_MODES[idx]
            self._update_broom_profile("sentence_review_mode", key)
            logger.info("Broom sentence review mode set to: %s", key)

    def _on_cp_strip_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._update_custom_prompts_profile("strip_commentary", active)
        if hasattr(self, "_cp_prompt_group"):
            self._cp_prompt_group.set_visible(active)
        self._win.refresh_all_views()

    def _on_cp_prompt_changed(self, buf: Gtk.TextBuffer) -> None:
        start = buf.get_start_iter()
        end = buf.get_end_iter()
        self._update_custom_prompts_profile("system_prompt_suffix", buf.get_text(start, end, True))

    def _on_reset_cp_prompt(self, _btn: Gtk.Button) -> None:
        self._cp_prompt_buffer.set_text(DEFAULT_CUSTOM_SYSTEM_PROMPT)
        self._update_custom_prompts_profile("system_prompt_suffix", DEFAULT_CUSTOM_SYSTEM_PROMPT)
        self._win.show_toast("Custom Prompts system prompt reset to default")

    def _on_cp_temp_changed(self, scale: Gtk.Scale) -> None:
        val = round(scale.get_value() * 20.0) / 20.0
        self._cp_temp_label.set_text(f"{val:.2f}")
        self._update_custom_prompts_profile("temperature", val)

    def _on_cp_sim_changed(self, scale: Gtk.Scale) -> None:
        pct = int(round(scale.get_value() / 5.0) * 5)
        self._cp_sim_label.set_text(f"{pct}%")
        self._update_custom_prompts_profile("similarity_threshold", round(pct / 100.0, 2))

    def _on_cp_thinking_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._update_custom_prompts_profile("thinking_mode", active)
        if active:
            cur_ctx = int(self._get_custom_prompts_profile().get("context_window", 2048))
            if cur_ctx < 3072:
                self._update_custom_prompts_profile("context_window", 3072)
                idx = _CONTEXT_WINDOW_OPTIONS.index(3072)
                self._cp_ctx_combo.set_selected(idx)
                self._win.show_toast("Custom Prompts Context Window bumped to 3072 for Thinking")

    def _on_cp_ctx_changed(self, combo: Adw.ComboRow, _pspec) -> None:
        idx = combo.get_selected()
        if 0 <= idx < len(_CONTEXT_WINDOW_OPTIONS):
            self._update_custom_prompts_profile("context_window", _CONTEXT_WINDOW_OPTIONS[idx])

    def _on_cp_timeout_changed(self, spin: Adw.SpinRow, _pspec) -> None:
        val = max(5, min(900, int(round(spin.get_value()))))
        self._update_custom_prompts_profile("timeout_sec", val)

    def _on_cp_adv_toggled(self, expander: Adw.ExpanderRow, _pspec) -> None:
        self._update_custom_prompts_profile("advanced_enabled", expander.get_enable_expansion())

    # ── Handlers: Inline Mode & Hotkey Capture ───────────────────────

    def _on_inline_mode_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._config.set("inline_mode", active)
        self._hotkey_row.set_visible(active)
        self._uinput_row.set_visible(active)

        if active and not os.access("/dev/uinput", os.W_OK):
            self.show_uinput_setup_dialog(required=True)
        elif not active:
            self._win.show_toast("Inline Mode disabled.")

        logger.info("Inline mode %s.", "enabled" if active else "disabled")
        self._win.toggle_inline_mode(active)
        self._win.refresh_all_views()

    def show_uinput_setup_dialog(self, required: bool = False) -> None:
        """Show the dialog with the command to configure /dev/uinput permissions."""
        is_writable = os.access("/dev/uinput", os.W_OK)
        script_path = os.path.join(get_repo_root(), "scripts", "setup-uinput.sh")
        cmd = f"sudo bash {script_path}"

        if required or not is_writable:
            title = "Setup Required for Inline Mode"
            body = (
                "Inline mode requires write access to /dev/uinput. "
                "Run this one-time setup script in your terminal, then reboot:"
            )
        else:
            title = "Inline Typing Setup Command"
            body = (
                "/dev/uinput is currently writable. If permissions reset after a "
                "system update, re-run this command and reboot:"
            )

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
        dialog.connect("response", self._on_uinput_dialog_response, cmd)
        dialog.present(self._win)

    def _on_uinput_dialog_response(
        self, _dialog: Adw.AlertDialog, response: str, cmd: str
    ) -> None:
        if response == "copy":
            Gdk.Display.get_default().get_clipboard().set(cmd)
            self._win.show_toast("Copied uinput setup command to clipboard.")

    def _on_change_hotkey_clicked(self, _btn: Gtk.Button) -> None:
        dialog = Gtk.Window(
            title="Set Recording Shortcut",
            modal=True,
            transient_for=self._win,
        )
        dialog.set_default_size(450, 210)
        dialog.set_resizable(False)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        box.set_margin_top(22)
        box.set_margin_bottom(22)
        box.set_margin_start(24)
        box.set_margin_end(24)

        label = Gtk.Label(
            label=(
                "Press a key combination (e.g. Ctrl + Shift + L),\n"
                "or double-tap / triple-tap any single key (e.g. Right Ctrl ×2 or ×3)."
            ),
            wrap=True,
        )
        label.set_justify(Gtk.Justification.CENTER)

        hint_label = Gtk.Label(
            label=(
                "Tip: On some laptops, keyboard firmware intercepts Fn before Linux sees it. "
                "If Fn does not register, try Right Ctrl, Right Alt, or Right Shift ×2."
            ),
            wrap=True,
        )
        hint_label.set_justify(Gtk.Justification.CENTER)
        hint_label.add_css_class("dim-label")
        hint_label.add_css_class("caption")

        status_label = Gtk.Label(label="Listening for input…", wrap=True)
        status_label.set_justify(Gtk.Justification.CENTER)
        status_label.add_css_class("heading")

        warning_label = Gtk.Label(label="", wrap=True)
        warning_label.set_justify(Gtk.Justification.CENTER)
        warning_label.add_css_class("error")

        cancel_btn = Gtk.Button(label="Cancel")
        cancel_btn.set_halign(Gtk.Align.CENTER)
        cancel_btn.connect("clicked", lambda *_: dialog.close())

        box.append(label)
        box.append(hint_label)
        box.append(status_label)
        box.append(warning_label)
        box.append(cancel_btn)
        dialog.set_child(box)

        self._capture_dialog = dialog
        self._capture_status_label = status_label
        self._warning_label = warning_label
        self._capture_tap_key: str = ""
        self._capture_tap_count: int = 0
        self._capture_last_tap_ts: float = 0.0
        self._capture_pressed_key: str = ""
        self._capture_pressed_ts: float = 0.0
        self._capture_tap_interrupted: bool = False
        self._capture_commit_timer: int | None = None

        key_ctrl = Gtk.EventControllerKey()
        key_ctrl.connect("key-pressed", self._on_hotkey_capture_press)
        key_ctrl.connect("key-released", self._on_hotkey_capture_release)
        dialog.add_controller(key_ctrl)

        def on_close(*_args):
            self._cancel_hotkey_commit_timer()
            self._capture_dialog = None
            self._capture_status_label = None
            self._warning_label = None

        dialog.connect("close-request", on_close)
        dialog.present()

    def _cancel_hotkey_commit_timer(self) -> None:
        timer_id = getattr(self, "_capture_commit_timer", None)
        if timer_id is not None:
            GLib.source_remove(timer_id)
            self._capture_commit_timer = None

    @staticmethod
    def _gdk_key_to_canonical(keyval: int, keycode: int) -> str | None:
        """Map a GDK keyval/hardware keycode to a TuxVox canonical hotkey token."""
        # Linux evdev KEY_FN (464) maps to XKB/Wayland hardware keycode 472 (464 + 8)
        if keycode == 472:
            return "fn"
        raw = Gdk.keyval_name(keyval)
        if not raw:
            return None
        low = raw.lower()
        side_map = {
            "control_l": "ctrl_l",
            "control_r": "ctrl_r",
            "alt_l": "alt_l",
            "alt_r": "alt_r",
            "iso_level3_shift": "alt_r",
            "shift_l": "shift_l",
            "shift_r": "shift_r",
            "super_l": "super_l",
            "super_r": "super_r",
            "meta_l": "super_l",
            "meta_r": "super_r",
            "caps_lock": "caps_lock",
            "scroll_lock": "scroll_lock",
            "return": "enter",
            "kp_enter": "enter",
            "escape": "escape",
            "backspace": "backspace",
            "delete": "delete",
            "insert": "insert",
            "pause": "pause",
            "menu": "menu",
            "space": "space",
            "tab": "tab",
            "iso_left_tab": "tab",
            "fn": "fn",
            "xf86fn": "fn",
            "xf86wakeup": "fn",
        }
        if low in side_map:
            return side_map[low]
        if low.startswith("f") and low[1:].isdigit() and 1 <= int(low[1:]) <= 12:
            return low
        if len(low) == 1 and low.isalnum():
            return low
        return None

    def _commit_captured_hotkey(self, hotkey_str: str) -> None:
        self._cancel_hotkey_commit_timer()
        self._config.set("global_hotkey", hotkey_str)
        self._hotkey_row.set_subtitle(format_hotkey_display(hotkey_str))
        logger.info("Global hotkey changed to: %s", hotkey_str)

        if self._win._inline_manager:
            self._win._inline_manager.hotkey_mgr.change_hotkey(hotkey_str)

        if self._capture_dialog:
            self._capture_dialog.close()
            self._capture_dialog = None

    def _on_hotkey_capture_press(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        keycode: int,
        state: Gdk.ModifierType,
    ) -> bool:
        canon = self._gdk_key_to_canonical(keyval, keycode)
        if canon is None:
            return False

        modifier_keys = {
            "ctrl_l",
            "ctrl_r",
            "alt_l",
            "alt_r",
            "shift_l",
            "shift_r",
            "super_l",
            "super_r",
        }

        # Check active modifier mask for standard simultaneous combinations
        parts: list[str] = []
        if state & Gdk.ModifierType.SUPER_MASK:
            parts.append("super")
        if state & Gdk.ModifierType.CONTROL_MASK:
            parts.append("ctrl")
        if state & Gdk.ModifierType.ALT_MASK:
            parts.append("alt")
        if state & Gdk.ModifierType.SHIFT_MASK:
            parts.append("shift")

        # Simultaneous modifier + non-modifier combo (e.g. Ctrl+Shift+L)
        if canon not in modifier_keys and parts:
            self._cancel_hotkey_commit_timer()
            self._capture_tap_interrupted = True
            self._capture_tap_count = 0
            parts.append(canon)
            hotkey_str = "+".join(parts)

            known_conflicts = {
                "super+l",
                "ctrl+c",
                "ctrl+v",
                "ctrl+x",
                "ctrl+z",
                "alt+f4",
                "super+tab",
                "ctrl+alt+delete",
            }
            if hotkey_str in known_conflicts:
                if self._warning_label:
                    self._warning_label.set_label(
                        f"⚠️ '{format_hotkey_display(hotkey_str)}' is commonly used by the system. Choose another."
                    )
                return True

            self._commit_captured_hotkey(hotkey_str)
            return True

        # Single key pressed — track for clean double-tap / triple-tap
        if canon == "escape" and self._capture_tap_count == 0:
            if self._capture_dialog:
                self._capture_dialog.close()
            return True

        # Ignore auto-repeat while the same key is still held down
        if self._capture_pressed_key == canon:
            return True

        # If a different key is pressed while another is already held, mark interrupted
        if self._capture_pressed_key and self._capture_pressed_key != canon:
            self._capture_tap_interrupted = True
            self._capture_tap_count = 0
            self._cancel_hotkey_commit_timer()

        self._capture_pressed_key = canon
        self._capture_pressed_ts = time.monotonic()
        self._capture_tap_interrupted = False
        return True

    def _on_hotkey_capture_release(
        self,
        _controller: Gtk.EventControllerKey,
        keyval: int,
        keycode: int,
        _state: Gdk.ModifierType,
    ) -> None:
        canon = self._gdk_key_to_canonical(keyval, keycode)
        if canon is None or canon != self._capture_pressed_key:
            return

        now = time.monotonic()
        hold_sec = now - self._capture_pressed_ts
        self._capture_pressed_key = ""

        if self._capture_tap_interrupted or hold_sec > 0.45:
            self._capture_tap_interrupted = False
            self._capture_tap_count = 0
            self._capture_tap_key = ""
            return

        # Continue tap streak if same key tapped within 0.55s
        if self._capture_tap_key == canon and (now - self._capture_last_tap_ts) <= 0.55:
            self._capture_tap_count += 1
        else:
            self._capture_tap_key = canon
            self._capture_tap_count = 1
        self._capture_last_tap_ts = now

        if self._warning_label:
            self._warning_label.set_label("")

        disp = canonical_key_display(canon)
        if self._capture_tap_count == 1:
            self._cancel_hotkey_commit_timer()
            if self._capture_status_label:
                self._capture_status_label.set_label(f"{disp} (×1) — tap again for ×2 or ×3…")
        elif self._capture_tap_count == 2:
            self._cancel_hotkey_commit_timer()
            if self._capture_status_label:
                self._capture_status_label.set_label(
                    f"{disp} (×2) — tap once more for ×3, or wait to save…"
                )
            target_str = f"{canon}*2"

            def _commit_double() -> bool:
                self._capture_commit_timer = None
                if self._capture_dialog is not None:
                    self._commit_captured_hotkey(target_str)
                return False

            self._capture_commit_timer = GLib.timeout_add(550, _commit_double)
        elif self._capture_tap_count >= 3:
            self._commit_captured_hotkey(f"{canon}*3")

    # ── Microphone Testing & Auto-Configure ──────────────────────────

    def open_autoconfig_mic_dialog(self) -> None:
        """Open the interactive microphone auto-configuration wizard."""
        dialog = Gtk.Window(
            title="Auto-Configure Microphone",
            modal=True,
            transient_for=self._win,
        )
        dialog.set_default_size(400, 200)
        dialog.set_resizable(False)

        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        box.set_margin_top(24)
        box.set_margin_bottom(24)
        box.set_margin_start(24)
        box.set_margin_end(24)

        label = Gtk.Label(
            label=(
                "Speak normally into your microphone and repeat "
                "“Testing, Testing, Testing” until the scan completes."
            ),
            wrap=True,
        )
        label.set_justify(Gtk.Justification.CENTER)

        progress = Gtk.ProgressBar()
        progress.set_fraction(0.0)

        btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=12)
        btn_box.set_halign(Gtk.Align.CENTER)
        cancel_btn = Gtk.Button(label="Cancel")
        begin_btn = Gtk.Button(label="Begin Test")
        begin_btn.add_css_class("suggested-action")
        btn_box.append(cancel_btn)
        btn_box.append(begin_btn)

        box.append(label)
        box.append(progress)
        box.append(btn_box)
        dialog.set_child(box)

        self._autoconfig_dialog = dialog
        self._autoconfig_progress = progress
        self._autoconfig_cancelled = False
        self._autoconfig_best_mic: int | None = None
        self._autoconfig_best_level = 0.0
        self._autoconfig_current_idx = 0
        self._autoconfig_stream: sd.InputStream | None = None
        self._autoconfig_device_list = [
            {"name": "Default System Microphone", "index": None}
        ] + self._devices

        self.stop_mic_test()
        cancel_btn.connect("clicked", self._on_autoconfig_cancel)

        def _on_begin(_btn):
            begin_btn.set_sensitive(False)
            begin_btn.set_label("Testing…")
            GLib.timeout_add(100, self._autoconfig_step)

        begin_btn.connect("clicked", _on_begin)
        dialog.connect("close-request", self._on_autoconfig_cancel)
        dialog.present()

    def _on_autoconfig_cancel(self, *_args) -> bool:
        self._autoconfig_cancelled = True
        if self._autoconfig_stream:
            try:
                self._autoconfig_stream.stop()
                self._autoconfig_stream.close()
            except Exception:
                pass
            self._autoconfig_stream = None
        if self._autoconfig_dialog:
            self._autoconfig_dialog.close()
            self._autoconfig_dialog = None
        if self._is_visible_on_screen and self._tabs.get_active_tab() == "speech":
            self.start_mic_test()
        return False

    def _autoconfig_step(self) -> bool:
        if self._autoconfig_cancelled:
            return False

        if self._autoconfig_stream:
            try:
                self._autoconfig_stream.stop()
                self._autoconfig_stream.close()
            except Exception:
                pass
            self._autoconfig_stream = None
            if self._autoconfig_current_level > self._autoconfig_best_level:
                self._autoconfig_best_level = self._autoconfig_current_level
                self._autoconfig_best_mic = self._autoconfig_current_idx - 1

        if self._autoconfig_current_idx >= len(self._autoconfig_device_list):
            self._finish_autoconfig()
            return False

        device = self._autoconfig_device_list[self._autoconfig_current_idx]
        self._autoconfig_current_level = 0.0

        def _cb(indata, _frames, _time_info, _status):
            if indata.size:
                rms = float(np.sqrt(np.mean(indata**2)))
                lvl = min(1.0, rms * 5.0)
                if lvl > self._autoconfig_current_level:
                    self._autoconfig_current_level = lvl

        try:
            dev_arg = device.get("index")
            self._autoconfig_stream = sd.InputStream(
                samplerate=16_000,
                channels=1,
                dtype="float32",
                device=dev_arg,
                callback=_cb,
            )
            self._autoconfig_stream.start()
        except Exception as exc:
            logger.debug("Auto-config skipped device %s: %s", device.get("name"), exc)

        self._autoconfig_current_idx += 1
        self._autoconfig_progress.set_fraction(
            self._autoconfig_current_idx / max(1, len(self._autoconfig_device_list))
        )
        GLib.timeout_add(600, self._autoconfig_step)
        return False

    def _finish_autoconfig(self) -> None:
        if self._autoconfig_dialog:
            self._autoconfig_dialog.close()
            self._autoconfig_dialog = None

        if self._autoconfig_best_mic is not None and self._autoconfig_best_level > 0.01:
            self._mic_combo.set_selected(self._autoconfig_best_mic)
            self._win.show_toast("Microphone auto-configured successfully.")
        else:
            self._win.show_toast("Could not detect speech on any microphone.")

        if self._is_visible_on_screen and self._tabs.get_active_tab() == "speech":
            self.start_mic_test()

    def start_mic_test(self) -> None:
        """Start the live microphone level meter stream."""
        self.stop_mic_test()
        device_arg = Recorder.resolve_device(self._config.get("microphone"))

        try:
            self._test_stream = sd.InputStream(
                samplerate=16_000,
                channels=1,
                dtype="float32",
                device=device_arg,
                callback=self._mic_test_callback,
            )
            self._test_stream.start()
            self._test_timer_id = GLib.timeout_add(50, self._update_mic_level_ui)
        except Exception as exc:
            logger.debug("Could not start mic test stream: %s", exc)
            self._mic_level_bar.set_value(0.0)

    def _mic_test_callback(self, indata, _frames, _time_info, _status) -> None:
        if indata.size:
            rms = float(np.sqrt(np.mean(indata**2)))
            self._test_audio_level = min(1.0, rms * 5.0)

    def _update_mic_level_ui(self) -> bool:
        current = self._mic_level_bar.get_value()
        target = self._test_audio_level
        new_val = target if target > current else max(0.0, current - 0.05)
        self._mic_level_bar.set_value(new_val)
        return True

    def stop_mic_test(self) -> None:
        """Stop the microphone level meter stream."""
        if self._test_timer_id:
            GLib.source_remove(self._test_timer_id)
            self._test_timer_id = 0
        if self._test_stream:
            try:
                self._test_stream.stop()
                self._test_stream.close()
            except Exception as exc:
                logger.debug("Error closing mic test stream: %s", exc)
            self._test_stream = None
        self._test_audio_level = 0.0
        if hasattr(self, "_mic_level_bar"):
            self._mic_level_bar.set_value(0.0)
