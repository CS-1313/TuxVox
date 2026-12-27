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

"""Test Field tab (default landing view) for TuxVox.

Provides:
  - Multi-line dictation notepad with Live Streaming Preview + final accuracy pass
  - 2-Tab Control Bar (Voice | Custom Prompts) resetting to Voice on return / Accept / Cancel
  - Whole-Input & Sentence-by-Sentence Broom (🧹) with true mid-generation Stop AI cancel
  - Inline Review / Sentence X of Y Stepper Sub-View (Cancel | Skip | Retry | Accept)
  - Custom Prompts execution with neutral fenced wrapper + Strip Commentary
  - Clean Clipboard helper, Undo stack, and hands-free Auto-Groom
  - Collapsible bottom-half auto-scrolling AI Hacker Terminal (visible when Local AI is ON)
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from datetime import datetime
from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gdk, GLib, Gtk, Pango

from tuxvox.ai_engine import AIEngineResult, is_llama_cpp_available
from tuxvox.ai_safeguards import AIVerdict
from tuxvox.logger import logger
from tuxvox.models import (
    get_ai_model_display_name,
    get_speech_model_spec,
    resolve_speech_model_id,
)
from tuxvox.recorder import SilenceDetector
from tuxvox.sentence_splitter import (
    SentenceSegment,
    reconstruct_text,
    split_sentences_smart,
)
from tuxvox.transcriber import StreamingSession, TranscriptionResult
from tuxvox.ui.widgets import make_uncropped_dropdown_list_factory

if TYPE_CHECKING:
    from tuxvox.app_window import AppWindow


class TestFieldTab(Gtk.Box):
    """Tab 1: Test Field — Dictation Notepad + Voice/Custom Prompts + Stepper + AI Terminal."""

    def __init__(self, app_window: AppWindow) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self._win = app_window
        self._config = app_window._config

        self.set_margin_start(20)
        self.set_margin_end(20)
        self.set_margin_top(12)
        self.set_margin_bottom(12)
        self.set_vexpand(True)
        self.set_hexpand(True)

        # Streaming / undo / silence state
        self._undo_stack: list[str] = []
        self._is_loading_model = False
        self._streaming_session: StreamingSession | None = None
        self._silence_detector: SilenceDetector | None = None
        self._chunk_queue: queue.Queue | None = None
        self._preview_stop_event: threading.Event | None = None
        self._live_start_mark: Gtk.TextMark | None = None
        self._live_end_mark: Gtk.TextMark | None = None
        self._last_transcribed_text = ""

        # Local AI Broom / Custom Prompts / Review / Stepper / Hacker Terminal state
        self._is_ai_running = False
        self._review_mode: str = "whole"  # "whole" | "custom_prompt" | "stepper"
        self._review_original_text = ""
        self._review_proposed_text = ""
        self._active_custom_prompt: dict[str, str] | None = None
        self._custom_prompt_items: list[dict[str, str]] = []
        self._selected_prompt_title: str = ""
        self._syncing_prompt_dropdown = False

        # Sentence-by-Sentence Stepper state
        self._stepper_active = False
        self._stepper_original_full_text = ""
        self._stepper_segments: list[SentenceSegment] = []
        self._stepper_replacements: dict[int, str] = {}
        self._stepper_index = 0
        self._stepper_undo_pushed = False
        self._stepper_accepted_count = 0

        self._inspector_auto_scroll = True
        self._programmatic_scroll = False
        self._session_entries: deque[str] = deque(maxlen=40)
        self._live_stream_text: str = ""
        self._session_log_expanded: bool = False

        self._build_ui()
        self.reset_to_voice_tab()
        self.refresh_ui_state()
        self.set_status_ready()

    # ── UI Construction ──────────────────────────────────────────────

    def _build_ui(self) -> None:
        # ── Top half: Notepad + Review/Stepper Sub-View + 2-Tab Control Bar ──
        top_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        top_box.set_vexpand(True)
        top_box.set_hexpand(True)

        # Notepad text view
        self._text_buffer = Gtk.TextBuffer()
        self._create_text_tags()

        self._text_view = Gtk.TextView(buffer=self._text_buffer)
        self._text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._text_view.set_top_margin(12)
        self._text_view.set_bottom_margin(12)
        self._text_view.set_left_margin(12)
        self._text_view.set_right_margin(12)
        self._text_view.add_css_class("transcript-editor")

        scrolled = Gtk.ScrolledWindow()
        scrolled.set_child(self._text_view)
        scrolled.set_vexpand(True)
        scrolled.set_hexpand(True)
        scrolled.set_min_content_height(140)
        scrolled.add_css_class("card")
        top_box.append(scrolled)

        # ── Inline Review / Sentence X of Y Stepper Sub-View ──
        self._review_box = self._build_review_subview()
        self._review_box.set_visible(False)
        top_box.append(self._review_box)

        # ── 2-Tab Control Bar Switcher (Voice | Custom Prompts — visible when Local AI ON) ──
        self._mode_switcher_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        self._mode_switcher_box.set_homogeneous(True)
        self._mode_switcher_box.set_halign(Gtk.Align.CENTER)
        self._mode_switcher_box.set_size_request(320, -1)
        self._mode_switcher_box.add_css_class("linked")

        self._voice_tab_btn = Gtk.ToggleButton(label="🎙 Voice")
        self._voice_tab_btn.set_active(True)
        self._voice_tab_btn.connect("toggled", self._on_control_bar_toggled, "voice")

        self._prompts_tab_btn = Gtk.ToggleButton(label="✨ Custom Prompts")
        self._prompts_tab_btn.set_group(self._voice_tab_btn)
        self._prompts_tab_btn.connect("toggled", self._on_control_bar_toggled, "prompts")

        self._mode_switcher_box.append(self._voice_tab_btn)
        self._mode_switcher_box.append(self._prompts_tab_btn)
        top_box.append(self._mode_switcher_box)

        # Stack holding Voice controls vs Custom Prompts bar
        self._controls_stack = Gtk.Stack()
        self._controls_stack.set_hexpand(True)
        self._controls_stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        self._controls_stack.set_transition_duration(120)

        # Pane A: Voice Controls (Undo | Broom | Mic | Copy | Clean Clipboard | Clear)
        voice_box = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=8,
            halign=Gtk.Align.CENTER,
        )

        self._undo_btn = Gtk.Button()
        undo_content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        undo_content.append(Gtk.Image.new_from_icon_name("edit-undo-symbolic"))
        undo_content.append(Gtk.Label(label="Undo"))
        self._undo_btn.set_child(undo_content)
        self._undo_btn.set_sensitive(False)
        self._undo_btn.set_tooltip_text("Restore text prior to last dictation, Broom, or Prompt")
        self._undo_btn.connect("clicked", self._on_undo_clicked)
        voice_box.append(self._undo_btn)

        self._broom_btn = Gtk.Button()
        self._broom_btn.connect("clicked", self._on_broom_clicked)
        self._set_broom_button_state(running=False)
        voice_box.append(self._broom_btn)

        self._record_btn = Gtk.Button()
        self._record_btn.set_size_request(210, 42)
        self._record_btn.add_css_class("pill")
        self._record_btn.add_css_class("suggested-action")
        self._record_btn.connect("clicked", self._on_record_clicked)
        self._set_record_button_state("idle")
        voice_box.append(self._record_btn)

        self._copy_btn = Gtk.Button()
        copy_content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        copy_content.append(Gtk.Image.new_from_icon_name("edit-copy-symbolic"))
        self._copy_label = Gtk.Label(label="Copy")
        copy_content.append(self._copy_label)
        self._copy_btn.set_child(copy_content)
        self._copy_btn.connect("clicked", self._on_copy_clicked)
        voice_box.append(self._copy_btn)

        self._paste_clean_btn = Gtk.Button()
        paste_content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        paste_content.append(Gtk.Image.new_from_icon_name("edit-paste-symbolic"))
        self._paste_clean_label = Gtk.Label(label="Paste Clipboard")
        paste_content.append(self._paste_clean_label)
        self._paste_clean_btn.set_child(paste_content)
        self._paste_clean_btn.connect("clicked", self._on_paste_clipboard_clicked)
        voice_box.append(self._paste_clean_btn)

        self._clear_btn = Gtk.Button()
        clear_content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        clear_content.append(Gtk.Image.new_from_icon_name("edit-clear-all-symbolic"))
        clear_content.append(Gtk.Label(label="Clear"))
        self._clear_btn.set_child(clear_content)
        self._clear_btn.connect("clicked", self._on_clear_clicked)
        voice_box.append(self._clear_btn)

        self._controls_stack.add_named(voice_box, "voice")

        # Pane B: Custom Prompts Bar (Scrollable Dropdown + Run/Stop AI + Manage…)
        prompts_clamp = Adw.Clamp(maximum_size=760)
        prompts_clamp.set_hexpand(True)

        prompts_bar = Gtk.Box(
            orientation=Gtk.Orientation.HORIZONTAL,
            spacing=10,
            halign=Gtk.Align.FILL,
            valign=Gtk.Align.CENTER,
        )
        prompts_bar.set_hexpand(True)

        self._prompts_model = Gtk.StringList()
        self._prompts_dropdown = Gtk.DropDown(model=self._prompts_model)
        self._prompts_dropdown.set_hexpand(True)
        self._prompts_dropdown.set_valign(Gtk.Align.CENTER)
        self._prompts_dropdown.set_size_request(240, 38)
        self._prompts_dropdown.set_expression(
            Gtk.PropertyExpression.new(Gtk.StringObject, None, "string")
        )
        self._prompts_dropdown.set_list_factory(
            make_uncropped_dropdown_list_factory(self._prompts_dropdown)
        )
        self._prompts_dropdown.connect("notify::selected", self._on_prompt_selection_changed)
        prompts_bar.append(self._prompts_dropdown)

        self._run_prompt_btn = Gtk.Button()
        self._run_prompt_btn.set_valign(Gtk.Align.CENTER)
        self._run_prompt_btn.set_size_request(150, 38)
        self._run_prompt_btn.add_css_class("pill")
        self._run_prompt_btn.connect("clicked", self._on_run_prompt_clicked)
        self._set_run_prompt_button_state(running=False)
        prompts_bar.append(self._run_prompt_btn)

        manage_btn = Gtk.Button(label="Manage…")
        manage_btn.set_valign(Gtk.Align.CENTER)
        manage_btn.add_css_class("flat")
        manage_btn.set_tooltip_text("Add, edit, or delete Custom Prompts")
        manage_btn.connect("clicked", lambda *_: self._win.switch_to_tab("custom", "prompts"))
        prompts_bar.append(manage_btn)

        prompts_clamp.set_child(prompts_bar)
        self._controls_stack.add_named(prompts_clamp, "prompts")
        top_box.append(self._controls_stack)
        self.append(top_box)

        # ── Bottom half: Live Auto-Scrolling AI Hacker Terminal ──
        self._ai_inspector_box = self._build_hacker_terminal()
        self.append(self._ai_inspector_box)

        # ── Status Bar ──
        status_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)

        self._privacy_label = Gtk.Label(label="🔒 100% Offline & Private")
        self._privacy_label.set_halign(Gtk.Align.START)
        self._privacy_label.add_css_class("status-bar")
        self._privacy_label.add_css_class("dim-label")
        status_box.append(self._privacy_label)

        sep1 = Gtk.Label(label="|")
        sep1.add_css_class("dim-label")
        sep1.set_opacity(0.4)
        status_box.append(sep1)

        self._engine_btn = Gtk.Button()
        self._engine_btn.add_css_class("flat")
        self._engine_btn.add_css_class("engine-badge")
        self._engine_btn.set_tooltip_text("Click to switch or download Speech Engines")
        self._engine_btn.connect(
            "clicked", lambda *_: self._win.switch_to_tab("engines", "speech")
        )
        status_box.append(self._engine_btn)

        self._ai_sep = Gtk.Label(label="|")
        self._ai_sep.add_css_class("dim-label")
        self._ai_sep.set_opacity(0.4)
        self._ai_sep.set_visible(False)
        status_box.append(self._ai_sep)

        self._ai_model_badge = Gtk.Button()
        self._ai_model_badge.add_css_class("flat")
        self._ai_model_badge.add_css_class("engine-badge")
        self._ai_model_badge.set_tooltip_text("Click to switch or manage Local AI Engines")
        self._ai_model_badge.set_visible(False)
        self._ai_model_badge.connect(
            "clicked", lambda *_: self._win.switch_to_tab("engines", "ai")
        )
        status_box.append(self._ai_model_badge)

        sep2 = Gtk.Label(label="|")
        sep2.add_css_class("dim-label")
        sep2.set_opacity(0.4)
        status_box.append(sep2)

        self._download_progress = Gtk.ProgressBar()
        self._download_progress.set_valign(Gtk.Align.CENTER)
        self._download_progress.set_size_request(180, -1)
        self._download_progress.set_show_text(True)
        self._download_progress.set_visible(False)
        status_box.append(self._download_progress)

        self._status_label = Gtk.Label()
        self._status_label.set_halign(Gtk.Align.START)
        self._status_label.set_hexpand(True)
        self._status_label.set_ellipsize(Pango.EllipsizeMode.END)
        self._status_label.add_css_class("status-bar")
        status_box.append(self._status_label)

        self.append(status_box)

    def _build_review_subview(self) -> Gtk.Box:
        """Build inline Review / Sentence X of Y Stepper card."""
        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        card.add_css_class("card")
        card.set_margin_top(2)
        card.set_margin_bottom(2)

        inner = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        inner.set_margin_start(12)
        inner.set_margin_end(12)
        inner.set_margin_top(10)
        inner.set_margin_bottom(10)

        hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        self._review_title_label = Gtk.Label(label="🧹 Review Proposed Changes", xalign=0.0)
        self._review_title_label.add_css_class("heading")
        self._review_title_label.set_hexpand(True)
        hdr.append(self._review_title_label)

        self._review_meta_label = Gtk.Label(label="")
        self._review_meta_label.add_css_class("dim-label")
        self._review_meta_label.add_css_class("caption")
        hdr.append(self._review_meta_label)
        inner.append(hdr)

        diff_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        diff_box.set_homogeneous(True)

        # Original column
        orig_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        orig_lbl = Gtk.Label(label="Original", xalign=0.0)
        orig_lbl.add_css_class("caption")
        orig_lbl.add_css_class("dim-label")
        orig_col.append(orig_lbl)

        self._review_orig_buf = Gtk.TextBuffer()
        orig_tv = Gtk.TextView(buffer=self._review_orig_buf)
        orig_tv.set_editable(False)
        orig_tv.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        orig_tv.set_top_margin(6)
        orig_tv.set_bottom_margin(6)
        orig_tv.set_left_margin(8)
        orig_tv.set_right_margin(8)
        orig_sc = Gtk.ScrolledWindow()
        orig_sc.set_child(orig_tv)
        orig_sc.set_min_content_height(72)
        orig_sc.set_max_content_height(125)
        orig_sc.add_css_class("card")
        orig_col.append(orig_sc)
        diff_box.append(orig_col)

        # Proposed column
        prop_col = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        prop_lbl = Gtk.Label(label="Proposed", xalign=0.0)
        prop_lbl.add_css_class("caption")
        prop_lbl.add_css_class("dim-label")
        prop_col.append(prop_lbl)

        self._review_prop_buf = Gtk.TextBuffer()
        prop_tv = Gtk.TextView(buffer=self._review_prop_buf)
        prop_tv.set_editable(False)
        prop_tv.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        prop_tv.set_top_margin(6)
        prop_tv.set_bottom_margin(6)
        prop_tv.set_left_margin(8)
        prop_tv.set_right_margin(8)
        prop_sc = Gtk.ScrolledWindow()
        prop_sc.set_child(prop_tv)
        prop_sc.set_min_content_height(72)
        prop_sc.set_max_content_height(125)
        prop_sc.add_css_class("card")
        prop_col.append(prop_sc)
        diff_box.append(prop_col)

        inner.append(diff_box)

        # Single-line buttons: Cancel | [Skip] | Retry | Accept
        btn_row = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        btn_row.set_halign(Gtk.Align.END)

        cancel_btn = Gtk.Button(label="Cancel")
        cancel_btn.connect("clicked", self._on_review_cancel)

        self._review_skip_btn = Gtk.Button(label="Skip")
        self._review_skip_btn.set_tooltip_text("Keep this sentence unchanged and move to the next")
        self._review_skip_btn.set_visible(False)
        self._review_skip_btn.connect("clicked", self._on_review_skip)

        retry_btn = Gtk.Button(label="Retry")
        retry_btn.set_tooltip_text("Generate a fresh alternative (varies sampling even at temp 0)")
        retry_btn.connect("clicked", self._on_review_retry)

        self._review_accept_btn = Gtk.Button(label="Accept")
        self._review_accept_btn.add_css_class("suggested-action")
        self._review_accept_btn.connect("clicked", self._on_review_accept)

        btn_row.append(cancel_btn)
        btn_row.append(self._review_skip_btn)
        btn_row.append(retry_btn)
        btn_row.append(self._review_accept_btn)
        inner.append(btn_row)

        card.append(inner)
        return card

    def _build_hacker_terminal(self) -> Gtk.Box:
        """Build the collapsible bottom dark monospace auto-scrolling Session Log."""
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        box.set_vexpand(False)

        insp_header = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)

        self._session_toggle_btn = Gtk.Button(label="▸ Session Log")
        self._session_toggle_btn.add_css_class("flat")
        self._session_toggle_btn.add_css_class("heading")
        self._session_toggle_btn.set_tooltip_text(
            "Show or hide the live in-memory Session Log (last 40 STT & AI runs)"
        )
        self._session_toggle_btn.connect("clicked", self._on_session_log_toggled)
        insp_header.append(self._session_toggle_btn)

        spacer = Gtk.Box()
        spacer.set_hexpand(True)
        insp_header.append(spacer)

        self._jump_bottom_btn = Gtk.Button(label="Jump to Bottom")
        self._jump_bottom_btn.add_css_class("flat")
        self._jump_bottom_btn.set_visible(False)
        self._jump_bottom_btn.connect("clicked", self._on_jump_to_bottom_clicked)
        insp_header.append(self._jump_bottom_btn)

        self._copy_insp_btn = Gtk.Button(label="Copy")
        self._copy_insp_btn.add_css_class("flat")
        self._copy_insp_btn.connect("clicked", self._on_copy_inspector_clicked)
        insp_header.append(self._copy_insp_btn)

        self._clear_insp_btn = Gtk.Button(label="Clear")
        self._clear_insp_btn.add_css_class("flat")
        self._clear_insp_btn.set_tooltip_text("Clear Session Log entries")
        self._clear_insp_btn.connect("clicked", self._on_clear_inspector_clicked)
        insp_header.append(self._clear_insp_btn)
        box.append(insp_header)

        self._inspector_buffer = Gtk.TextBuffer()
        self._inspector_view = Gtk.TextView(buffer=self._inspector_buffer)
        self._inspector_view.set_editable(False)
        self._inspector_view.set_cursor_visible(False)
        self._inspector_view.set_monospace(True)
        self._inspector_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._inspector_view.set_top_margin(8)
        self._inspector_view.set_bottom_margin(8)
        self._inspector_view.set_left_margin(10)
        self._inspector_view.set_right_margin(10)
        self._inspector_view.add_css_class("ai-terminal")

        self._insp_scroll = Gtk.ScrolledWindow()
        self._insp_scroll.set_child(self._inspector_view)
        self._insp_scroll.set_vexpand(True)
        self._insp_scroll.set_hexpand(True)
        self._insp_scroll.add_css_class("card")

        vadj = self._insp_scroll.get_vadjustment()
        vadj.connect("value-changed", self._on_inspector_scroll_changed)
        vadj.connect("changed", self._on_inspector_adj_changed)

        box.append(self._insp_scroll)
        self._render_session_log()
        return box

    def _create_text_tags(self) -> None:
        tag_table = self._text_buffer.get_tag_table()

        live_tag = Gtk.TextTag(name="live-preview")
        live_tag.set_property("style", Pango.Style.ITALIC)
        live_tag.set_property(
            "foreground-rgba", Gdk.RGBA(red=0.55, green=0.65, blue=0.80, alpha=0.85)
        )
        tag_table.add(live_tag)

    # ── 2-Tab Control Bar (Voice | Custom Prompts) ───────────────────

    def reset_to_voice_tab(self) -> None:
        """Reset the Test Field 2-tab control bar back to Voice."""
        if hasattr(self, "_voice_tab_btn"):
            self._voice_tab_btn.set_active(True)
            self._controls_stack.set_visible_child_name("voice")

    def _on_control_bar_toggled(self, btn: Gtk.ToggleButton, tab_name: str) -> None:
        if btn.get_active():
            self._controls_stack.set_visible_child_name(tab_name)

    def _refresh_custom_prompt_pills(self, ai_ready: bool) -> None:
        """Populate the scrollable Custom Prompts dropdown and sync Run/Stop sensitivity."""
        prompts: list[dict[str, str]] = []
        for item in sorted(
            list(self._config.get("custom_prompts") or []),
            key=lambda x: x.get("title", "").lower(),
        ):
            title = item.get("title", "").strip()
            prompt_text = item.get("prompt", "").strip()
            if title and prompt_text:
                prompts.append({"title": title, "prompt": prompt_text})

        self._custom_prompt_items = prompts
        self._syncing_prompt_dropdown = True
        try:
            if not prompts:
                self._prompts_model = Gtk.StringList.new(["No custom prompts yet"])
                self._prompts_dropdown.set_model(self._prompts_model)
                self._prompts_dropdown.set_enable_search(False)
                self._prompts_dropdown.set_selected(0)
                self._prompts_dropdown.set_sensitive(False)
                self._prompts_dropdown.set_tooltip_text(
                    "No custom prompts yet — click Manage… to add one."
                )
            else:
                labels = [f"✨ {p['title']}" for p in prompts]
                self._prompts_model = Gtk.StringList.new(labels)
                self._prompts_dropdown.set_model(self._prompts_model)
                self._prompts_dropdown.set_enable_search(len(prompts) >= 6)

                selected_idx = 0
                if self._selected_prompt_title:
                    for idx, p in enumerate(prompts):
                        if p["title"] == self._selected_prompt_title:
                            selected_idx = idx
                            break
                self._prompts_dropdown.set_selected(selected_idx)
                self._selected_prompt_title = prompts[selected_idx]["title"]
                self._prompts_dropdown.set_sensitive(not self._is_ai_running)
                self._prompts_dropdown.set_tooltip_text(prompts[selected_idx]["prompt"])
        finally:
            self._syncing_prompt_dropdown = False

        self._set_run_prompt_button_state(running=self._is_ai_running)
        if self._is_ai_running:
            self._run_prompt_btn.set_sensitive(True)
            self._run_prompt_btn.set_tooltip_text("Stop the currently running AI pass")
        elif not prompts:
            self._run_prompt_btn.set_sensitive(False)
            self._run_prompt_btn.set_tooltip_text(
                "Add a Custom Prompt in Custom → Custom Prompts first."
            )
        elif not ai_ready:
            self._run_prompt_btn.set_sensitive(False)
            self._run_prompt_btn.set_tooltip_text(
                "No Active AI Model selected — download or select one in Engines → AI Engines"
            )
        else:
            self._run_prompt_btn.set_sensitive(True)
            self._run_prompt_btn.set_tooltip_text(
                f"Run '{self._selected_prompt_title}' on the Test Field text"
            )

    def _on_prompt_selection_changed(self, dropdown: Gtk.DropDown, _pspec) -> None:
        if self._syncing_prompt_dropdown or not self._custom_prompt_items:
            return
        idx = int(dropdown.get_selected())
        if 0 <= idx < len(self._custom_prompt_items):
            chosen = self._custom_prompt_items[idx]
            self._selected_prompt_title = chosen["title"]
            self._prompts_dropdown.set_tooltip_text(chosen["prompt"])
            if not self._is_ai_running:
                self._run_prompt_btn.set_tooltip_text(
                    f"Run '{chosen['title']}' on the Test Field text"
                )

    def _set_run_prompt_button_state(self, running: bool) -> None:
        self._run_prompt_btn.remove_css_class("suggested-action")
        self._run_prompt_btn.remove_css_class("destructive-action")
        content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        content.set_halign(Gtk.Align.CENTER)
        if running:
            content.append(Gtk.Image.new_from_icon_name("process-stop-symbolic"))
            content.append(Gtk.Label(label="Stop AI"))
            self._run_prompt_btn.set_child(content)
            self._run_prompt_btn.add_css_class("destructive-action")
            self._run_prompt_btn.set_sensitive(True)
        else:
            content.append(Gtk.Label(label="✨"))
            content.append(Gtk.Label(label="Run Prompt"))
            self._run_prompt_btn.set_child(content)
            self._run_prompt_btn.add_css_class("suggested-action")

    def _on_run_prompt_clicked(self, _btn: Gtk.Button) -> None:
        if self._is_ai_running:
            self._on_stop_ai_clicked(_btn)
            return
        if not self._custom_prompt_items:
            self._win.show_toast("Add a Custom Prompt in Custom → Custom Prompts first.")
            return
        idx = int(self._prompts_dropdown.get_selected())
        if not (0 <= idx < len(self._custom_prompt_items)):
            idx = 0
        chosen = self._custom_prompt_items[idx]
        self._on_custom_prompt_clicked(chosen["title"], chosen["prompt"])

    # ── Public Accessors & Sync ──────────────────────────────────────

    @property
    def text_buffer(self) -> Gtk.TextBuffer:
        return self._text_buffer

    @property
    def text_view(self) -> Gtk.TextView:
        return self._text_view

    def _is_ai_model_ready(self) -> bool:
        if not self._config.get("ai_cleaning_enabled"):
            return False
        ai_model = self._config.get("ai_model") or ""
        if not ai_model:
            return False
        return self._win._transcriber.model_manager.is_ai_model_installed(ai_model)

    def refresh_ui_state(self) -> None:
        """Sync engine label, AI Inspector, Voice/Prompts switcher, and Broom controls."""
        model_id = resolve_speech_model_id(self._config.get("model"))
        spec = get_speech_model_spec(model_id)
        installed = self._win._transcriber.model_manager.is_speech_model_installed(model_id)
        status_dot = "●" if installed else "○"
        self._engine_btn.set_label(f"{status_dot} {spec.name}")

        ai_enabled = bool(self._config.get("ai_cleaning_enabled"))
        ai_model = self._config.get("ai_model") or ""
        ai_ready = self._is_ai_model_ready()

        self._ai_inspector_box.set_visible(True)
        self._ai_sep.set_visible(ai_enabled)
        self._ai_model_badge.set_visible(ai_enabled)
        pref = self._config.get("session_log_expanded")
        expanded = ai_enabled if pref is None else bool(pref)
        self._apply_session_log_expanded(expanded)

        self._mode_switcher_box.set_visible(ai_enabled)
        if not ai_enabled:
            self.reset_to_voice_tab()

        self._refresh_custom_prompt_pills(ai_ready)

        if ai_enabled:
            if ai_ready:
                self._ai_model_badge.set_label(f"● {get_ai_model_display_name(ai_model)}")
                self._broom_btn.set_sensitive(True)
                self._broom_btn.set_tooltip_text(
                    "Proofread Test Field with local AI (click again mid-run to Stop AI)"
                )
                self._paste_clean_label.set_text("Broom Clipboard")
                self._paste_clean_btn.set_tooltip_text(
                    "Paste text from your clipboard and proofread it with Broom"
                )
            else:
                self._ai_model_badge.set_label("○ No AI Model")
                self._broom_btn.set_sensitive(self._is_ai_running)
                self._broom_btn.set_tooltip_text(
                    "No Active AI Model selected — download or select one in Engines → AI Engines"
                )
                self._paste_clean_label.set_text("Paste Clipboard")
                self._paste_clean_btn.set_tooltip_text(
                    "Paste text from your clipboard into the Test Field"
                )
        else:
            self._broom_btn.set_sensitive(False)
            self._broom_btn.set_tooltip_text(
                "Enable Local AI Cleaning (Experimental) in Settings → AI Settings"
            )
            self._paste_clean_label.set_text("Paste Clipboard")
            self._paste_clean_btn.set_tooltip_text(
                "Paste text from your clipboard into the Test Field"
            )

    def get_all_text(self) -> str:
        start = self._text_buffer.get_start_iter()
        end = self._text_buffer.get_end_iter()
        return self._text_buffer.get_text(start, end, True)

    def _push_undo_snapshot(self, snapshot: str | None = None) -> None:
        current = self.get_all_text() if snapshot is None else snapshot
        if not self._undo_stack or self._undo_stack[-1] != current:
            self._undo_stack.append(current)
            if len(self._undo_stack) > 25:
                self._undo_stack.pop(0)
        self._undo_btn.set_sensitive(bool(self._undo_stack))

    # ── Status Helpers ───────────────────────────────────────────────

    def _remove_status_classes(self) -> None:
        for cls in ("status-ready", "status-recording", "status-transcribing", "recording-pulse"):
            self._status_label.remove_css_class(cls)

    def set_status_ready(self) -> None:
        mode = self._config.get("dictation_mode") or "live_streaming"
        mode_lbl = "Live Preview" if mode == "live_streaming" else "Transcribe on Stop"
        self._status_label.set_text(f"● Ready ({mode_lbl})")
        self._remove_status_classes()
        self._status_label.add_css_class("status-ready")

    def set_status_loading_model(self, model_name: str = "") -> None:
        suffix = f" ({model_name})" if model_name else ""
        self._status_label.set_text(f"⏳ Loading Speech Model{suffix}…")
        self._remove_status_classes()
        self._status_label.add_css_class("status-transcribing")

    def set_status_recording(self, live: bool = False) -> None:
        suffix = " — live preview active" if live else "… speak now"
        self._status_label.set_text(f"● Listening{suffix}")
        self._remove_status_classes()
        self._status_label.add_css_class("status-recording")
        self._status_label.add_css_class("recording-pulse")

    def set_status_transcribing(self, message: str = "⏳ Finalizing transcription…") -> None:
        self._status_label.set_text(message)
        self._remove_status_classes()
        self._status_label.add_css_class("status-transcribing")

    def set_status_error(self, message: str) -> None:
        self._status_label.set_text(f"⚠ {message}")
        self._remove_status_classes()
        self._status_label.add_css_class("status-recording")

    def _update_download_progress(self, current: int, total: int, phase: str) -> bool:
        if phase == "connecting":
            self._download_progress.set_visible(True)
            self._status_label.set_visible(False)
            self._download_progress.pulse()
            self._download_progress.set_text("Connecting…")
            return False

        if phase == "extracting":
            self._download_progress.set_visible(True)
            self._status_label.set_visible(False)
            self._download_progress.pulse()
            self._download_progress.set_text("Extracting speech model…")
            return False

        if total > 0:
            fraction = min(1.0, max(0.0, current / total))
            self._download_progress.set_fraction(fraction)
            mb_cur = current / (1024 * 1024)
            mb_tot = total / (1024 * 1024)
            self._download_progress.set_text(f"Downloading {mb_cur:.0f}/{mb_tot:.0f} MB")
            if not self._download_progress.get_visible():
                self._download_progress.set_visible(True)
                self._status_label.set_visible(False)
        return False

    def _hide_download_progress(self) -> None:
        self._download_progress.set_visible(False)
        self._status_label.set_visible(True)

    # ── Button States ────────────────────────────────────────────────

    def _set_record_button_state(self, state: str) -> None:
        self._record_btn.remove_css_class("suggested-action")
        self._record_btn.remove_css_class("destructive-action")

        content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        content.set_halign(Gtk.Align.CENTER)

        if state == "loading":
            spinner = Gtk.Spinner()
            spinner.start()
            content.append(spinner)
            content.append(Gtk.Label(label="Loading Speech Model…"))
            self._record_btn.set_child(content)
            self._record_btn.set_sensitive(False)
        elif state == "recording":
            content.append(Gtk.Image.new_from_icon_name("media-playback-stop-symbolic"))
            content.append(Gtk.Label(label="Stop Recording"))
            self._record_btn.set_child(content)
            self._record_btn.add_css_class("destructive-action")
            self._record_btn.set_sensitive(True)
        elif state == "finalizing":
            spinner = Gtk.Spinner()
            spinner.start()
            content.append(spinner)
            content.append(Gtk.Label(label="Finalizing…"))
            self._record_btn.set_child(content)
            self._record_btn.set_sensitive(False)
        else:
            content.append(Gtk.Image.new_from_icon_name("audio-input-microphone-symbolic"))
            content.append(Gtk.Label(label="Start Recording"))
            self._record_btn.set_child(content)
            self._record_btn.add_css_class("suggested-action")
            self._record_btn.set_sensitive(True)

    def _set_broom_button_state(self, running: bool) -> None:
        self._broom_btn.remove_css_class("destructive-action")
        content = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        if running:
            content.append(Gtk.Image.new_from_icon_name("process-stop-symbolic"))
            content.append(Gtk.Label(label="Stop AI"))
            self._broom_btn.set_child(content)
            self._broom_btn.add_css_class("destructive-action")
            self._broom_btn.set_sensitive(True)
        else:
            content.append(Gtk.Label(label="🧹"))
            content.append(Gtk.Label(label="Broom"))
            self._broom_btn.set_child(content)

    # ── Unified Rolling Session Log (STT + Inline + Local AI) ────────

    _SESSION_LOG_SEP: str = "\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"

    def _apply_session_log_expanded(self, expanded: bool) -> None:
        self._session_log_expanded = expanded
        self._session_toggle_btn.set_label("▾ Session Log" if expanded else "▸ Session Log")
        self._insp_scroll.set_visible(expanded)
        self._copy_insp_btn.set_visible(expanded)
        self._clear_insp_btn.set_visible(expanded)
        if not expanded:
            self._jump_bottom_btn.set_visible(False)
            self._ai_inspector_box.set_size_request(-1, -1)
        else:
            self._ai_inspector_box.set_size_request(-1, 170)
            if self._inspector_auto_scroll:
                GLib.idle_add(self._scroll_inspector_to_bottom)

    def _on_session_log_toggled(self, _btn: Gtk.Button) -> None:
        new_state = not self._session_log_expanded
        self._config.set("session_log_expanded", new_state)
        self._apply_session_log_expanded(new_state)

    def _on_clear_inspector_clicked(self, _btn: Gtk.Button) -> None:
        self._session_entries.clear()
        self._live_stream_text = ""
        self._inspector_auto_scroll = True
        self._jump_bottom_btn.set_visible(False)
        self._render_session_log()
        self._win.show_toast("Session Log cleared")

    def _render_session_log(self) -> None:
        parts = list(self._session_entries)
        if self._live_stream_text:
            parts.append(self._live_stream_text)
        if not parts:
            self._inspector_buffer.set_text(
                "[TuxVox Session Log — Ready]\n"
                "Recent dictations (Test Field & Inline Mode) and Local AI runs appear here "
                "(rolling last 40 entries, in-memory only)."
            )
            return
        self._inspector_buffer.set_text(self._SESSION_LOG_SEP.join(parts))

    def append_session_log_entry(self, block: str) -> bool:
        """Append a completed STT or AI entry to the rolling 40-entry Session Log."""
        cleaned = (block or "").strip()
        if not cleaned:
            return False
        self._live_stream_text = ""
        self._session_entries.append(cleaned)
        self._render_session_log()
        if self._inspector_auto_scroll and self._session_log_expanded:
            GLib.idle_add(self._scroll_inspector_to_bottom)
        return False

    def log_stt_event(
        self,
        source: str,
        model_name: str,
        text: str,
        duration_sec: float = 0.0,
        catchwords_used: bool = False,
        delivery: str = "",
    ) -> bool:
        """Record a Panel STT or Inline STT transcription in the Session Log."""
        ts = datetime.now().strftime("%H:%M:%S")
        bits = [f"[{ts}] {source}", model_name or "Speech Engine"]
        if duration_sec > 0:
            bits.append(f"{duration_sec:.2f}s")
        bits.append(f"catchwords: {'on' if catchwords_used else 'off'}")
        if delivery:
            bits.append(delivery)
        body = text.strip() if text and text.strip() else "(no speech detected)"
        block = f"{' | '.join(bits)}\n--- TRANSCRIPT ---\n{body}"
        return self.append_session_log_entry(block)

    def log_ai_result_entry(self, result: AIEngineResult, source: str = "") -> bool:
        """Append a completed AIEngineResult (e.g. Inline Auto-Groom) to the Session Log."""
        block = self._win._ai_engine.format_diagnostic_block(result)
        if source:
            block = f"[{source}]\n{block}"
        return self.append_session_log_entry(block)

    def _on_inspector_scroll_changed(self, adj: Gtk.Adjustment) -> None:
        if self._programmatic_scroll:
            return
        max_val = max(0.0, adj.get_upper() - adj.get_page_size())
        dist_from_bottom = max_val - adj.get_value()
        if dist_from_bottom > 24.0:
            self._inspector_auto_scroll = False
            self._jump_bottom_btn.set_visible(True)
        else:
            self._inspector_auto_scroll = True
            self._jump_bottom_btn.set_visible(False)

    def _on_inspector_adj_changed(self, _adj: Gtk.Adjustment) -> None:
        if self._inspector_auto_scroll:
            self._scroll_inspector_to_bottom()

    def _scroll_inspector_to_bottom(self) -> bool:
        adj = self._insp_scroll.get_vadjustment()
        if adj is not None:
            self._programmatic_scroll = True
            try:
                adj.set_value(max(0.0, adj.get_upper() - adj.get_page_size()))
            finally:
                self._programmatic_scroll = False
        return False

    def _on_jump_to_bottom_clicked(self, _btn: Gtk.Button) -> None:
        self._inspector_auto_scroll = True
        self._jump_bottom_btn.set_visible(False)
        self._scroll_inspector_to_bottom()

    def _inspector_reset_stream(self, header_label: str) -> None:
        self._inspector_auto_scroll = True
        self._inspector_stream_header = header_label
        self._jump_bottom_btn.set_visible(False)
        ts = datetime.now().strftime("%H:%M:%S")
        self._live_stream_text = f"[{ts}] {header_label} | Loading model…\n--- RAW OUTPUT ---\n"
        self._render_session_log()
        if self._session_log_expanded:
            GLib.idle_add(self._scroll_inspector_to_bottom)

    def _inspector_show_input(self, system_prompt: str, user_message: str) -> bool:
        """Display the exact --- INPUT --- block above --- RAW OUTPUT --- as soon as inference begins."""
        ts = datetime.now().strftime("%H:%M:%S")
        header_label = getattr(self, "_inspector_stream_header", "AI")
        self._live_stream_text = (
            f"[{ts}] {header_label} | Running…\n"
            f"--- INPUT ---\n"
            f"[SYSTEM]\n{system_prompt}\n\n"
            f"[USER]\n{user_message}\n"
            f"--- RAW OUTPUT ---\n"
        )
        self._render_session_log()
        if self._inspector_auto_scroll and self._session_log_expanded:
            self._scroll_inspector_to_bottom()
        return False

    def _inspector_append_token(self, token: str) -> bool:
        self._live_stream_text += token
        end_iter = self._inspector_buffer.get_end_iter()
        self._inspector_buffer.insert(end_iter, token)
        if self._inspector_auto_scroll and self._session_log_expanded:
            self._scroll_inspector_to_bottom()
        return False

    def _inspector_show_final(self, result: AIEngineResult) -> None:
        block = self._win._ai_engine.format_diagnostic_block(result)
        self.append_session_log_entry(block)

    # ── Broom (Whole-Input & Sentence-by-Sentence Stepper) ───────────

    def _on_stop_ai_clicked(self, _btn: Gtk.Button) -> None:
        if self._is_ai_running:
            self._win._ai_engine.cancel_current()
            self.set_status_transcribing("⏹ Stopping AI…")

    def _on_broom_clicked(self, _btn: Gtk.Button) -> None:
        if self._is_ai_running:
            self._win._ai_engine.cancel_current()
            self.set_status_transcribing("⏹ Stopping AI…")
            return

        if not self._is_ai_model_ready():
            self._win.show_toast("Select or download an AI model in Engines → AI Engines first.")
            return

        text = self.get_all_text()
        if not text.strip():
            self._win.show_toast("Type or dictate some text before running Broom.")
            return

        self._start_broom_from_scope(text)

    def _start_broom_from_scope(self, text: str) -> None:
        prof = self._config.get("ai_broom_profile") or {}
        scope = prof.get("proofreading_scope") or "sentence"
        if scope == "sentence":
            segments = split_sentences_smart(text)
            if segments:
                self._start_sentence_stepper(text, segments)
                return
        self._launch_whole_broom_pass(text=text.strip(), is_retry=False, auto_apply=False)

    # ── Sentence-by-Sentence Interactive Stepper ─────────────────────

    def _start_sentence_stepper(self, full_text: str, segments: list[SentenceSegment]) -> None:
        if self._is_ai_running:
            return
        if not is_llama_cpp_available():
            self._win.show_error_dialog(
                "Local AI Runtime Missing",
                "llama-cpp-python is not installed. Re-run ./setup.sh to install the CPU wheel.",
            )
            return

        self._review_box.set_visible(False)
        self._stepper_active = True
        self._stepper_original_full_text = full_text
        self._stepper_segments = segments
        self._stepper_replacements = {}
        self._stepper_index = 0
        self._stepper_undo_pushed = False
        self._stepper_accepted_count = 0

        self._win._ai_engine.configure_lifecycle(
            mode=self._config.get("ai_memory_lifecycle") or "cold_start",
            idle_timeout_sec=int(self._config.get("ai_idle_timeout_sec") or 300),
        )
        self._win._ai_engine.configure_guardrail(
            self._config.get("ai_resource_guardrail") or "smart"
        )
        self._run_stepper_sentence(idx=0, is_retry=False)

    def _run_stepper_sentence(self, idx: int, is_retry: bool = False) -> None:
        if not self._stepper_active:
            return
        total = len(self._stepper_segments)
        if idx >= total:
            self._finish_sentence_stepper()
            return

        ai_model = self._config.get("ai_model") or ""
        if not ai_model or not self._win._transcriber.model_manager.is_ai_model_installed(
            ai_model
        ):
            self._finish_sentence_stepper(toast="AI model is no longer installed.")
            return

        self._stepper_index = idx
        seg = self._stepper_segments[idx]
        model_display = get_ai_model_display_name(ai_model)

        self._review_box.set_visible(False)
        self._is_ai_running = True
        self._set_broom_button_state(running=True)
        self._record_btn.set_sensitive(False)
        self._refresh_custom_prompt_pills(False)

        self._inspector_reset_stream(f"{model_display} · Sentence {idx + 1}/{total}")
        self.set_status_transcribing(f"🧹 Sentence {idx + 1} of {total} ({model_display})…")

        profile = self._config.get("ai_broom_profile") or {}

        def _worker():
            def on_stage(stage: str) -> None:
                if stage == "generating":
                    GLib.idle_add(
                        self.set_status_transcribing,
                        f"🧹 Sentence {idx + 1} of {total}…",
                    )

            def on_input(sys_p: str, usr_m: str) -> None:
                GLib.idle_add(self._inspector_show_input, sys_p, usr_m)

            def on_token(delta: str) -> None:
                GLib.idle_add(self._inspector_append_token, delta)

            res = self._win._ai_engine.run_broom(
                text=seg.text,
                model_id=ai_model,
                profile=profile,
                is_retry=is_retry,
                wrapper_mode="broom",
                keep_warm_override=True,
                chunk_index=idx + 1,
                chunk_count=total,
                on_stage=on_stage,
                on_token=on_token,
                on_input=on_input,
            )
            GLib.idle_add(self._on_stepper_sentence_finished, idx, res)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_stepper_sentence_finished(self, idx: int, result: AIEngineResult) -> bool:
        self._is_ai_running = False
        self._set_broom_button_state(running=False)
        self._record_btn.set_sensitive(True)
        self.refresh_ui_state()
        self._win.refresh_ai_memory_status()
        self._inspector_show_final(result)

        if not self._stepper_active:
            return False

        v = result.verdict
        if v == AIVerdict.CANCELLED:
            self._finish_sentence_stepper(toast="AI stepper stopped (Stop AI).")
            return False
        if v in (AIVerdict.REJECTED_MEMORY, AIVerdict.REJECTED_CONTEXT):
            self._finish_sentence_stepper(
                toast=result.guardrail_notice
                or "Request blocked by Resource Guardrail — see Session Log."
            )
            return False

        if result.guardrail_notice:
            self._win.show_toast(result.guardrail_notice)

        prof = self._config.get("ai_broom_profile") or {}
        review_mode = prof.get("sentence_review_mode") or "auto"

        # Auto mode bypasses NO_CHANGES automatically without pausing
        if v == AIVerdict.NO_CHANGES and review_mode == "auto":
            self._run_stepper_sentence(idx + 1, is_retry=False)
            return False

        # Present Sentence X of Y stepper sub-view
        total = len(self._stepper_segments)
        self._review_mode = "stepper"
        self._review_original_text = result.original_text
        self._review_title_label.set_text(f"🧹 Sentence {idx + 1} of {total}")
        self._review_skip_btn.set_visible(True)
        self._review_orig_buf.set_text(result.original_text)

        if v == AIVerdict.ACCEPTED:
            self._review_proposed_text = result.final_text
            self._review_prop_buf.set_text(result.final_text)
            self._review_accept_btn.set_sensitive(True)
            self._review_meta_label.set_text(
                f"{result.similarity * 100:.0f}% match · load {result.load_time_sec:.1f}s · gen {result.gen_time_sec:.1f}s"
            )
        elif v == AIVerdict.NO_CHANGES:
            self._review_proposed_text = result.original_text
            self._review_prop_buf.set_text(result.original_text)
            self._review_accept_btn.set_sensitive(True)
            self._review_meta_label.set_text(
                f"No changes proposed · gen {result.gen_time_sec:.1f}s"
            )
        else:
            self._review_proposed_text = ""
            self._review_prop_buf.set_text(f"[{v}] {result.reason}")
            self._review_accept_btn.set_sensitive(False)
            self._review_meta_label.set_text(f"Safeguard: {v} — Skip or Retry")

        self.set_status_ready()
        self._review_box.set_visible(True)
        return False

    def _finish_sentence_stepper(self, toast: str | None = None) -> None:
        total = len(self._stepper_segments)
        accepted = self._stepper_accepted_count
        self._stepper_active = False
        self._review_box.set_visible(False)
        self.set_status_ready()

        # Enforce Cold Start / Keep Warm policy cleanly on background thread
        def _cleanup():
            self._win._ai_engine.finish_session()
            GLib.idle_add(self._win.refresh_ai_memory_status)

        threading.Thread(target=_cleanup, daemon=True).start()

        if toast:
            self._win.show_toast(toast)
        elif accepted > 0:
            self._win.show_toast(f"Broom complete: updated {accepted} of {total} sentence(s).")
        else:
            self._win.show_toast("Broom: No changes needed.")

    # ── Whole-Input Broom & Auto-Groom Pipeline ──────────────────────

    def _launch_whole_broom_pass(
        self,
        text: str,
        is_retry: bool = False,
        auto_apply: bool = False,
    ) -> None:
        if self._is_ai_running:
            return
        if not is_llama_cpp_available():
            self._win.show_error_dialog(
                "Local AI Runtime Missing",
                "llama-cpp-python is not installed. Re-run ./setup.sh to install the CPU wheel.",
            )
            return

        ai_model = self._config.get("ai_model") or ""
        if not ai_model or not self._win._transcriber.model_manager.is_ai_model_installed(
            ai_model
        ):
            self._win.show_toast("Select or download an AI model in Engines → AI Engines first.")
            return

        self._review_box.set_visible(False)
        self._is_ai_running = True
        self._set_broom_button_state(running=True)
        self._record_btn.set_sensitive(False)
        self._refresh_custom_prompt_pills(False)

        model_display = get_ai_model_display_name(ai_model)
        self._inspector_reset_stream(model_display)
        self.set_status_transcribing(f"⏳ Loading AI model ({model_display})…")

        self._win._ai_engine.configure_lifecycle(
            mode=self._config.get("ai_memory_lifecycle") or "cold_start",
            idle_timeout_sec=int(self._config.get("ai_idle_timeout_sec") or 300),
        )
        self._win._ai_engine.configure_guardrail(
            self._config.get("ai_resource_guardrail") or "smart"
        )
        profile = self._config.get("ai_broom_profile") or {}

        def _worker():
            def on_stage(stage: str) -> None:
                if stage == "generating":
                    GLib.idle_add(
                        self.set_status_transcribing, f"🧹 Cleaning with {model_display}…"
                    )

            def on_input(sys_p: str, usr_m: str) -> None:
                GLib.idle_add(self._inspector_show_input, sys_p, usr_m)

            def on_token(delta: str) -> None:
                GLib.idle_add(self._inspector_append_token, delta)

            if auto_apply:
                res = self._win._ai_engine.run_broom_auto(
                    text=text,
                    model_id=ai_model,
                    profile=profile,
                    on_stage=on_stage,
                    on_token=on_token,
                    on_input=on_input,
                )
            else:
                res = self._win._ai_engine.run_broom(
                    text=text,
                    model_id=ai_model,
                    profile=profile,
                    is_retry=is_retry,
                    wrapper_mode="broom",
                    on_stage=on_stage,
                    on_token=on_token,
                    on_input=on_input,
                )
            GLib.idle_add(self._on_whole_ai_finished, res, "whole", auto_apply)

        threading.Thread(target=_worker, daemon=True).start()

    # ── Custom Prompts Execution Pipeline ────────────────────────────

    def _on_custom_prompt_clicked(self, title: str, prompt_text: str) -> None:
        if self._is_ai_running:
            return
        if not self._is_ai_model_ready():
            self._win.show_toast("Select or download an AI model in Engines → AI Engines first.")
            return
        text = self.get_all_text().strip()
        if not text:
            self._win.show_toast("Type or dictate some text before running a Custom Prompt.")
            return
        self._active_custom_prompt = {"title": title, "prompt": prompt_text}
        self._launch_custom_prompt_pass(
            text=text,
            title=title,
            prompt_text=prompt_text,
            is_retry=False,
        )

    def _launch_custom_prompt_pass(
        self,
        text: str,
        title: str,
        prompt_text: str,
        is_retry: bool = False,
    ) -> None:
        if self._is_ai_running:
            return
        if not is_llama_cpp_available():
            self._win.show_error_dialog(
                "Local AI Runtime Missing",
                "llama-cpp-python is not installed. Re-run ./setup.sh to install the CPU wheel.",
            )
            return

        ai_model = self._config.get("ai_model") or ""
        if not ai_model or not self._win._transcriber.model_manager.is_ai_model_installed(
            ai_model
        ):
            self._win.show_toast("Select or download an AI model in Engines → AI Engines first.")
            return

        self._review_box.set_visible(False)
        self._is_ai_running = True
        self._set_broom_button_state(running=True)
        self._record_btn.set_sensitive(False)
        self._refresh_custom_prompt_pills(False)

        model_display = get_ai_model_display_name(ai_model)
        self._inspector_reset_stream(f"{model_display} · Prompt: {title}")
        self.set_status_transcribing(f"✨ Running '{title}' ({model_display})…")

        self._win._ai_engine.configure_lifecycle(
            mode=self._config.get("ai_memory_lifecycle") or "cold_start",
            idle_timeout_sec=int(self._config.get("ai_idle_timeout_sec") or 300),
        )
        self._win._ai_engine.configure_guardrail(
            self._config.get("ai_resource_guardrail") or "smart"
        )
        cp_profile = self._config.get("ai_custom_prompts_profile") or {}

        def _worker():
            def on_stage(stage: str) -> None:
                if stage == "generating":
                    GLib.idle_add(self.set_status_transcribing, f"✨ Running '{title}'…")

            def on_input(sys_p: str, usr_m: str) -> None:
                GLib.idle_add(self._inspector_show_input, sys_p, usr_m)

            def on_token(delta: str) -> None:
                GLib.idle_add(self._inspector_append_token, delta)

            res = self._win._ai_engine.run_custom_prompt(
                text=text,
                model_id=ai_model,
                prompt_text=prompt_text,
                profile=cp_profile,
                is_retry=is_retry,
                on_stage=on_stage,
                on_token=on_token,
                on_input=on_input,
            )
            GLib.idle_add(self._on_whole_ai_finished, res, "custom_prompt", False)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_whole_ai_finished(
        self,
        result: AIEngineResult,
        mode: str,
        auto_apply: bool,
    ) -> bool:
        self._is_ai_running = False
        self._set_broom_button_state(running=False)
        self._record_btn.set_sensitive(True)
        self.refresh_ui_state()
        self._win.refresh_ai_memory_status()
        self._inspector_show_final(result)

        v = result.verdict
        if v == AIVerdict.ACCEPTED:
            self.set_status_ready()
            if result.guardrail_notice and not auto_apply:
                self._win.show_toast(result.guardrail_notice)
            if auto_apply:
                self._push_undo_snapshot()
                self._text_buffer.set_text(result.final_text)
                self._win.show_toast(
                    result.guardrail_notice
                    or f"Auto-Groom applied ({result.similarity * 100:.0f}% match · {result.gen_time_sec:.1f}s)"
                )
            else:
                self._show_whole_review_subview(result, mode=mode)
        elif v == AIVerdict.NO_CHANGES:
            self.set_status_ready()
            self._win.show_toast(result.guardrail_notice or "No changes needed.")
            if mode == "custom_prompt":
                self.reset_to_voice_tab()
        elif v == AIVerdict.CANCELLED:
            self.set_status_ready()
            self._win.show_toast("AI pass stopped.")
        elif v == AIVerdict.REJECTED_MEMORY:
            self.set_status_error("Blocked by Resource Guardrail — see Session Log")
            self._win.show_toast(
                result.guardrail_notice
                or "Rejected due to limited RAM — check Session Log for details."
            )
        elif v == AIVerdict.REJECTED_CONTEXT:
            self.set_status_error("Blocked by Context Guardrail — see Session Log")
            self._win.show_toast(
                result.guardrail_notice
                or "Rejected: payload exceeds context window — check Session Log."
            )
        elif v == AIVerdict.LOOP_ABORTED:
            self.set_status_error("Loop aborted — original text kept")
            self._win.show_toast("Safeguard: Aborted repetition loop (LOOP_ABORTED).")
        elif v == AIVerdict.REJECTED_SIMILARITY:
            self.set_status_error("Rejected drift — original text kept")
            self._win.show_toast(
                f"Safeguard: Rejected low similarity ({result.similarity * 100:.0f}%)."
            )
        elif v == AIVerdict.TRUNCATED_IN_THINKING:
            self.set_status_error("Truncated in thinking — original kept")
            self._win.show_toast(
                "Safeguard: Output truncated inside <think> block (increase Context Window)."
            )
        elif v == AIVerdict.TIMEOUT:
            self.set_status_error("AI generation timed out")
            self._win.show_toast("AI generation timed out — original text kept.")
        elif v == AIVerdict.EMPTY_OUTPUT:
            self.set_status_error("AI returned empty output")
            self._win.show_toast("Safeguard: Model returned empty output — original text kept.")
        else:
            self.set_status_error("AI pass failed")
            self._win.show_error_dialog("AI Cleaning Error", result.reason or "Unknown AI error.")

        return False

    def _on_broom_finished(self, result: AIEngineResult, auto_apply: bool) -> bool:
        """Compatibility wrapper used by existing Phase 2 tests and whole-input Broom."""
        return self._on_whole_ai_finished(result, mode="whole", auto_apply=auto_apply)

    def _show_whole_review_subview(self, result: AIEngineResult, mode: str) -> None:
        self._review_mode = mode
        self._review_original_text = result.original_text
        self._review_proposed_text = result.final_text
        self._review_skip_btn.set_visible(False)
        self._review_accept_btn.set_sensitive(True)

        if mode == "custom_prompt" and self._active_custom_prompt:
            self._review_title_label.set_text(
                f"✨ Review: {self._active_custom_prompt.get('title', 'Custom Prompt')}"
            )
        else:
            self._review_title_label.set_text("🧹 Review Proposed Changes")

        self._review_orig_buf.set_text(result.original_text)
        self._review_prop_buf.set_text(result.final_text)
        self._review_meta_label.set_text(
            f"{result.similarity * 100:.0f}% match · load {result.load_time_sec:.1f}s · gen {result.gen_time_sec:.1f}s"
        )
        self._review_box.set_visible(True)

    # ── Review / Stepper Button Handlers ─────────────────────────────

    def _on_review_cancel(self, _btn: Gtk.Button) -> None:
        if self._review_mode == "stepper" and self._stepper_active:
            self._finish_sentence_stepper(toast="Broom stepper cancelled.")
            return
        self._review_box.set_visible(False)
        if self._review_mode == "custom_prompt":
            self.reset_to_voice_tab()

    def _on_review_skip(self, _btn: Gtk.Button) -> None:
        if self._review_mode == "stepper" and self._stepper_active:
            self._run_stepper_sentence(self._stepper_index + 1, is_retry=False)

    def _on_review_retry(self, _btn: Gtk.Button) -> None:
        if self._review_mode == "stepper" and self._stepper_active:
            self._run_stepper_sentence(self._stepper_index, is_retry=True)
            return

        original = self._review_original_text or self.get_all_text().strip()
        if not original:
            return

        if self._review_mode == "custom_prompt" and self._active_custom_prompt:
            self._launch_custom_prompt_pass(
                text=original,
                title=self._active_custom_prompt["title"],
                prompt_text=self._active_custom_prompt["prompt"],
                is_retry=True,
            )
        else:
            self._launch_whole_broom_pass(text=original, is_retry=True, auto_apply=False)

    def _on_review_accept(self, _btn: Gtk.Button) -> None:
        if self._review_mode == "stepper" and self._stepper_active:
            if self._review_proposed_text:
                if not self._stepper_undo_pushed:
                    self._push_undo_snapshot(self._stepper_original_full_text)
                    self._stepper_undo_pushed = True
                self._stepper_replacements[self._stepper_index] = self._review_proposed_text
                if self._review_proposed_text != self._review_original_text:
                    self._stepper_accepted_count += 1
                updated_full = reconstruct_text(
                    self._stepper_original_full_text,
                    self._stepper_segments,
                    self._stepper_replacements,
                )
                self._text_buffer.set_text(updated_full)
            self._run_stepper_sentence(self._stepper_index + 1, is_retry=False)
            return

        self._review_box.set_visible(False)
        if self._review_proposed_text:
            self._push_undo_snapshot()
            self._text_buffer.set_text(self._review_proposed_text)
            if self._review_mode == "custom_prompt":
                title = (self._active_custom_prompt or {}).get("title", "Custom Prompt")
                self._win.show_toast(f"Applied '{title}'")
            else:
                self._win.show_toast("Applied Broom changes")
        if self._review_mode == "custom_prompt":
            self.reset_to_voice_tab()

    def _maybe_auto_groom_test_field(self) -> None:
        """Trigger hands-free Auto-Groom in Test Field when enabled & ready."""
        if not self._config.get("ai_auto_groom"):
            return
        if not self._is_ai_model_ready() or not is_llama_cpp_available():
            return
        full_text = self.get_all_text()
        if full_text.strip():
            self._launch_whole_broom_pass(text=full_text, is_retry=False, auto_apply=True)

    # ── Recording & Live Streaming Pipeline ──────────────────────────

    def _on_record_clicked(self, _btn: Gtk.Button) -> None:
        if self._is_loading_model or self._win._is_transcribing or self._is_ai_running:
            return
        if self._win._is_recording:
            self._stop_recording()
        else:
            self._start_recording()

    def _start_recording(self) -> None:
        self._win.pause_mic_test()
        if self._stepper_active:
            self._finish_sentence_stepper(toast="Broom stepper cancelled.")
        self._review_box.set_visible(False)

        model_id = resolve_speech_model_id(self._config.get("model"))
        spec = get_speech_model_spec(model_id)
        if hasattr(self._win, "_engines_tab") and self._win._engines_tab.is_speech_download_active(
            model_id
        ):
            self._win.show_toast(
                f"{spec.name} is already downloading in Engines — wait a moment for it to finish."
            )
            return

        dictation_mode = self._config.get("dictation_mode") or "live_streaming"

        self._win._transcriber.configure_lifecycle(
            mode=self._config.get("speech_memory_lifecycle") or "cold_start",
            idle_timeout_sec=int(self._config.get("speech_idle_timeout_sec") or 300),
        )

        self._is_loading_model = True
        self._set_record_button_state("loading")
        self.set_status_loading_model(spec.name)

        thread = threading.Thread(
            target=self._preload_and_start_worker,
            args=(model_id, dictation_mode),
            daemon=True,
        )
        thread.start()

    def _preload_and_start_worker(self, model_id: str, dictation_mode: str) -> None:
        language = self._config.get("language")
        lang_arg = language if language != "auto" else None

        last_emit = [0.0]
        last_phase = [""]

        def on_dl(current: int, total: int, phase: str) -> None:
            now = time.monotonic()
            phase_changed = phase != last_phase[0]
            done = total > 0 and current >= total
            if phase_changed or done or (now - last_emit[0]) >= 0.1:
                last_emit[0] = now
                last_phase[0] = phase
                GLib.idle_add(self._update_download_progress, current, total, phase)

        try:
            if dictation_mode == "live_streaming":
                session = self._win._transcriber.create_streaming_session(
                    model_name=model_id,
                    language=lang_arg,
                    download_callback=on_dl,
                )
            else:
                self._win._transcriber.preload(
                    model_name=model_id,
                    language=lang_arg,
                    download_callback=on_dl,
                )
                session = None

            GLib.idle_add(self._begin_audio_capture, session, dictation_mode)

        except MemoryError as exc:
            GLib.idle_add(self._on_preload_error, str(exc))
        except Exception as exc:
            logger.error("Failed to load speech model: %s", exc)
            GLib.idle_add(
                self._on_preload_error,
                f"Could not load speech model: {exc}",
            )

    def _on_preload_error(self, message: str) -> bool:
        self._is_loading_model = False
        self._hide_download_progress()
        self._set_record_button_state("idle")
        self.set_status_error("Model load failed")
        self.refresh_ui_state()
        self._win.show_error_dialog("Speech Model Error", message)
        return False

    def _begin_audio_capture(
        self,
        session: StreamingSession | None,
        dictation_mode: str,
    ) -> bool:
        self._is_loading_model = False
        self._hide_download_progress()
        self.refresh_ui_state()
        self._win.refresh_all_views()

        self._push_undo_snapshot()
        self._streaming_session = session

        self._clear_live_marks()
        if dictation_mode == "live_streaming" and session is not None:
            insert_iter = self._text_buffer.get_iter_at_mark(self._text_buffer.get_insert())
            if self._text_buffer.get_char_count() > 0:
                if not self._config.get("paragraph_mode"):
                    self._text_buffer.insert(insert_iter, "\n\n")
            insert_iter = self._text_buffer.get_iter_at_mark(self._text_buffer.get_insert())
            self._live_start_mark = self._text_buffer.create_mark(
                "live-start", insert_iter, left_gravity=True
            )
            self._live_end_mark = self._text_buffer.create_mark(
                "live-end", insert_iter, left_gravity=False
            )

        level_cb = None
        if self._config.get("auto_stop_silence"):
            detector = SilenceDetector(
                silence_duration_sec=float(self._config.get("silence_duration_sec") or 2.0),
                rms_threshold=float(self._config.get("silence_rms_threshold") or 0.015),
                on_silence_timeout=lambda: GLib.idle_add(self._on_auto_silence_stop),
            )
            self._silence_detector = detector
            level_cb = detector.process_chunk
        else:
            self._silence_detector = None

        chunk_cb = None
        if dictation_mode == "live_streaming" and session is not None:
            self._chunk_queue = queue.Queue()
            self._preview_stop_event = threading.Event()
            q = self._chunk_queue

            def _on_chunk(mono):
                try:
                    q.put_nowait(mono)
                except Exception:
                    pass

            chunk_cb = _on_chunk
            worker = threading.Thread(
                target=self._live_preview_worker,
                args=(session, q, self._preview_stop_event),
                daemon=True,
            )
            worker.start()

        try:
            mic = self._config.get("microphone")
            self._win._recorder.start(
                device=mic,
                sample_rate=16_000,
                chunk_callback=chunk_cb,
                level_callback=level_cb,
            )
            self._win._is_recording = True
            self._set_record_button_state("recording")
            self.set_status_recording(live=(dictation_mode == "live_streaming"))
            logger.info("Test Field recording started (mode=%s, mic=%s).", dictation_mode, mic)
        except Exception as exc:
            logger.error("Failed to start recording: %s", exc)
            if self._preview_stop_event:
                self._preview_stop_event.set()
            if session is not None:
                session.abort()
                self._streaming_session = None
            self._clear_live_marks()
            self._set_record_button_state("idle")
            self.set_status_error("Recording failed")
            self._win.show_error_dialog(
                "Recording Failed",
                (
                    "No microphone found. Please connect a microphone and try again."
                    if "no" in str(exc).lower() or "device" in str(exc).lower()
                    else f"Could not start recording: {exc}"
                ),
            )
        return False

    def _live_preview_worker(
        self,
        session: StreamingSession,
        chunk_q: queue.Queue,
        stop_event: threading.Event,
    ) -> None:
        last_offline_decode = 0.0
        has_new_audio = False

        while not stop_event.is_set():
            try:
                chunk = chunk_q.get(timeout=0.1)
                partial = session.feed_chunk(chunk, sample_rate=16_000)
                has_new_audio = True
                if partial is not None:
                    GLib.idle_add(self._update_live_preview_text, partial)
            except queue.Empty:
                pass

            if not session.is_true_streaming and has_new_audio:
                now = time.monotonic()
                if now - last_offline_decode >= 0.9:
                    last_offline_decode = now
                    has_new_audio = False
                    partial = session.decode_preview()
                    if partial:
                        GLib.idle_add(self._update_live_preview_text, partial)

        while True:
            try:
                chunk = chunk_q.get_nowait()
                session.feed_chunk(chunk, sample_rate=16_000)
            except queue.Empty:
                break

    def _update_live_preview_text(self, partial_text: str) -> bool:
        if not self._win._is_recording or not self._live_start_mark or not self._live_end_mark:
            return False
        start_iter = self._text_buffer.get_iter_at_mark(self._live_start_mark)
        end_iter = self._text_buffer.get_iter_at_mark(self._live_end_mark)
        self._text_buffer.delete(start_iter, end_iter)

        insert_iter = self._text_buffer.get_iter_at_mark(self._live_start_mark)
        self._text_buffer.insert_with_tags_by_name(insert_iter, partial_text, "live-preview")
        self._text_view.scroll_to_iter(insert_iter, 0.0, False, 0.0, 0.0)
        return False

    def _on_auto_silence_stop(self) -> bool:
        if self._win._is_recording and not self._win._is_transcribing:
            logger.info("Auto-stopping Test Field recording after silence timeout.")
            self._win.show_toast("Auto-stopped on silence")
            self._stop_recording()
        return False

    def _stop_recording(self) -> None:
        self._win._is_recording = False
        self._silence_detector = None
        if self._preview_stop_event:
            self._preview_stop_event.set()

        session = self._streaming_session
        self._streaming_session = None

        try:
            audio_path = self._win._recorder.stop()
            self._win._is_transcribing = True
            self._set_record_button_state("finalizing")
            self.set_status_transcribing()

            thread = threading.Thread(
                target=self._finalize_transcription_worker,
                args=(audio_path, session),
                daemon=True,
            )
            thread.start()
        except Exception as exc:
            logger.error("Failed to stop recording: %s", exc)
            if session is not None:
                session.abort()
            self._clear_live_marks()
            self._win._recorder.cleanup()
            self._set_record_button_state("idle")
            self.set_status_error("Recording failed")
            self._win.show_error_dialog(
                "Recording Error",
                "No audio was captured or saving failed. Please try again.",
            )

    def _finalize_transcription_worker(
        self,
        audio_path: str,
        session: StreamingSession | None,
    ) -> None:
        try:
            punctuation = bool(self._config.get("punctuation", True))
            catchwords_mode = bool(self._config.get("catchwords_mode", False))
            catchwords = self._config.get("catchwords")

            if session is not None:
                if self._chunk_queue is not None:
                    while True:
                        try:
                            chunk = self._chunk_queue.get_nowait()
                            session.feed_chunk(chunk, sample_rate=16_000)
                        except queue.Empty:
                            break
                result = session.finish(
                    punctuation=punctuation,
                    catchwords_mode=catchwords_mode,
                    catchwords=catchwords,
                )
                GLib.idle_add(self._on_streaming_finalized, result)
            else:
                model_id = resolve_speech_model_id(self._config.get("model"))
                language = self._config.get("language")
                result = self._win._transcriber.transcribe(
                    audio_path=audio_path,
                    model_name=model_id,
                    language=language if language != "auto" else None,
                    punctuation=punctuation,
                    catchwords_mode=catchwords_mode,
                    catchwords=catchwords,
                )
                GLib.idle_add(self._on_batch_transcription_complete, result)

        except MemoryError as exc:
            GLib.idle_add(self._on_transcription_error, str(exc))
        except Exception as exc:
            logger.error("Transcription error: %s", exc)
            GLib.idle_add(
                self._on_transcription_error,
                f"Transcription failed: {exc}",
            )
        finally:
            self._chunk_queue = None
            self._win._recorder.cleanup()
            GLib.idle_add(self._win.refresh_memory_status)

    def _on_streaming_finalized(self, result: TranscriptionResult) -> bool:
        self._win._is_transcribing = False
        self._set_record_button_state("idle")

        final_text = result.text.strip()
        if self._live_start_mark and self._live_end_mark:
            start_iter = self._text_buffer.get_iter_at_mark(self._live_start_mark)
            end_iter = self._text_buffer.get_iter_at_mark(self._live_end_mark)
            self._text_buffer.delete(start_iter, end_iter)

            if final_text:
                insert_iter = self._text_buffer.get_iter_at_mark(self._live_start_mark)
                suffix = " " if self._config.get("paragraph_mode") else ""
                self._text_buffer.insert(insert_iter, final_text + suffix)
                self._text_view.scroll_to_iter(insert_iter, 0.0, False, 0.0, 0.0)
            self._clear_live_marks()
        elif final_text:
            self._win.append_transcription_text(final_text, mode="Panel Mode")

        spec = get_speech_model_spec(resolve_speech_model_id(self._config.get("model")))
        self.log_stt_event(
            source="Panel STT",
            model_name=spec.name,
            text=final_text,
            duration_sec=result.duration,
            catchwords_used=bool(self._config.get("catchwords_mode", False)),
            delivery="Live Preview → Test Field" if final_text else "No speech detected",
        )

        if not final_text:
            self.set_status_error("No speech detected")
            self._win.show_toast("No speech detected — try speaking closer to the mic.")
            return False

        self._last_transcribed_text = final_text
        self.set_status_ready()
        self._win.save_transcription_history(final_text, mode="Panel Mode")
        self._maybe_auto_groom_test_field()
        return False

    def _on_batch_transcription_complete(self, result: TranscriptionResult) -> bool:
        self._win._is_transcribing = False
        self._set_record_button_state("idle")

        final_text = result.text.strip()
        spec = get_speech_model_spec(resolve_speech_model_id(self._config.get("model")))
        self.log_stt_event(
            source="Panel STT",
            model_name=spec.name,
            text=final_text,
            duration_sec=result.duration,
            catchwords_used=bool(self._config.get("catchwords_mode", False)),
            delivery="Test Field" if final_text else "No speech detected",
        )

        if not final_text:
            self.set_status_error("No speech detected")
            self._win.show_toast("No speech detected — try speaking closer to the mic.")
            return False

        self._last_transcribed_text = final_text
        insert_iter = self._text_buffer.get_iter_at_mark(self._text_buffer.get_insert())
        if self._text_buffer.get_char_count() > 0:
            if not self._config.get("paragraph_mode"):
                self._text_buffer.insert(insert_iter, "\n\n")

        insert_iter = self._text_buffer.get_iter_at_mark(self._text_buffer.get_insert())
        suffix = " " if self._config.get("paragraph_mode") else ""
        self._text_buffer.insert(insert_iter, final_text + suffix)
        self._text_view.scroll_to_iter(insert_iter, 0.0, False, 0.0, 0.0)

        self.set_status_ready()
        self._win.save_transcription_history(final_text, mode="Panel Mode")
        self._maybe_auto_groom_test_field()
        return False

    def _on_transcription_error(self, message: str) -> bool:
        self._win._is_transcribing = False
        self._clear_live_marks()
        self._set_record_button_state("idle")
        self.set_status_error("Transcription failed — ready to retry")
        self._win.show_error_dialog("Transcription Error", message)
        return False

    def _clear_live_marks(self) -> None:
        if self._live_start_mark is not None:
            self._text_buffer.delete_mark(self._live_start_mark)
            self._live_start_mark = None
        if self._live_end_mark is not None:
            self._text_buffer.delete_mark(self._live_end_mark)
            self._live_end_mark = None

    # ── Toolbar Actions ──────────────────────────────────────────────

    def _on_undo_clicked(self, _btn: Gtk.Button) -> None:
        if not self._undo_stack:
            return
        if self._stepper_active:
            self._finish_sentence_stepper(toast="Broom stepper cancelled.")
        previous = self._undo_stack.pop()
        self._review_box.set_visible(False)
        self._text_buffer.set_text(previous)
        self._undo_btn.set_sensitive(bool(self._undo_stack))
        self._win.show_toast("Restored previous text")

    def _on_copy_clicked(self, _btn: Gtk.Button) -> None:
        text = self.get_all_text()
        if not text.strip():
            return
        clipboard = Gdk.Display.get_default().get_clipboard()
        clipboard.set(text)
        logger.info("Text copied to clipboard.")
        self._copy_label.set_text("Copied!")
        self._copy_btn.add_css_class("copy-success")
        GLib.timeout_add(1500, self._reset_copy_button)

    def _reset_copy_button(self) -> bool:
        self._copy_label.set_text("Copy")
        self._copy_btn.remove_css_class("copy-success")
        return False

    def _on_paste_clipboard_clicked(self, _btn: Gtk.Button) -> None:
        if self._is_ai_running:
            return
        clipboard = Gdk.Display.get_default().get_clipboard()
        clipboard.read_text_async(None, self._on_clipboard_read_done)

    def _on_clipboard_read_done(self, clipboard: Gdk.Clipboard, result) -> None:
        try:
            text = clipboard.read_text_finish(result)
            if text and text.strip():
                self._push_undo_snapshot()
                self._text_buffer.set_text(text)
                if self._is_ai_model_ready() and is_llama_cpp_available():
                    self._start_broom_from_scope(text)
                else:
                    self._win.show_toast("Pasted clipboard text into Test Field")
            else:
                self._win.show_toast("Clipboard is empty")
        except Exception as exc:
            logger.debug("Clipboard read failed: %s", exc)

    def _on_clear_clicked(self, _btn: Gtk.Button) -> None:
        if not self.get_all_text().strip():
            return
        dialog = Adw.AlertDialog.new(
            "Clear All Text?",
            "Clear all text in the Test Field? (You can still click Undo right after.)",
        )
        dialog.add_response("cancel", "Cancel")
        dialog.add_response("clear", "Clear All")
        dialog.set_response_appearance("clear", Adw.ResponseAppearance.DESTRUCTIVE)
        dialog.set_default_response("cancel")
        dialog.set_close_response("cancel")
        dialog.connect("response", self._on_clear_response)
        dialog.present(self._win)

    def _on_clear_response(self, _dialog: Adw.AlertDialog, response: str) -> None:
        if response == "clear":
            if self._stepper_active:
                self._finish_sentence_stepper(toast="Broom stepper cancelled.")
            self._review_box.set_visible(False)
            self._push_undo_snapshot()
            self._text_buffer.set_text("")
            logger.info("Text editor cleared by user.")

    def _on_copy_inspector_clicked(self, _btn: Gtk.Button) -> None:
        start = self._inspector_buffer.get_start_iter()
        end = self._inspector_buffer.get_end_iter()
        text = self._inspector_buffer.get_text(start, end, True)
        Gdk.Display.get_default().get_clipboard().set(text)
        self._copy_insp_btn.set_label("Copied!")
        GLib.timeout_add(1500, lambda: self._copy_insp_btn.set_label("Copy") or False)
        self._win.show_toast("Copied Session Log")
