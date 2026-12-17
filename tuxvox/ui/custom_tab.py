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

"""Custom tab (50/50 Catchwords | Custom Prompts) for TuxVox."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, GLib, Gtk

from tuxvox.ui.widgets import SegmentedTabs

if TYPE_CHECKING:
    from tuxvox.app_window import AppWindow

CUSTOM_PROMPT_TITLE_MAX_LEN = 24


class CustomTab(Gtk.Box):
    """Tab 4: Custom — 50% Catchwords | 50% Custom Prompts."""

    def __init__(self, app_window: AppWindow) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self._win = app_window
        self._config = app_window._config
        self._cw_rows: list[Adw.ActionRow] = []
        self._prompt_rows: list[Adw.ActionRow] = []

        self._tabs = SegmentedTabs()
        self._cw_page = self._build_catchwords_page()
        self._prompts_page = self._build_custom_prompts_page()

        self._tabs.add_tab("catchwords", "Catchwords", self._cw_page)
        self._tabs.add_tab("prompts", "Custom Prompts", self._prompts_page)
        self.append(self._tabs)

        self.refresh_ui_state()

    def set_subtab(self, name: str) -> None:
        self._tabs.set_active_tab(name)

    # ── Left 50%: Catchwords ─────────────────────────────────────────

    def _build_catchwords_page(self) -> Gtk.Widget:
        page = Adw.PreferencesPage()

        cw_active = bool(self._config.get("catchwords_mode"))
        toggle_group = Adw.PreferencesGroup(
            title="Custom Catchwords",
            description=(
                "Swap spoken trigger phrases with custom punctuation or text macros "
                "(case-insensitive). Works in both Test Field and Inline Mode."
            ),
        )
        self._cw_switch = Adw.SwitchRow(
            title="Enable Custom Catchwords",
            subtitle=(
                "Runs right after transcription (even when Include Punctuation is OFF, "
                "preserving contractions and hyphenated words)."
            ),
        )
        self._cw_switch.set_active(cw_active)
        self._cw_switch.connect("notify::active", self._on_catchwords_toggled)
        toggle_group.add(self._cw_switch)
        page.add(toggle_group)

        self._cw_group = Adw.PreferencesGroup(title="Your Catchwords (A–Z)")
        page.add(self._cw_group)

        add_btn = Gtk.Button(label="Add New Catchword")
        add_btn.add_css_class("suggested-action")
        add_btn.set_halign(Gtk.Align.CENTER)
        add_btn.set_margin_top(8)
        add_btn.connect("clicked", lambda *_: self._open_catchword_dialog(-1))

        self._cw_btn_group = Adw.PreferencesGroup()
        self._cw_btn_group.add(add_btn)
        page.add(self._cw_btn_group)

        self._refresh_catchwords_list()
        self._update_catchwords_sensitivity(cw_active)
        return page

    def _update_catchwords_sensitivity(self, active: bool) -> None:
        opacity = 1.0 if active else 0.5
        self._cw_group.set_sensitive(active)
        self._cw_group.set_opacity(opacity)
        self._cw_btn_group.set_sensitive(active)
        self._cw_btn_group.set_opacity(opacity)

    def _refresh_catchwords_list(self) -> None:
        for row in self._cw_rows:
            self._cw_group.remove(row)
        self._cw_rows.clear()

        catchwords = list(self._config.get("catchwords") or [])
        catchwords.sort(key=lambda x: x.get("phrase", "").lower())
        self._config.set("catchwords", catchwords)

        for i, cw in enumerate(catchwords):
            phrase = GLib.markup_escape_text(cw.get("phrase", ""))
            replacement = GLib.markup_escape_text(cw.get("replacement", ""))
            row = Adw.ActionRow(title=phrase, subtitle=f"→  {replacement}")

            check = Gtk.CheckButton()
            check.set_active(cw.get("enabled", True))
            check.set_valign(Gtk.Align.CENTER)
            check.connect("toggled", self._on_catchword_toggled, i)
            row.add_prefix(check)

            btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            btn_box.set_valign(Gtk.Align.CENTER)

            edit_btn = Gtk.Button(icon_name="document-edit-symbolic", valign=Gtk.Align.CENTER)
            edit_btn.add_css_class("flat")
            edit_btn.connect("clicked", self._on_catchword_edit_clicked, i)
            btn_box.append(edit_btn)

            del_btn = Gtk.Button(icon_name="user-trash-symbolic", valign=Gtk.Align.CENTER)
            del_btn.add_css_class("destructive-action")
            del_btn.connect("clicked", self._on_catchword_delete_clicked, i)
            btn_box.append(del_btn)

            row.add_suffix(btn_box)
            self._cw_group.add(row)
            self._cw_rows.append(row)

    def _on_catchwords_toggled(self, switch: Adw.SwitchRow, _pspec) -> None:
        active = switch.get_active()
        self._config.set("catchwords_mode", active)
        self._update_catchwords_sensitivity(active)

    def _on_catchword_toggled(self, check: Gtk.CheckButton, idx: int) -> None:
        catchwords = list(self._config.get("catchwords") or [])
        if 0 <= idx < len(catchwords):
            catchwords[idx]["enabled"] = check.get_active()
            self._config.set("catchwords", catchwords)

    def _on_catchword_edit_clicked(self, _btn: Gtk.Button, idx: int) -> None:
        self._open_catchword_dialog(idx)

    def _on_catchword_delete_clicked(self, _btn: Gtk.Button, idx: int) -> None:
        catchwords = list(self._config.get("catchwords") or [])
        if 0 <= idx < len(catchwords):
            catchwords.pop(idx)
            self._config.set("catchwords", catchwords)
            self._refresh_catchwords_list()

    def _open_catchword_dialog(self, edit_idx: int) -> None:
        catchwords = list(self._config.get("catchwords") or [])
        is_edit = 0 <= edit_idx < len(catchwords)

        win = Gtk.Window(
            title="Edit Catchword" if is_edit else "Add Catchword",
            transient_for=self._win,
            modal=True,
        )
        win.set_default_size(340, -1)

        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        vbox.set_margin_start(16)
        vbox.set_margin_end(16)
        vbox.set_margin_top(16)
        vbox.set_margin_bottom(16)

        phrase_entry = Gtk.Entry(placeholder_text="Spoken phrase (e.g. exclamation point)")
        replacement_entry = Gtk.Entry(placeholder_text="Replacement (e.g. !)")

        if is_edit:
            phrase_entry.set_text(catchwords[edit_idx].get("phrase", ""))
            replacement_entry.set_text(catchwords[edit_idx].get("replacement", ""))

        vbox.append(Gtk.Label(label="Spoken Phrase:", xalign=0.0))
        vbox.append(phrase_entry)
        vbox.append(Gtk.Label(label="Replacement:", xalign=0.0))
        vbox.append(replacement_entry)

        hbox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hbox.set_halign(Gtk.Align.END)
        cancel_btn = Gtk.Button(label="Cancel")
        save_btn = Gtk.Button(label="Save")
        save_btn.add_css_class("suggested-action")
        hbox.append(cancel_btn)
        hbox.append(save_btn)
        vbox.append(hbox)
        win.set_child(vbox)

        def on_save(*_args):
            p = phrase_entry.get_text().strip()
            r = replacement_entry.get_text().strip()
            if p and r:
                cw = list(self._config.get("catchwords") or [])
                if is_edit:
                    cw[edit_idx]["phrase"] = p
                    cw[edit_idx]["replacement"] = r
                else:
                    cw.append({"phrase": p, "replacement": r, "enabled": True})
                self._config.set("catchwords", cw)
                self._refresh_catchwords_list()
            win.destroy()

        cancel_btn.connect("clicked", lambda *_: win.destroy())
        save_btn.connect("clicked", on_save)
        win.present()

    # ── Right 50%: Custom Prompts (Full Alphabetical CRUD Manager) ───

    def _build_custom_prompts_page(self) -> Gtk.Widget:
        self._prompts_stack = Gtk.Stack()
        self._prompts_stack.set_vexpand(True)

        # Gate page when Local AI is OFF
        gate = Adw.StatusPage(
            icon_name="applications-science-symbolic",
            title="Custom Prompts Require Local AI",
            description=(
                "Enable Local AI Cleaning (Experimental) in Settings → AI Settings "
                "to create and run custom local AI text prompts."
            ),
        )
        open_btn = Gtk.Button(label="Open AI Settings")
        open_btn.add_css_class("pill")
        open_btn.add_css_class("suggested-action")
        open_btn.set_halign(Gtk.Align.CENTER)
        open_btn.connect("clicked", lambda *_: self._win.switch_to_tab("settings", "ai"))
        gate.set_child(open_btn)
        self._prompts_stack.add_named(gate, "gate")

        # Full CRUD manager when Local AI is ON
        page = Adw.PreferencesPage()

        # Dynamic helper tip referencing Strip Commentary
        tip_group = Adw.PreferencesGroup(
            title="Custom Prompts",
            description=(
                "Create reusable local AI prompts (e.g. Emojify, Formalize, Bullet Points) "
                "available directly inside Test Field."
            ),
        )
        self._strip_tip_row = Adw.ActionRow(title="Prompting Tip")
        settings_btn = Gtk.Button(label="AI Settings", valign=Gtk.Align.CENTER)
        settings_btn.add_css_class("flat")
        settings_btn.connect("clicked", lambda *_: self._win.switch_to_tab("settings", "ai"))
        self._strip_tip_row.add_suffix(settings_btn)
        tip_group.add(self._strip_tip_row)
        page.add(tip_group)

        # Alphabetical Custom Prompts list
        self._prompts_group = Adw.PreferencesGroup(title="Your Custom Prompts (A–Z)")
        page.add(self._prompts_group)

        # Add button
        add_prompt_btn = Gtk.Button(label="Add New Custom Prompt")
        add_prompt_btn.add_css_class("suggested-action")
        add_prompt_btn.set_halign(Gtk.Align.CENTER)
        add_prompt_btn.set_margin_top(8)
        add_prompt_btn.connect("clicked", lambda *_: self._open_custom_prompt_dialog(-1))

        add_group = Adw.PreferencesGroup()
        add_group.add(add_prompt_btn)
        page.add(add_group)

        self._prompts_stack.add_named(page, "manager")
        return self._prompts_stack

    def _refresh_custom_prompts_list(self) -> None:
        for row in self._prompt_rows:
            self._prompts_group.remove(row)
        self._prompt_rows.clear()

        prompts = list(self._config.get("custom_prompts") or [])
        prompts.sort(key=lambda x: x.get("title", "").lower())

        # Persist sorted order cleanly without unnecessary disk churn if unchanged
        if prompts != (self._config.get("custom_prompts") or []):
            self._config.set("custom_prompts", prompts)

        if not prompts:
            empty_row = Adw.ActionRow(
                title="No Custom Prompts Yet",
                subtitle="Click Add New Custom Prompt below to create one.",
            )
            empty_row.set_sensitive(False)
            self._prompts_group.add(empty_row)
            self._prompt_rows.append(empty_row)
            return

        for i, item in enumerate(prompts):
            title = GLib.markup_escape_text(item.get("title", ""))
            prompt_body = GLib.markup_escape_text(item.get("prompt", ""))
            row = Adw.ActionRow(title=title, subtitle=prompt_body)
            row.set_subtitle_lines(3)

            btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
            btn_box.set_valign(Gtk.Align.CENTER)

            edit_btn = Gtk.Button(
                icon_name="document-edit-symbolic",
                valign=Gtk.Align.CENTER,
                tooltip_text="Edit custom prompt",
            )
            edit_btn.add_css_class("flat")
            edit_btn.connect("clicked", self._on_prompt_edit_clicked, i)
            btn_box.append(edit_btn)

            del_btn = Gtk.Button(
                icon_name="user-trash-symbolic",
                valign=Gtk.Align.CENTER,
                tooltip_text="Delete custom prompt",
            )
            del_btn.add_css_class("destructive-action")
            del_btn.connect("clicked", self._on_prompt_delete_clicked, i)
            btn_box.append(del_btn)

            row.add_suffix(btn_box)
            self._prompts_group.add(row)
            self._prompt_rows.append(row)

    def _on_prompt_edit_clicked(self, _btn: Gtk.Button, idx: int) -> None:
        self._open_custom_prompt_dialog(idx)

    def _on_prompt_delete_clicked(self, _btn: Gtk.Button, idx: int) -> None:
        prompts = list(self._config.get("custom_prompts") or [])
        if 0 <= idx < len(prompts):
            removed = prompts.pop(idx)
            self._config.set("custom_prompts", prompts)
            self._refresh_custom_prompts_list()
            self._win.refresh_all_views()
            self._win.show_toast(f"Deleted prompt: {removed.get('title', '')}")

    def _open_custom_prompt_dialog(self, edit_idx: int) -> None:
        prompts = list(self._config.get("custom_prompts") or [])
        is_edit = 0 <= edit_idx < len(prompts)

        win = Gtk.Window(
            title="Edit Custom Prompt" if is_edit else "Add Custom Prompt",
            transient_for=self._win,
            modal=True,
        )
        win.set_default_size(420, 320)

        vbox = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        vbox.set_margin_start(16)
        vbox.set_margin_end(16)
        vbox.set_margin_top(16)
        vbox.set_margin_bottom(16)

        # Title row with live 24-character counter
        title_hdr = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        title_lbl = Gtk.Label(label="Title:", xalign=0.0)
        title_lbl.set_hexpand(True)
        counter_lbl = Gtk.Label(label=f"0 / {CUSTOM_PROMPT_TITLE_MAX_LEN}")
        counter_lbl.add_css_class("caption")
        counter_lbl.add_css_class("dim-label")
        title_hdr.append(title_lbl)
        title_hdr.append(counter_lbl)
        vbox.append(title_hdr)

        title_entry = Gtk.Entry(placeholder_text="Short title (e.g. Emojify, Formalize)")
        title_entry.set_max_length(CUSTOM_PROMPT_TITLE_MAX_LEN)

        def _update_counter(_entry: Gtk.Entry) -> None:
            length = len(_entry.get_text())
            counter_lbl.set_text(f"{length} / {CUSTOM_PROMPT_TITLE_MAX_LEN}")

        title_entry.connect("changed", _update_counter)
        vbox.append(title_entry)

        # Prompt multi-line box
        vbox.append(Gtk.Label(label="System Instruction Prompt:", xalign=0.0))
        prompt_buf = Gtk.TextBuffer()
        prompt_tv = Gtk.TextView(buffer=prompt_buf)
        prompt_tv.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        prompt_tv.set_top_margin(8)
        prompt_tv.set_bottom_margin(8)
        prompt_tv.set_left_margin(10)
        prompt_tv.set_right_margin(10)

        prompt_sc = Gtk.ScrolledWindow()
        prompt_sc.set_child(prompt_tv)
        prompt_sc.set_vexpand(True)
        prompt_sc.set_min_content_height(120)
        prompt_sc.add_css_class("card")
        vbox.append(prompt_sc)

        if is_edit:
            title_entry.set_text(prompts[edit_idx].get("title", "")[:CUSTOM_PROMPT_TITLE_MAX_LEN])
            prompt_buf.set_text(prompts[edit_idx].get("prompt", ""))
            _update_counter(title_entry)

        hbox = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=8)
        hbox.set_halign(Gtk.Align.END)
        cancel_btn = Gtk.Button(label="Cancel")
        save_btn = Gtk.Button(label="Save")
        save_btn.add_css_class("suggested-action")
        hbox.append(cancel_btn)
        hbox.append(save_btn)
        vbox.append(hbox)
        win.set_child(vbox)

        def on_save(*_args):
            t = title_entry.get_text().strip()[:CUSTOM_PROMPT_TITLE_MAX_LEN]
            s_it = prompt_buf.get_start_iter()
            e_it = prompt_buf.get_end_iter()
            p = prompt_buf.get_text(s_it, e_it, True).strip()
            if t and p:
                updated = list(self._config.get("custom_prompts") or [])
                if is_edit and 0 <= edit_idx < len(updated):
                    updated[edit_idx] = {"title": t, "prompt": p}
                else:
                    updated.append({"title": t, "prompt": p})
                updated.sort(key=lambda x: x.get("title", "").lower())
                self._config.set("custom_prompts", updated)
                self._refresh_custom_prompts_list()
                self._win.refresh_all_views()
            win.destroy()

        cancel_btn.connect("clicked", lambda *_: win.destroy())
        save_btn.connect("clicked", on_save)
        win.present()

    # ── State Sync ───────────────────────────────────────────────────

    def refresh_ui_state(self) -> None:
        ai_on = bool(self._config.get("ai_cleaning_enabled"))
        self._prompts_stack.set_visible_child_name("manager" if ai_on else "gate")

        cp_prof = self._config.get("ai_custom_prompts_profile") or {}
        strip_on = bool(cp_prof.get("strip_commentary", True))
        if strip_on:
            self._strip_tip_row.set_subtitle(
                "Strip Commentary is ON (AI Settings → Custom Prompts) — TuxVox automatically "
                "appends an output-only guardrail at runtime, so keep your prompts short and clear."
            )
        else:
            self._strip_tip_row.set_subtitle(
                "Strip Commentary is OFF (AI Settings → Custom Prompts) — include output-only "
                "instructions inside your prompts if you want plain text without commentary."
            )

        self._refresh_custom_prompts_list()
