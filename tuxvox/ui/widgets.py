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

"""Shared GTK4 / libadwaita helper widgets for TuxVox."""

from __future__ import annotations

from typing import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gdk, GLib, GObject, Gtk, Pango

from tuxvox.logger import get_full_log, get_redacted_log, logger


class SegmentedTabs(Gtk.Box):
    """A 50% / 50% segmented switcher paired with a ``Gtk.Stack``.

    Uses linked homogeneous ``Gtk.ToggleButton`` controls so it renders
    consistently across libadwaita 1.4+ on Ubuntu, Debian, Fedora, and Arch.
    """

    def __init__(self, margin_top: int = 12, margin_sides: int = 24) -> None:
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=0)
        self.set_vexpand(True)
        self.set_hexpand(True)

        self._buttons: dict[str, Gtk.ToggleButton] = {}
        self._first_button: Gtk.ToggleButton | None = None
        self._callbacks: list[Callable[[str], None]] = []

        # Centered 50/50 bar
        bar_clamp = Adw.Clamp(maximum_size=540)
        bar_clamp.set_margin_top(margin_top)
        bar_clamp.set_margin_bottom(8)
        bar_clamp.set_margin_start(margin_sides)
        bar_clamp.set_margin_end(margin_sides)

        self._btn_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        self._btn_box.set_homogeneous(True)
        self._btn_box.add_css_class("linked")
        bar_clamp.set_child(self._btn_box)
        self.append(bar_clamp)

        self._stack = Gtk.Stack()
        self._stack.set_transition_type(Gtk.StackTransitionType.CROSSFADE)
        self._stack.set_transition_duration(150)
        self._stack.set_vexpand(True)
        self._stack.set_hexpand(True)
        self.append(self._stack)

    def add_tab(self, name: str, label: str, child: Gtk.Widget) -> None:
        """Add a named tab to the segmented switcher."""
        btn = Gtk.ToggleButton(label=label)
        btn.set_hexpand(True)
        if self._first_button is None:
            self._first_button = btn
            btn.set_active(True)
        else:
            btn.set_group(self._first_button)

        btn.connect("toggled", self._on_button_toggled, name)
        self._btn_box.append(btn)
        self._buttons[name] = btn
        self._stack.add_named(child, name)

    def set_active_tab(self, name: str) -> None:
        """Programmatically select a tab by name."""
        btn = self._buttons.get(name)
        if btn is not None:
            btn.set_active(True)
            self._stack.set_visible_child_name(name)

    def get_active_tab(self) -> str:
        """Return the currently visible tab name."""
        return self._stack.get_visible_child_name() or ""

    def connect_tab_changed(self, callback: Callable[[str], None]) -> None:
        """Register a callback invoked whenever the active sub-tab changes."""
        self._callbacks.append(callback)

    def _on_button_toggled(self, btn: Gtk.ToggleButton, name: str) -> None:
        if not btn.get_active():
            return
        self._stack.set_visible_child_name(name)
        for cb in self._callbacks:
            try:
                cb(name)
            except Exception as exc:
                logger.debug("SegmentedTabs callback error: %s", exc)


class LogViewerWindow(Adw.Window):
    """Scrollable in-app diagnostic log viewer with Full / Redacted toggle."""

    def __init__(self, parent: Gtk.Window) -> None:
        super().__init__(
            transient_for=parent,
            modal=False,
            title="TuxVox Diagnostic Log",
        )
        self.set_default_size(760, 520)

        self._redacted = True

        toolbar_view = Adw.ToolbarView()
        header = Adw.HeaderBar()

        # Mode switcher (Redacted vs Full)
        mode_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=0)
        mode_box.add_css_class("linked")
        self._redacted_btn = Gtk.ToggleButton(label="Redacted")
        self._redacted_btn.set_active(True)
        self._full_btn = Gtk.ToggleButton(label="Full")
        self._full_btn.set_group(self._redacted_btn)
        self._redacted_btn.connect("toggled", self._on_mode_changed)
        mode_box.append(self._redacted_btn)
        mode_box.append(self._full_btn)
        header.pack_start(mode_box)

        # Refresh + Copy actions
        refresh_btn = Gtk.Button(icon_name="view-refresh-symbolic", tooltip_text="Refresh log")
        refresh_btn.connect("clicked", lambda *_: self.refresh())
        header.pack_end(refresh_btn)

        self._copy_btn = Gtk.Button(label="Copy Log")
        self._copy_btn.add_css_class("suggested-action")
        self._copy_btn.connect("clicked", self._on_copy_clicked)
        header.pack_end(self._copy_btn)

        toolbar_view.add_top_bar(header)

        # Monospace scrollable log text view
        self._buffer = Gtk.TextBuffer()
        self._text_view = Gtk.TextView(buffer=self._buffer)
        self._text_view.set_editable(False)
        self._text_view.set_cursor_visible(False)
        self._text_view.set_monospace(True)
        self._text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._text_view.set_top_margin(12)
        self._text_view.set_bottom_margin(12)
        self._text_view.set_left_margin(12)
        self._text_view.set_right_margin(12)
        self._text_view.add_css_class("ai-terminal")

        self._scrolled = Gtk.ScrolledWindow()
        self._scrolled.set_child(self._text_view)
        self._scrolled.set_vexpand(True)
        self._scrolled.set_hexpand(True)

        toolbar_view.set_content(self._scrolled)
        self.set_content(toolbar_view)
        self.refresh()

    def refresh(self) -> None:
        """Reload log lines from the in-memory ring buffer and scroll to bottom."""
        text = get_redacted_log() if self._redacted else get_full_log()
        self._buffer.set_text(text or "(No diagnostic log entries yet.)")
        GLib.idle_add(self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> bool:
        adj = self._scrolled.get_vadjustment()
        if adj is not None:
            adj.set_value(max(0.0, adj.get_upper() - adj.get_page_size()))
        return False

    def _on_mode_changed(self, _btn: Gtk.ToggleButton) -> None:
        self._redacted = self._redacted_btn.get_active()
        self.refresh()

    def _on_copy_clicked(self, _btn: Gtk.Button) -> None:
        text = get_redacted_log() if self._redacted else get_full_log()
        clipboard = Gdk.Display.get_default().get_clipboard()
        clipboard.set(text)
        self._copy_btn.set_label("Copied!")
        GLib.timeout_add(1500, lambda: self._copy_btn.set_label("Copy Log") or False)
        logger.info(
            "%s diagnostic log copied from viewer.", "Redacted" if self._redacted else "Full"
        )


class AILogViewerWindow(Adw.Window):
    """Scrollable monospace viewer for the dedicated Local AI Diagnostic Log."""

    def __init__(self, parent: Gtk.Window, get_log_fn: Callable[[], str]) -> None:
        super().__init__(
            transient_for=parent,
            modal=False,
            title="TuxVox AI Diagnostic Log",
        )
        self.set_default_size(760, 520)
        self._get_log_fn = get_log_fn

        toolbar_view = Adw.ToolbarView()
        header = Adw.HeaderBar()

        refresh_btn = Gtk.Button(icon_name="view-refresh-symbolic", tooltip_text="Refresh AI log")
        refresh_btn.connect("clicked", lambda *_: self.refresh())
        header.pack_end(refresh_btn)

        self._copy_btn = Gtk.Button(label="Copy AI Log")
        self._copy_btn.add_css_class("suggested-action")
        self._copy_btn.connect("clicked", self._on_copy_clicked)
        header.pack_end(self._copy_btn)

        toolbar_view.add_top_bar(header)

        self._buffer = Gtk.TextBuffer()
        self._text_view = Gtk.TextView(buffer=self._buffer)
        self._text_view.set_editable(False)
        self._text_view.set_cursor_visible(False)
        self._text_view.set_monospace(True)
        self._text_view.set_wrap_mode(Gtk.WrapMode.WORD_CHAR)
        self._text_view.set_top_margin(12)
        self._text_view.set_bottom_margin(12)
        self._text_view.set_left_margin(12)
        self._text_view.set_right_margin(12)
        self._text_view.add_css_class("ai-terminal")

        self._scrolled = Gtk.ScrolledWindow()
        self._scrolled.set_child(self._text_view)
        self._scrolled.set_vexpand(True)
        self._scrolled.set_hexpand(True)

        toolbar_view.set_content(self._scrolled)
        self.set_content(toolbar_view)
        self.refresh()

    def refresh(self) -> None:
        text = self._get_log_fn()
        self._buffer.set_text(
            text
            or "(No AI inference passes recorded yet. Run Broom in Test Field to log diagnostics.)"
        )
        GLib.idle_add(self._scroll_to_bottom)

    def _scroll_to_bottom(self) -> bool:
        adj = self._scrolled.get_vadjustment()
        if adj is not None:
            adj.set_value(max(0.0, adj.get_upper() - adj.get_page_size()))
        return False

    def _on_copy_clicked(self, _btn: Gtk.Button) -> None:
        text = self._get_log_fn()
        Gdk.Display.get_default().get_clipboard().set(text)
        self._copy_btn.set_label("Copied!")
        GLib.timeout_add(1500, lambda: self._copy_btn.set_label("Copy AI Log") or False)
        logger.info("AI diagnostic log copied from viewer.")


def make_uncropped_dropdown_list_factory(dropdown: Gtk.DropDown) -> Gtk.SignalListItemFactory:
    """Create a popover list factory that renders every dropdown option completely uncropped."""
    factory = Gtk.SignalListItemFactory()

    def _on_setup(_factory: Gtk.SignalListItemFactory, list_item: Gtk.ListItem) -> None:
        row_box = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=10)
        row_box.set_margin_start(4)
        row_box.set_margin_end(4)
        row_box.set_margin_top(2)
        row_box.set_margin_bottom(2)

        lbl = Gtk.Label(xalign=0.0)
        lbl.set_ellipsize(Pango.EllipsizeMode.NONE)
        lbl.set_wrap(False)
        lbl.set_hexpand(True)

        check = Gtk.Image.new_from_icon_name("object-select-symbolic")
        check.set_opacity(0.0)

        row_box.append(lbl)
        row_box.append(check)
        list_item.set_child(row_box)

    def _on_bind(_factory: Gtk.SignalListItemFactory, list_item: Gtk.ListItem) -> None:
        item = list_item.get_item()
        row_box = list_item.get_child()
        if row_box is None:
            return
        lbl = row_box.get_first_child()
        check = lbl.get_next_sibling() if lbl is not None else None
        text = item.get_string() if isinstance(item, Gtk.StringObject) else ""
        if isinstance(lbl, Gtk.Label):
            lbl.set_text(text)
        if isinstance(check, Gtk.Image):
            is_selected = dropdown.get_selected_item() is item
            check.set_opacity(1.0 if is_selected else 0.0)

    factory.connect("setup", _on_setup)
    factory.connect("bind", _on_bind)
    return factory


class ReadableComboRow(Adw.ActionRow):
    """Drop-in ``Adw.ComboRow`` replacement with roomy closed width and uncropped popover.

    Allows the left-hand title and subtitle to wrap vertically instead of squeezing
    the dropdown, gives the ``Gtk.DropDown`` generous horizontal space, and uses a
    non-ellipsizing ``list_factory`` so expanded options are never truncated.
    """

    selected = GObject.Property(type=int, default=0)

    def __init__(
        self,
        title: str = "",
        subtitle: str = "",
        dropdown_width: int = 240,
    ) -> None:
        super().__init__(title=title, subtitle=subtitle)
        self.set_subtitle_lines(0)

        self._dropdown = Gtk.DropDown()
        self._dropdown.set_valign(Gtk.Align.CENTER)
        self._dropdown.set_size_request(dropdown_width, -1)

        # Closed button factory: clean single-line label aligned start
        btn_factory = Gtk.SignalListItemFactory()

        def _setup_btn(_f: Gtk.SignalListItemFactory, li: Gtk.ListItem) -> None:
            lbl = Gtk.Label(xalign=0.0)
            lbl.set_ellipsize(Pango.EllipsizeMode.END)
            lbl.set_hexpand(True)
            li.set_child(lbl)

        def _bind_btn(_f: Gtk.SignalListItemFactory, li: Gtk.ListItem) -> None:
            item = li.get_item()
            lbl = li.get_child()
            if isinstance(lbl, Gtk.Label):
                lbl.set_text(item.get_string() if isinstance(item, Gtk.StringObject) else "")

        btn_factory.connect("setup", _setup_btn)
        btn_factory.connect("bind", _bind_btn)
        self._dropdown.set_factory(btn_factory)

        # Expanded popover list factory: never ellipsizes or truncates items
        self._dropdown.set_list_factory(make_uncropped_dropdown_list_factory(self._dropdown))
        self._dropdown.connect("notify::selected", self._on_dropdown_selected)

        self.add_suffix(self._dropdown)
        self.set_activatable_widget(self._dropdown)

    def _on_dropdown_selected(self, dropdown: Gtk.DropDown, _pspec) -> None:
        idx = int(dropdown.get_selected())
        item = dropdown.get_selected_item()
        if isinstance(item, Gtk.StringObject):
            dropdown.set_tooltip_text(item.get_string())
        else:
            dropdown.set_tooltip_text(None)
        if self.get_property("selected") != idx:
            self.set_property("selected", idx)
        else:
            self.notify("selected")

    def set_model(self, model: Gtk.StringList) -> None:
        self._dropdown.set_model(model)
        item = self._dropdown.get_selected_item()
        if isinstance(item, Gtk.StringObject):
            self._dropdown.set_tooltip_text(item.get_string())

    def get_model(self):
        return self._dropdown.get_model()

    def get_selected(self) -> int:
        return int(self._dropdown.get_selected())

    def set_selected(self, index: int) -> None:
        self._dropdown.set_selected(index)
        item = self._dropdown.get_selected_item()
        if isinstance(item, Gtk.StringObject):
            self._dropdown.set_tooltip_text(item.get_string())

    @property
    def dropdown(self) -> Gtk.DropDown:
        return self._dropdown
