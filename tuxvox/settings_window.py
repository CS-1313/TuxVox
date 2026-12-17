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

"""Compatibility shim for legacy ``tuxvox.settings_window`` imports.

Settings now live directly inside the unified 5-tab ``AppWindow``
(``tuxvox.ui.settings_tab``). This module re-exports ``LANGUAGES`` and
forwards ``SettingsWindow`` requests cleanly to the unified Settings tab.
"""

from __future__ import annotations

from tuxvox.ui.settings_tab import LANGUAGES


class SettingsWindow:
    """Compatibility wrapper redirecting callers to the unified Settings tab."""

    def __init__(self, parent, config=None) -> None:  # noqa: ARG002
        self._parent = parent

    def present(self) -> None:
        if self._parent is not None and hasattr(self._parent, "switch_to_tab"):
            self._parent.switch_to_tab("settings", "speech")
            self._parent.present()


__all__ = ["LANGUAGES", "SettingsWindow"]
