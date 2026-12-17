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

"""First-launch onboarding dialog for TuxVox."""

from __future__ import annotations

from typing import Callable

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")

from gi.repository import Adw, Gtk  # noqa: E402

from tuxvox.logger import logger  # noqa: E402

_WELCOME_HEADING: str = "Welcome to TuxVox"

_WELCOME_BODY: str = (
    "\U0001f512 TuxVox runs 100% offline on your CPU with zero telemetry or cloud accounts. "
    "The only internet access it makes is when you download a Speech Engine (Parakeet or "
    "Whisper) or check for updates.\n\n"
    "Visit the Setup & Engines tabs to check your microphone, download a Speech Engine, "
    "or configure Inline Mode and Catchwords."
)


def show_onboarding_dialog(
    parent_window: Gtk.Window,
    on_open_setup: Callable[[], None],
) -> None:
    """Present the first-launch onboarding dialog."""
    logger.info("Presenting onboarding dialog.")

    dialog = Adw.AlertDialog.new(_WELCOME_HEADING, _WELCOME_BODY)
    dialog.add_response("setup", "Open Setup Checklist")
    dialog.set_response_appearance("setup", Adw.ResponseAppearance.SUGGESTED)
    dialog.set_default_response("setup")
    dialog.set_close_response("setup")

    def _on_response(_dialog: Adw.AlertDialog, _response: str) -> None:
        logger.info("User dismissed onboarding dialog -> opening Setup tab.")
        on_open_setup()

    dialog.connect("response", _on_response)
    dialog.present(parent_window)
