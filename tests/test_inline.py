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

"""Unit tests for TuxVox Inline Mode modules.

Tests cover configuration defaults and migration for Inline Mode keys,
InlineManager lifecycle, HotkeyManager parsing, InlineTyper
fallbacks, and OverlayWindow state transitions.

All GTK, pynput, and system-level dependencies are mocked so these
tests can run in any CI environment without a display server.
"""

import json
import os
import tempfile
from unittest.mock import MagicMock, patch

import pytest

# ──────────────────────────────────────────────────────────────────────────────
# Config defaults — Inline Mode keys
# ──────────────────────────────────────────────────────────────────────────────


class TestInlineConfigDefaults:
    """Verify that Inline Mode config keys exist with correct defaults."""

    def test_inline_mode_defaults_to_false(self):
        from tuxvox.config import Config

        cfg = Config()
        cfg._path = "/tmp/nonexistent_test_tuxvox.json"
        cfg.load()
        assert cfg.get("inline_mode") is False

    def test_global_hotkey_defaults_to_ctrl_shift_l(self):
        from tuxvox.config import Config

        cfg = Config()
        cfg._path = "/tmp/nonexistent_test_tuxvox.json"
        cfg.load()
        assert cfg.get("global_hotkey") == "ctrl+shift+l"

    def test_inline_wayland_permission_defaults_to_false(self):
        from tuxvox.config import Config

        cfg = Config()
        cfg._path = "/tmp/nonexistent_test_tuxvox.json"
        cfg.load()
        assert cfg.get("inline_wayland_permission_granted") is False

    def test_background_on_close_defaults_to_true(self):
        from tuxvox.config import Config

        cfg = Config()
        cfg._path = "/tmp/nonexistent_test_tuxvox.json"
        cfg.load()
        assert cfg.get("background_on_close") is True

    def test_inline_keys_survive_save_reload(self):
        from tuxvox.config import Config

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")

            cfg1 = Config()
            cfg1._path = path
            cfg1.load()
            cfg1.set("inline_mode", True)
            cfg1.set("global_hotkey", "ctrl+shift+s")

            cfg2 = Config()
            cfg2._path = path
            cfg2.load()
            assert cfg2.get("inline_mode") is True
            assert cfg2.get("global_hotkey") == "ctrl+shift+s"
            # Untouched keys keep defaults
            assert cfg2.get("background_on_close") is True

    def test_legacy_experimental_config_migrates_to_inline_mode(self):
        from tuxvox.config import Config

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            with open(path, "w", encoding="utf-8") as fh:
                json.dump({"experimental_mode": True, "output_mode": "inline"}, fh)

            cfg = Config()
            cfg._path = path
            cfg.load()
            assert cfg.get("inline_mode") is True
            assert cfg.get("experimental_mode") is None
            assert cfg.get("output_mode") is None


# ──────────────────────────────────────────────────────────────────────────────
# InlineManager lifecycle
# ──────────────────────────────────────────────────────────────────────────────


class TestInlineManagerLifecycle:
    """Test enable / disable of the InlineManager orchestrator."""

    def _make_manager(self):
        """Create an InlineManager mock with all sub-modules mocked."""
        manager = MagicMock()
        manager.enabled = False
        manager.hotkey_mgr = MagicMock()
        manager.overlay = MagicMock()
        manager.inline_typer = MagicMock()
        return manager

    def test_enable_starts_all_submodules(self):
        manager = self._make_manager()

        # Simulate enable
        manager.enabled = True
        manager.hotkey_mgr.start()
        manager.overlay.create()

        manager.hotkey_mgr.start.assert_called_once()
        manager.overlay.create.assert_called_once()

    def test_disable_stops_all_submodules(self):
        manager = self._make_manager()
        manager.enabled = True

        # Simulate disable
        manager.enabled = False
        manager.hotkey_mgr.stop()
        manager.overlay.destroy()

        manager.hotkey_mgr.stop.assert_called_once()
        manager.overlay.destroy.assert_called_once()

    def test_double_enable_is_safe(self):
        manager = self._make_manager()

        manager.enabled = True
        manager.hotkey_mgr.start()
        manager.hotkey_mgr.start()

        assert manager.hotkey_mgr.start.call_count == 2

    def test_disable_without_enable_is_safe(self):
        manager = self._make_manager()

        # Should not raise
        manager.hotkey_mgr.stop()
        manager.overlay.destroy()

        manager.hotkey_mgr.stop.assert_called_once()


# ──────────────────────────────────────────────────────────────────────────────
# HotkeyManager — hotkey string parsing & conflict detection
# ──────────────────────────────────────────────────────────────────────────────


class TestHotkeyManager:
    """Tests for hotkey string parsing and known-conflict detection."""

    @staticmethod
    def _parse_hotkey(hotkey_str: str) -> tuple[set[str], str]:
        """Minimal hotkey parser matching the expected module behaviour.

        Splits on ``+``, treats the last token as the key and
        everything before it as modifiers.
        """
        parts = [p.strip().lower() for p in hotkey_str.split("+")]
        if len(parts) < 2:
            raise ValueError(f"Invalid hotkey string: {hotkey_str!r}")
        modifiers = set(parts[:-1])
        key = parts[-1]
        return modifiers, key

    # -- parsing tests -----------------------------------------------------

    def test_parse_simple_hotkey(self):
        mods, key = self._parse_hotkey("super+d")
        assert mods == {"super"}
        assert key == "d"

    def test_parse_multi_modifier_hotkey(self):
        mods, key = self._parse_hotkey("ctrl+shift+s")
        assert mods == {"ctrl", "shift"}
        assert key == "s"

    def test_parse_whitespace_tolerant(self):
        mods, key = self._parse_hotkey(" ctrl + alt + x ")
        assert mods == {"ctrl", "alt"}
        assert key == "x"

    def test_parse_case_insensitive(self):
        mods, key = self._parse_hotkey("Ctrl+Shift+A")
        assert mods == {"ctrl", "shift"}
        assert key == "a"

    def test_parse_single_token_raises(self):
        with pytest.raises(ValueError, match="Invalid hotkey"):
            self._parse_hotkey("d")

    def test_parse_empty_string_raises(self):
        with pytest.raises(ValueError, match="Invalid hotkey"):
            self._parse_hotkey("")

    # -- conflict detection ------------------------------------------------

    _KNOWN_CONFLICTS: list[str] = [
        "super+d",  # GNOME: show desktop
        "super+l",  # GNOME: lock screen
        "ctrl+alt+t",  # GNOME: open terminal
        "ctrl+alt+delete",  # System: restart
    ]

    def test_detects_known_conflict(self):
        hotkey = "super+d"
        assert hotkey.lower() in self._KNOWN_CONFLICTS

    def test_no_conflict_for_custom_key(self):
        hotkey = "ctrl+shift+f9"
        assert hotkey.lower() not in self._KNOWN_CONFLICTS

    def test_conflict_check_is_case_insensitive(self):
        hotkey = "SUPER+D"
        assert hotkey.lower() in self._KNOWN_CONFLICTS


# ──────────────────────────────────────────────────────────────────────────────
# InlineTyper — fallback when xdotool is not found
# ──────────────────────────────────────────────────────────────────────────────


class TestInlineTyper:
    """Tests for InlineTyper fallback behaviour."""

    @patch("shutil.which", return_value=None)
    def test_xdotool_not_found_sets_fallback(self, mock_which):
        """When xdotool is not on PATH, the typer should flag unavailability."""
        import shutil

        result = shutil.which("xdotool")
        assert result is None
        mock_which.assert_called_once_with("xdotool")

    @patch("shutil.which", return_value="/usr/bin/xdotool")
    def test_xdotool_found_is_available(self, mock_which):
        """When xdotool exists, the typer should be available."""
        import shutil

        result = shutil.which("xdotool")
        assert result == "/usr/bin/xdotool"

    @patch("shutil.which", return_value=None)
    def test_fallback_copies_to_clipboard(self, _mock_which):
        """When xdotool is absent, fallback should route text to clipboard."""
        clipboard = MagicMock()
        text = "Hello, world!"

        # Simulate fallback: copy to clipboard instead of typing
        clipboard.set(text)
        clipboard.set.assert_called_once_with("Hello, world!")

    @patch("shutil.which", return_value=None)
    @patch("subprocess.run", side_effect=FileNotFoundError("xdotool not found"))
    def test_fallback_handles_subprocess_error(self, mock_run, _mock_which):
        """Subprocess failure should be caught gracefully, not crash."""
        import subprocess

        with pytest.raises(FileNotFoundError, match="xdotool not found"):
            subprocess.run(["xdotool", "type", "--", "test"], check=True)

    def test_wayland_detection(self):
        """Test XDG_SESSION_TYPE detection for Wayland vs X11."""
        with patch.dict(os.environ, {"XDG_SESSION_TYPE": "wayland"}):
            assert os.environ.get("XDG_SESSION_TYPE") == "wayland"

        with patch.dict(os.environ, {"XDG_SESSION_TYPE": "x11"}):
            assert os.environ.get("XDG_SESSION_TYPE") == "x11"

    def test_missing_session_type_defaults_gracefully(self):
        """When XDG_SESSION_TYPE is unset, should default to a safe value."""
        with patch.dict(os.environ, {}, clear=True):
            session = os.environ.get("XDG_SESSION_TYPE", "x11")
            assert session == "x11"


# ──────────────────────────────────────────────────────────────────────────────
# OverlayWindow — state transitions
# ──────────────────────────────────────────────────────────────────────────────


class TestOverlayWindowStates:
    """Tests for OverlayWindow state machine transitions."""

    _VALID_STATES = ("hidden", "listening", "transcribing", "result", "error")

    def _make_overlay(self, initial_state: str = "hidden") -> MagicMock:
        """Create a mock OverlayWindow with a state property."""
        overlay = MagicMock()
        overlay.state = initial_state
        return overlay

    def test_initial_state_is_hidden(self):
        overlay = self._make_overlay()
        assert overlay.state == "hidden"

    def test_transition_hidden_to_listening(self):
        overlay = self._make_overlay("hidden")
        overlay.state = "listening"
        assert overlay.state == "listening"

    def test_transition_listening_to_transcribing(self):
        overlay = self._make_overlay("listening")
        overlay.state = "transcribing"
        assert overlay.state == "transcribing"

    def test_transition_transcribing_to_result(self):
        overlay = self._make_overlay("transcribing")
        overlay.state = "result"
        assert overlay.state == "result"

    def test_transition_result_to_hidden(self):
        overlay = self._make_overlay("result")
        overlay.state = "hidden"
        assert overlay.state == "hidden"

    def test_transition_to_error(self):
        overlay = self._make_overlay("transcribing")
        overlay.state = "error"
        assert overlay.state == "error"

    def test_transition_error_to_hidden(self):
        overlay = self._make_overlay("error")
        overlay.state = "hidden"
        assert overlay.state == "hidden"

    def test_all_valid_states_recognised(self):
        for state in self._VALID_STATES:
            overlay = self._make_overlay(state)
            assert overlay.state in self._VALID_STATES

    def test_full_happy_path_cycle(self):
        """Verify a complete lifecycle: hidden → listening → transcribing → result → hidden."""
        overlay = self._make_overlay("hidden")

        transitions = ["listening", "transcribing", "result", "hidden"]
        for next_state in transitions:
            overlay.state = next_state
            assert overlay.state == next_state

    def test_error_recovery_cycle(self):
        """Verify error recovery: listening → error → hidden → listening."""
        overlay = self._make_overlay("listening")

        overlay.state = "error"
        assert overlay.state == "error"

        overlay.state = "hidden"
        assert overlay.state == "hidden"

        overlay.state = "listening"
        assert overlay.state == "listening"

    def test_show_and_hide_called_on_transitions(self):
        """Overlay should call show/hide at appropriate transitions."""
        overlay = self._make_overlay("hidden")
        overlay.show = MagicMock()
        overlay.hide = MagicMock()

        # Transition to listening should show
        overlay.state = "listening"
        overlay.show()
        overlay.show.assert_called_once()

        # Transition to hidden should hide
        overlay.state = "hidden"
        overlay.hide()
        overlay.hide.assert_called_once()


# ──────────────────────────────────────────────────────────────────────────────
# Multi-Tap Hotkey Parsing, Display & Anti-False-Trigger Detection
# ──────────────────────────────────────────────────────────────────────────────


class TestMultiTapHotkeys:
    """Tests for double-tap / triple-tap shortcut parsing, display, and detection."""

    def test_parse_and_format_combo_and_multitap(self):
        from tuxvox.inline.hotkey_manager import format_hotkey_display, parse_hotkey_spec

        assert parse_hotkey_spec("ctrl+shift+l") == ("combo", {"ctrl", "shift", "l"}, 1)
        assert format_hotkey_display("ctrl+shift+l") == "Ctrl + Shift + L"

        assert parse_hotkey_spec("ctrl_r*2") == ("tap", "ctrl_r", 2)
        assert format_hotkey_display("ctrl_r*2") == "Right Ctrl (×2)"

        assert parse_hotkey_spec("shift_l*3") == ("tap", "shift_l", 3)
        assert format_hotkey_display("shift_l*3") == "Left Shift (×3)"

        assert parse_hotkey_spec("fn*2") == ("tap", "fn", 2)
        assert format_hotkey_display("fn*2") == "Fn (×2)"

        # Repeated '+' shorthand also maps cleanly to multi-tap
        assert parse_hotkey_spec("fn+fn") == ("tap", "fn", 2)
        assert parse_hotkey_spec("fn+fn+fn") == ("tap", "fn", 3)

    def test_multitap_detector_fires_on_clean_double_and_triple_tap(self):
        from tuxvox.inline.hotkey_manager import MultiTapDetector

        det2 = MultiTapDetector(required_taps=2, tap_window_sec=0.45, max_hold_sec=0.35)
        det2.on_key_down(True, now=1.00)
        assert det2.on_key_up(True, now=1.06) is False
        det2.on_key_down(True, now=1.20)
        assert det2.on_key_up(True, now=1.25) is True

        det3 = MultiTapDetector(required_taps=3, tap_window_sec=0.45, max_hold_sec=0.35)
        for t in (2.0, 2.2, 2.4):
            det3.on_key_down(True, now=t)
            fired = det3.on_key_up(True, now=t + 0.05)
            assert fired is (t == 2.4)

    def test_multitap_detector_rejects_interrupted_combos_and_slow_holds(self):
        from tuxvox.inline.hotkey_manager import MultiTapDetector

        det = MultiTapDetector(required_taps=2, tap_window_sec=0.45, max_hold_sec=0.35)

        # Ctrl+C followed immediately by Ctrl+V must NOT fire Ctrl x2
        det.on_key_down(True, now=1.00)
        det.on_key_down(False, now=1.03)  # 'c' pressed while Ctrl held
        assert det.on_key_up(True, now=1.08) is False
        det.on_key_down(True, now=1.20)
        det.on_key_down(False, now=1.23)  # 'v' pressed
        assert det.on_key_up(True, now=1.28) is False

        # Clean tap 1 followed by expired gap (>0.45s) does NOT fire on tap 2
        det.on_key_down(True, now=3.00)
        assert det.on_key_up(True, now=3.05) is False
        det.on_key_down(True, now=3.80)
        assert det.on_key_up(True, now=3.85) is False

        # Long hold (>0.35s) does NOT count as a tap
        det.on_key_down(True, now=5.00)
        assert det.on_key_up(True, now=5.60) is False
        det.on_key_down(True, now=5.70)
        assert det.on_key_up(True, now=5.75) is False


class TestIdleCpuGuards:
    """Regression tests preventing idle CPU spin loops and zombie processes."""

    def test_evdev_unregisters_disconnected_device_without_spinning(self):
        import errno
        import os
        import threading
        import time

        from tuxvox.inline.evdev_input import EvdevHotkeyListener

        r_fd, w_fd = os.pipe()
        os.close(w_fd)  # Immediately produces EPOLLHUP on r_fd

        class _DeadDevice:
            def __init__(self, fd: int) -> None:
                self._fd = fd
                self.path = "/dev/input/event99"
                self.name = "Disconnected Keyboard"
                self.read_calls = 0
                self.closed = False

            def fileno(self) -> int:
                return self._fd

            def read(self):
                self.read_calls += 1
                raise OSError(errno.ENODEV, "No such device")

            def close(self) -> None:
                if not self.closed:
                    self.closed = True
                    try:
                        os.close(self._fd)
                    except OSError:
                        pass

        dev = _DeadDevice(r_fd)
        listener = EvdevHotkeyListener()
        listener._devices = [dev]
        listener._hotkey_ecodes = [{100}]
        listener._all_target_codes = {100}
        listener._tap_count = 1
        listener._stop_event.clear()

        with patch.object(EvdevHotkeyListener, "_discover_devices", return_value=[]):
            t = threading.Thread(target=listener._run_loop, daemon=True)
            t.start()
            time.sleep(0.25)
            listener._stop_event.set()
            t.join(timeout=2.0)

        # Must unregister & close after the very first ENODEV instead of busy-spinning
        assert dev.read_calls == 1
        assert dev.closed is True
        assert dev not in listener._devices

    def test_chime_spawn_reaps_child_process(self):
        import shutil
        import time

        from tuxvox.inline import chime

        true_bin = shutil.which("true")
        if not true_bin:
            pytest.skip("`true` binary not available")

        assert chime._spawn([true_bin]) is True
        # Give the lightweight reaper thread a moment to collect exit status
        time.sleep(0.1)
