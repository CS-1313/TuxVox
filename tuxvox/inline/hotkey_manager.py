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

"""Global hotkey manager for TuxVox Inline Mode.

Supports both standard simultaneous key combinations (e.g. ``ctrl+shift+l``)
and clean standalone multi-tap triggers (double-tap or triple-tap of a single
key, e.g. ``ctrl_r*2``, ``shift_l*3``, ``fn*2``).

Prefers direct ``evdev`` reading (works on Wayland and X11) and degrades
gracefully to :mod:`pynput.keyboard` when ``evdev`` is unavailable.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Callable

from tuxvox.logger import logger

# ---------------------------------------------------------------------------
# Known shortcut conflicts (applies to simultaneous combos)
# ---------------------------------------------------------------------------

_KNOWN_CONFLICTS: set[frozenset[str]] = {
    frozenset({"super", "l"}),  # Lock screen
    frozenset({"ctrl", "c"}),  # Copy
    frozenset({"ctrl", "v"}),  # Paste
    frozenset({"ctrl", "x"}),  # Cut
    frozenset({"ctrl", "z"}),  # Undo
    frozenset({"ctrl", "a"}),  # Select all
    frozenset({"ctrl", "s"}),  # Save
    frozenset({"ctrl", "w"}),  # Close tab
    frozenset({"ctrl", "q"}),  # Quit
    frozenset({"alt", "f4"}),  # Close window
    frozenset({"alt", "tab"}),  # Window switcher
    frozenset({"super", "tab"}),  # Window overview
    frozenset({"super", "s"}),  # Activities (GNOME)
    frozenset({"super", "a"}),  # App grid (GNOME)
    frozenset({"ctrl", "alt", "t"}),  # Terminal
    frozenset({"ctrl", "alt", "delete"}),  # System monitor
}

# ---------------------------------------------------------------------------
# Modifier aliases & display labels
# ---------------------------------------------------------------------------

_MODIFIER_ALIASES: dict[str, str] = {
    "super": "super",
    "win": "super",
    "meta": "super",
    "cmd": "super",
    "command": "super",
    "super_l": "super_l",
    "meta_l": "super_l",
    "cmd_l": "super_l",
    "super_r": "super_r",
    "meta_r": "super_r",
    "cmd_r": "super_r",
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctrl_l": "ctrl_l",
    "control_l": "ctrl_l",
    "ctrl_r": "ctrl_r",
    "control_r": "ctrl_r",
    "alt": "alt",
    "option": "alt",
    "alt_l": "alt_l",
    "alt_r": "alt_r",
    "alt_gr": "alt_r",
    "iso_level3_shift": "alt_r",
    "shift": "shift",
    "shift_l": "shift_l",
    "shift_r": "shift_r",
    "fn": "fn",
    "xf86fn": "fn",
    "caps_lock": "caps_lock",
    "scroll_lock": "scroll_lock",
}

_DISPLAY_NAMES: dict[str, str] = {
    "super": "Super",
    "super_l": "Left Super",
    "super_r": "Right Super",
    "ctrl": "Ctrl",
    "ctrl_l": "Left Ctrl",
    "ctrl_r": "Right Ctrl",
    "alt": "Alt",
    "alt_l": "Left Alt",
    "alt_r": "Right Alt",
    "shift": "Shift",
    "shift_l": "Left Shift",
    "shift_r": "Right Shift",
    "fn": "Fn",
    "caps_lock": "Caps Lock",
    "scroll_lock": "Scroll Lock",
    "space": "Space",
    "enter": "Enter",
    "tab": "Tab",
    "escape": "Esc",
    "backspace": "Backspace",
    "delete": "Delete",
    "insert": "Insert",
    "pause": "Pause",
    "menu": "Menu",
}

_SIDE_TO_GENERIC: dict[str, str] = {
    "ctrl_l": "ctrl",
    "ctrl_r": "ctrl",
    "alt_l": "alt",
    "alt_r": "alt",
    "shift_l": "shift",
    "shift_r": "shift",
    "super_l": "super",
    "super_r": "super",
}


def canonical_key_display(key_name: str) -> str:
    """Return a clean human-readable label for a canonical hotkey key name."""
    low = key_name.strip().lower()
    if low in _DISPLAY_NAMES:
        return _DISPLAY_NAMES[low]
    if low.startswith("f") and low[1:].isdigit():
        return low.upper()
    if len(low) == 1:
        return low.upper()
    return low.replace("_", " ").title()


def parse_hotkey_spec(hotkey_str: str) -> tuple[str, set[str] | str, int] | None:
    """Parse a hotkey string into either a simultaneous combo or a multi-tap trigger.

    Supported formats:
      - Standard simultaneous combo: ``"ctrl+shift+l"`` -> ``("combo", {"ctrl", "shift", "l"}, 1)``
      - Multi-tap shorthand: ``"ctrl_r*2"``, ``"fn*3"`` -> ``("tap", "ctrl_r", 2)``
      - Repeated ``+`` syntax: ``"fn+fn"``, ``"fn+fn+fn"`` -> ``("tap", "fn", 2)``

    Returns:
        ``(mode, target, tap_count)`` or ``None`` if invalid.
    """
    raw = (hotkey_str or "").strip().lower()
    if not raw:
        return None

    # Explicit multi-tap syntax: "<key>*2" or "<key>*3"
    if "*" in raw and "+" not in raw:
        parts = [p.strip() for p in raw.split("*")]
        if len(parts) == 2 and parts[0] and parts[1].isdigit():
            taps = int(parts[1])
            if taps in (2, 3):
                key = _MODIFIER_ALIASES.get(parts[0], parts[0])
                return ("tap", key, taps)
        return None

    parts = [p.strip() for p in raw.split("+") if p.strip()]
    if not parts:
        return None

    normalised = [_MODIFIER_ALIASES.get(p, p) for p in parts]

    # Repeated identical key syntax: e.g. "fn+fn" or "ctrl_r+ctrl_r+ctrl_r"
    if len(normalised) in (2, 3) and len(set(normalised)) == 1:
        return ("tap", normalised[0], len(normalised))

    # Standard simultaneous combo (collapse side-specific modifiers unless explicit)
    combo_keys = set(normalised)
    if not combo_keys:
        return None
    return ("combo", combo_keys, 1)


def format_hotkey_display(hotkey_str: str) -> str:
    """Format a stored hotkey string nicely for UI labels."""
    spec = parse_hotkey_spec(hotkey_str)
    if spec is None:
        return (hotkey_str or "").replace("+", " + ").title()

    mode, target, tap_count = spec
    if mode == "tap" and isinstance(target, str):
        return f"{canonical_key_display(target)} (×{tap_count})"

    # Order modifiers predictably for combos
    order = {"super": 0, "ctrl": 1, "alt": 2, "shift": 3}
    raw_parts = [
        _MODIFIER_ALIASES.get(p.strip().lower(), p.strip().lower())
        for p in hotkey_str.split("+")
        if p.strip()
    ]
    seen: list[str] = []
    for p in raw_parts:
        if p not in seen:
            seen.append(p)
    seen.sort(key=lambda k: order.get(_SIDE_TO_GENERIC.get(k, k), 10))
    return " + ".join(canonical_key_display(k) for k in seen)


# ---------------------------------------------------------------------------
# MultiTapDetector (shared by evdev and pynput backends)
# ---------------------------------------------------------------------------


class MultiTapDetector:
    """Detect clean standalone double-tap or triple-tap triggers without false positives.

    A tap only counts when the target key is pressed and released cleanly within
    ``max_hold_sec`` with no other keys pressed before or during the tap.
    Pressing any non-target key immediately resets the tap sequence so normal
    shortcuts (such as ``Ctrl+C``, ``Ctrl+V``) never accidentally fire ``Ctrl ×2``.
    """

    def __init__(
        self,
        required_taps: int = 2,
        tap_window_sec: float = 0.45,
        max_hold_sec: float = 0.35,
    ) -> None:
        self.required_taps = max(2, int(required_taps))
        self.tap_window_sec = float(tap_window_sec)
        self.max_hold_sec = float(max_hold_sec)
        self._target_down = False
        self._down_time = 0.0
        self._interrupted = False
        self._tap_count = 0
        self._last_tap_time = 0.0

    def reset(self) -> None:
        """Reset all pending tap state."""
        self._target_down = False
        self._down_time = 0.0
        self._interrupted = False
        self._tap_count = 0
        self._last_tap_time = 0.0

    def on_key_down(
        self,
        is_target: bool,
        other_keys_held: bool = False,
        now: float | None = None,
    ) -> None:
        """Record a key-down event."""
        ts = time.monotonic() if now is None else now
        if not is_target:
            # Any other key cancels an in-progress tap or sequence
            self._interrupted = True
            self._tap_count = 0
            self._last_tap_time = 0.0
            return

        if other_keys_held:
            self._target_down = True
            self._interrupted = True
            self._tap_count = 0
            self._last_tap_time = 0.0
            return

        if not self._target_down:
            self._target_down = True
            self._down_time = ts
            self._interrupted = False

    def on_key_up(self, is_target: bool, now: float | None = None) -> bool:
        """Record a key-up event; returns ``True`` when the target tap count is reached."""
        if not is_target:
            return False

        ts = time.monotonic() if now is None else now
        if not self._target_down:
            return False

        self._target_down = False
        hold_duration = ts - self._down_time
        if self._interrupted or hold_duration > self.max_hold_sec:
            self._interrupted = False
            self._tap_count = 0
            self._last_tap_time = 0.0
            return False

        if self._tap_count > 0 and (ts - self._last_tap_time) > self.tap_window_sec:
            self._tap_count = 0

        self._tap_count += 1
        self._last_tap_time = ts

        if self._tap_count >= self.required_taps:
            self._tap_count = 0
            self._last_tap_time = 0.0
            return True

        return False


# ---------------------------------------------------------------------------
# HotkeyManager
# ---------------------------------------------------------------------------


class HotkeyManager:
    """Register and listen for a global keyboard shortcut (combo or multi-tap).

    Example::

        mgr = HotkeyManager()
        err = mgr.register("ctrl+shift+l", my_callback)
        # Or double-tap Right Ctrl:
        err = mgr.register("ctrl_r*2", my_callback)
    """

    def __init__(self) -> None:
        self._listener: Any = None
        self._hotkey_mode: str = "combo"  # "combo" | "tap"
        self._hotkey_keys: set[str] = set()
        self._tap_key: str = ""
        self._tap_detector: MultiTapDetector | None = None
        self._pressed_keys: set[str] = set()
        self._callback: Callable[[], None] | None = None
        self._lock = threading.Lock()
        self._registered_hotkey: str | None = None
        self._hotkey_fired: bool = False
        self._evdev: Any = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def register(self, hotkey_str: str, callback: Callable[[], None]) -> str | None:
        """Parse *hotkey_str* and start a global listener.

        Args:
            hotkey_str: Human-readable shortcut, e.g. ``'ctrl+shift+l'`` or ``'ctrl_r*2'``.
            callback: Function called (from the listener thread) when activated.

        Returns:
            ``None`` on success, or a human-readable error string.
        """
        conflict_msg = self._check_conflicts(hotkey_str)
        if conflict_msg:
            logger.warning(conflict_msg)

        spec = parse_hotkey_spec(hotkey_str)
        if spec is None:
            msg = f"Could not parse hotkey string: '{hotkey_str}'"
            logger.error(msg)
            return msg

        mode, target, tap_count = spec

        # Unregister any existing listener
        self.unregister()

        self._hotkey_mode = mode
        self._callback = callback
        self._registered_hotkey = hotkey_str
        if mode == "tap" and isinstance(target, str):
            self._tap_key = target
            self._hotkey_keys = {target}
            self._tap_detector = MultiTapDetector(required_taps=tap_count)
        else:
            self._tap_key = ""
            self._hotkey_keys = set(target) if isinstance(target, set) else {str(target)}
            self._tap_detector = None

        # Preferred backend: read evdev devices directly (works on GNOME Wayland + X11)
        evdev_msg = self._try_register_evdev(
            self._hotkey_keys, callback, hotkey_str, tap_count=tap_count
        )
        if evdev_msg is None:
            return None

        logger.info(
            "evdev hotkey backend unavailable (%s); falling back to pynput.",
            evdev_msg,
        )

        try:
            from pynput.keyboard import Listener

            self._pressed_keys = set()
            self._listener = Listener(
                on_press=self._on_press,
                on_release=self._on_release,
            )
            self._listener.daemon = True
            self._listener.start()

            logger.info("Global hotkey registered (pynput): %s", hotkey_str)
            return None

        except ImportError:
            msg = "pynput is not installed. Install it with: pip install pynput"
            logger.error(msg)
            return msg

        except Exception as exc:
            msg = (
                f"Failed to register global hotkey '{hotkey_str}': {exc}. "
                "This may happen on Wayland if the compositor does not "
                "allow input monitoring."
            )
            logger.error(msg)
            return msg

    def _try_register_evdev(
        self,
        keys: set[str],
        callback: Callable[[], None],
        hotkey_str: str,
        tap_count: int = 1,
    ) -> str | None:
        """Attempt to start the evdev backend."""
        try:
            from tuxvox.inline.evdev_input import EvdevHotkeyListener
        except Exception as exc:  # pragma: no cover - import guard
            return f"evdev module import failed: {exc}"

        if not EvdevHotkeyListener.is_available():
            return "no readable evdev keyboard devices"

        listener = EvdevHotkeyListener()
        ok, msg = listener.start(keys, callback, tap_count=tap_count)
        if not ok:
            return msg

        self._evdev = listener
        logger.info("Global hotkey registered (evdev): %s", hotkey_str)
        return None

    def unregister(self) -> None:
        """Stop the global listener and release resources."""
        with self._lock:
            if self._evdev is not None:
                try:
                    self._evdev.stop()
                except Exception as exc:
                    logger.debug("Error stopping evdev listener: %s", exc)
                self._evdev = None

            if self._listener is not None:
                try:
                    self._listener.stop()
                except Exception as exc:
                    logger.debug("Error stopping hotkey listener: %s", exc)
                self._listener = None
                logger.info("Global hotkey unregistered.")

            self._hotkey_mode = "combo"
            self._hotkey_keys = set()
            self._tap_key = ""
            self._tap_detector = None
            self._pressed_keys = set()
            self._callback = None
            self._registered_hotkey = None
            self._hotkey_fired = False

    def change_hotkey(self, new_hotkey_str: str) -> str | None:
        """Replace the current hotkey with a new one."""
        callback = self._callback
        if callback is None:
            msg = "No callback registered — cannot change hotkey."
            logger.warning(msg)
            return msg

        self.unregister()
        return self.register(new_hotkey_str, callback)

    @property
    def current_hotkey(self) -> str | None:
        """The currently registered hotkey string, or ``None``."""
        return self._registered_hotkey

    # ------------------------------------------------------------------
    # Listener callbacks (run on pynput thread)
    # ------------------------------------------------------------------

    def _matches_tap_target(self, key_side: str) -> bool:
        if key_side == self._tap_key:
            return True
        # Allow generic modifier target (e.g. "ctrl*2") to match either ctrl_l or ctrl_r
        if _SIDE_TO_GENERIC.get(key_side) == self._tap_key:
            return True
        return False

    def _on_press(self, key: Any) -> None:
        """Track pressed keys and fire callback when combo or tap triggers."""
        cb = None
        with self._lock:
            if self._hotkey_mode == "tap" and self._tap_detector is not None:
                norm = self._normalise_key(key, side_aware=True)
                is_target = self._matches_tap_target(norm)
                other_held = any(not self._matches_tap_target(k) for k in self._pressed_keys)
                self._pressed_keys.add(norm)
                self._tap_detector.on_key_down(is_target=is_target, other_keys_held=other_held)
            else:
                normalised = self._normalise_key(key, side_aware=False)
                self._pressed_keys.add(normalised)
                if (
                    self._hotkey_keys
                    and self._hotkey_keys.issubset(self._pressed_keys)
                    and not self._hotkey_fired
                ):
                    self._hotkey_fired = True
                    cb = self._callback
        if cb:
            try:
                cb()
            except Exception as exc:
                logger.error("Hotkey callback raised: %s", exc)

    def _on_release(self, key: Any) -> None:
        """Remove released key and check multi-tap completion."""
        cb = None
        with self._lock:
            if self._hotkey_mode == "tap" and self._tap_detector is not None:
                norm = self._normalise_key(key, side_aware=True)
                self._pressed_keys.discard(norm)
                if self._tap_detector.on_key_up(is_target=self._matches_tap_target(norm)):
                    cb = self._callback
            else:
                normalised = self._normalise_key(key, side_aware=False)
                self._pressed_keys.discard(normalised)
                if normalised in self._hotkey_keys:
                    self._hotkey_fired = False
        if cb:
            try:
                cb()
            except Exception as exc:
                logger.error("Hotkey callback raised: %s", exc)

    # ------------------------------------------------------------------
    # Parsing & normalisation
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_hotkey(hotkey_str: str) -> set[str] | None:
        """Convert a hotkey string into its canonical key-name set."""
        spec = parse_hotkey_spec(hotkey_str)
        if spec is None:
            return None
        _mode, target, _taps = spec
        if isinstance(target, set):
            return target
        return {target}

    @staticmethod
    def _normalise_key(key: Any, side_aware: bool = False) -> str:
        """Map a pynput key object to a canonical string name."""
        try:
            from pynput.keyboard import Key

            if side_aware:
                _KEY_MAP: dict[Any, str] = {
                    Key.cmd: "super_l",
                    Key.cmd_l: "super_l",
                    Key.cmd_r: "super_r",
                    Key.ctrl: "ctrl_l",
                    Key.ctrl_l: "ctrl_l",
                    Key.ctrl_r: "ctrl_r",
                    Key.alt: "alt_l",
                    Key.alt_l: "alt_l",
                    Key.alt_r: "alt_r",
                    Key.alt_gr: "alt_r",
                    Key.shift: "shift_l",
                    Key.shift_l: "shift_l",
                    Key.shift_r: "shift_r",
                }
            else:
                _KEY_MAP = {
                    Key.cmd: "super",
                    Key.cmd_l: "super",
                    Key.cmd_r: "super",
                    Key.ctrl: "ctrl",
                    Key.ctrl_l: "ctrl",
                    Key.ctrl_r: "ctrl",
                    Key.alt: "alt",
                    Key.alt_l: "alt",
                    Key.alt_r: "alt",
                    Key.alt_gr: "alt",
                    Key.shift: "shift",
                    Key.shift_l: "shift",
                    Key.shift_r: "shift",
                }

            _COMMON: dict[Any, str] = {
                Key.space: "space",
                Key.enter: "enter",
                Key.tab: "tab",
                Key.esc: "escape",
                Key.backspace: "backspace",
                Key.delete: "delete",
                Key.f1: "f1",
                Key.f2: "f2",
                Key.f3: "f3",
                Key.f4: "f4",
                Key.f5: "f5",
                Key.f6: "f6",
                Key.f7: "f7",
                Key.f8: "f8",
                Key.f9: "f9",
                Key.f10: "f10",
                Key.f11: "f11",
                Key.f12: "f12",
            }
            for attr, cname in (
                ("caps_lock", "caps_lock"),
                ("scroll_lock", "scroll_lock"),
                ("pause", "pause"),
                ("insert", "insert"),
                ("menu", "menu"),
            ):
                k = getattr(Key, attr, None)
                if k is not None:
                    _COMMON[k] = cname

            if key in _KEY_MAP:
                return _KEY_MAP[key]
            if key in _COMMON:
                return _COMMON[key]
        except ImportError:
            pass

        try:
            ch = key.char
            if ch is not None:
                return ch.lower()
        except AttributeError:
            pass

        return str(key).lower().replace("key.", "")

    @staticmethod
    def _check_conflicts(hotkey_str: str) -> str | None:
        """Return a warning message if *hotkey_str* matches a known OS combo shortcut."""
        spec = parse_hotkey_spec(hotkey_str)
        if spec is None or spec[0] != "combo":
            return None
        combo = spec[1]
        if not isinstance(combo, set):
            return None
        parts = frozenset(_SIDE_TO_GENERIC.get(p, p) for p in combo)
        if parts in _KNOWN_CONFLICTS:
            return (
                f"Warning: '{hotkey_str}' conflicts with a common system "
                f"shortcut. This may cause unexpected behaviour."
            )
        return None
