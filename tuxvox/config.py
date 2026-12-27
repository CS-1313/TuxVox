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

"""TuxVox configuration persistence module.

Reads and writes application settings as JSON, with thread-safe access,
deep-copied defaults, non-destructive migrations, and forward-compatible
North-Star schema keys for Phases 1–3.
"""

from __future__ import annotations

import copy
import json
import os
import threading
from typing import Any

from tuxvox.logger import logger
from tuxvox.models import DEFAULT_SPEECH_MODEL_ID, LEGACY_MODEL_ALIASES, SPEECH_MODELS
from tuxvox.paths import get_config_dir, get_config_file

# ---------------------------------------------------------------------------
# Default settings path — follows the XDG Base Directory Specification
# ---------------------------------------------------------------------------

_CONFIG_DIR: str = get_config_dir()
_CONFIG_FILE: str = get_config_file()

DEFAULT_BROOM_SYSTEM_PROMPT: str = (
    "Fix spelling, grammar, punctuation, and speech-to-text errors in the user's "
    'text (such as stray mid-sentence periods or misheard words like "uh" instead '
    'of "a"). Keep the original meaning without rephrasing, and keep all emojis '
    "intact. If nothing needs fixing, return the original text unchanged.\n\n"
    "**IMPORTANT:** Output ONLY the final text itself. Your only role is to "
    "proofread the USER's text. Provide no introduction, no commentary, no "
    "quotation marks, and no leading reply. **Only provide the final text.**"
)

DEFAULT_CUSTOM_SYSTEM_PROMPT: str = (
    "**IMPORTANT:** Output ONLY the final text itself. Your only role is to "
    "reprocess the USER's text with the given system instruction. Provide no "
    "introduction, no commentary, no quotation marks, and no leading reply. "
    "**Only provide the final text.**"
)

# ---------------------------------------------------------------------------
# Defaults (North-Star schema supporting Phases 1, 2, and 3)
# ---------------------------------------------------------------------------

_DEFAULTS: dict[str, Any] = {
    # Phase 1 — Unified Speech Engine & Dictation Settings
    "model": DEFAULT_SPEECH_MODEL_ID,
    "language": "auto",
    "microphone": "default",
    "dictation_mode": "live_streaming",  # "live_streaming" | "transcribe_on_stop"
    "auto_stop_silence": False,
    "silence_duration_sec": 2.0,
    "silence_rms_threshold": 0.015,
    "speech_memory_lifecycle": "cold_start",  # "cold_start" | "keep_warm"
    "speech_idle_timeout_sec": 300,
    "punctuation": True,
    "paragraph_mode": True,
    # History & Diagnostics
    "save_history": False,
    "history_path": os.path.expanduser("~/Documents/TuxVox"),
    "diagnostic_logs": False,
    "session_log_expanded": None,  # None = auto (open when Local AI ON, collapsed when OFF)
    # Inline Mode & background keys
    "inline_mode": False,
    "global_hotkey": "ctrl+shift+l",
    "inline_wayland_permission_granted": False,
    "background_on_close": True,
    "has_completed_onboarding": False,
    # Custom Catchwords (3 starter examples for fresh configs)
    "catchwords_mode": False,
    "catchwords": [
        {"phrase": "colon", "replacement": ":", "enabled": True},
        {"phrase": "exclamation point", "replacement": "!", "enabled": True},
        {"phrase": "question mark", "replacement": "?", "enabled": True},
    ],
    # Phase 2 & 3 — Opt-In Experimental Local AI Cleaning Schema
    "ai_cleaning_enabled": False,
    "ai_model": "",
    "ai_memory_lifecycle": "cold_start",  # "cold_start" | "keep_warm"
    "ai_idle_timeout_sec": 300,
    "ai_resource_guardrail": "smart",  # "smart" | "safe" | "none"
    "ai_auto_groom": False,
    "ai_broom_profile": {
        "temperature": 0.2,
        "similarity_threshold": 0.70,
        "thinking_mode": False,
        "context_window": 2048,
        "timeout_sec": 120,
        "system_prompt": DEFAULT_BROOM_SYSTEM_PROMPT,
        "proofreading_scope": "sentence",  # "sentence" | "whole"
        "sentence_review_mode": "auto",  # "auto" | "granular"
        "advanced_enabled": False,
        "advanced": {
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.1,
            "max_tokens": 0,
            "threads": 0,
        },
    },
    "ai_custom_prompts_profile": {
        "temperature": 0.6,
        "similarity_threshold": 0.0,
        "thinking_mode": False,
        "context_window": 2048,
        "timeout_sec": 120,
        "strip_commentary": True,
        "system_prompt_suffix": DEFAULT_CUSTOM_SYSTEM_PROMPT,
        "advanced_enabled": False,
        "advanced": {
            "top_p": 0.95,
            "top_k": 40,
            "min_p": 0.05,
            "repeat_penalty": 1.1,
            "max_tokens": 0,
            "threads": 0,
        },
    },
    "custom_prompts": [
        {
            "title": "Emojify",
            "prompt": (
                "Add 2 well-placed emojis in relevant spots in the user's text. "
                "Keep all existing words and punctuation the exact same."
            ),
        },
    ],
}


def _deep_merge(defaults: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge *overrides* onto a deep copy of *defaults*."""
    merged = copy.deepcopy(defaults)
    for key, value in overrides.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


# ---------------------------------------------------------------------------
# Config class
# ---------------------------------------------------------------------------


class Config:
    """Thread-safe, JSON-backed application configuration.

    Settings are kept in memory as a plain ``dict`` and persisted to
    ``~/.config/tuxvox/settings.json`` (or the ``XDG_CONFIG_HOME``
    equivalent).
    """

    def __init__(self) -> None:
        """Create a new Config instance with deep-copied default values."""
        self._lock = threading.Lock()
        self._data: dict[str, Any] = copy.deepcopy(_DEFAULTS)
        self._path: str = _CONFIG_FILE

    # -- persistence --------------------------------------------------------

    def load(self) -> None:
        """Load settings from the JSON config file.

        Falls back to built-in defaults when the file is missing,
        unreadable, or contains invalid JSON. Applies non-destructive
        migrations for legacy TuxVox settings.
        """
        with self._lock:
            if not os.path.isfile(self._path):
                logger.info("Config file not found at %s — using defaults.", self._path)
                self._data = copy.deepcopy(_DEFAULTS)
                return

            try:
                with open(self._path, "r", encoding="utf-8") as fh:
                    loaded: dict[str, Any] = json.load(fh)

                if not isinstance(loaded, dict):
                    raise ValueError("Config root must be a JSON object.")

                merged = _deep_merge(_DEFAULTS, loaded)

                # Migrate legacy inline-mode keys if upgrading from an older config
                if "inline_mode" not in loaded:
                    if loaded.get("experimental_mode") and loaded.get("output_mode") == "inline":
                        merged["inline_mode"] = True
                merged.pop("experimental_mode", None)
                merged.pop("output_mode", None)

                # Migrate legacy Whisper model keys non-destructively to curated ONNX IDs
                raw_model = merged.get("model")
                if raw_model not in SPEECH_MODELS:
                    if raw_model in LEGACY_MODEL_ALIASES:
                        migrated = LEGACY_MODEL_ALIASES[raw_model]
                        logger.info("Migrated legacy model '%s' -> '%s'.", raw_model, migrated)
                        merged["model"] = migrated
                    else:
                        logger.warning(
                            "Unknown model '%s' in config — defaulting to '%s'.",
                            raw_model,
                            DEFAULT_SPEECH_MODEL_ID,
                        )
                        merged["model"] = DEFAULT_SPEECH_MODEL_ID

                # Drop retired legacy visual-cadence / confidence keys cleanly
                merged.pop("streaming_speed", None)
                merged.pop("show_confidence", None)
                merged.pop("confidence_threshold", None)

                self._data = merged
                logger.info("Configuration loaded from %s.", self._path)
            except (json.JSONDecodeError, OSError, ValueError) as exc:
                logger.warning("Failed to read config (%s) — using defaults.", exc)
                self._data = copy.deepcopy(_DEFAULTS)

    def save(self) -> None:
        """Persist the current settings to the JSON config file.

        Creates parent directories if they do not exist.
        """
        with self._lock:
            try:
                os.makedirs(os.path.dirname(self._path), exist_ok=True)
                with open(self._path, "w", encoding="utf-8") as fh:
                    json.dump(self._data, fh, indent=2)
                logger.debug("Configuration saved to %s.", self._path)
            except OSError as exc:
                logger.error("Unable to save config: %s", exc)

    # -- accessors ----------------------------------------------------------

    def get(self, key: str, default: Any = None) -> Any:
        """Retrieve a single setting value.

        Args:
            key: The setting name.
            default: Value to return if *key* is not present.
        """
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        """Update a setting and immediately persist the change."""
        with self._lock:
            self._data[key] = value
            logger.debug("Config key '%s' set to %r.", key, value)

        # save() acquires the lock internally, so release first.
        self.save()
