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

"""XDG-compliant directory and path helpers for TuxVox.

All user configuration lives under ``$XDG_CONFIG_HOME/tuxvox`` and all
downloaded or locally imported models live under
``$XDG_DATA_HOME/tuxvox/models/`` (``speech-models/`` and ``cleanup-models/``).
"""

from __future__ import annotations

import os
from pathlib import Path


def get_config_dir() -> str:
    """Return the TuxVox configuration directory (default: ``~/.config/tuxvox``)."""
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return os.path.join(base, "tuxvox")


def get_config_file() -> str:
    """Return the full path to ``settings.json``."""
    return os.path.join(get_config_dir(), "settings.json")


def get_data_dir() -> str:
    """Return the TuxVox data directory (default: ``~/.local/share/tuxvox``)."""
    base = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return os.path.join(base, "tuxvox")


def get_models_dir() -> str:
    """Return the root managed models directory."""
    return os.path.join(get_data_dir(), "models")


def get_speech_models_dir() -> str:
    """Return the managed directory for ONNX speech recognition models."""
    return os.path.join(get_models_dir(), "speech-models")


def get_cleanup_models_dir() -> str:
    """Return the managed directory for local GGUF AI cleanup models (Phase 2+)."""
    return os.path.join(get_models_dir(), "cleanup-models")


def get_repo_root() -> str:
    """Return the root directory of the TuxVox installation/repository."""
    return str(Path(__file__).resolve().parent.parent)
