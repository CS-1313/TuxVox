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

"""TuxVox system information and model recommendation module.

Detects hardware capabilities via ``psutil`` and suggests the most appropriate
ONNX speech model for the current machine.
"""

from __future__ import annotations

import psutil

from tuxvox.logger import logger
from tuxvox.models import (
    SPEECH_MODELS,
    evaluate_ram_suitability,
    resolve_speech_model_id,
)

# ---------------------------------------------------------------------------
# Model metadata (derived from the curated Speech Model Catalog)
# ---------------------------------------------------------------------------


def _build_model_info() -> dict[str, dict[str, str]]:
    info: dict[str, dict[str, str]] = {}
    for model_id, spec in SPEECH_MODELS.items():
        ram_str = f"~{spec.ram_mb / 1000:.1f} GB" if spec.ram_mb >= 1000 else f"~{spec.ram_mb} MB"
        info[model_id] = {
            "name": spec.name,
            "display_name": f"{spec.name} — {spec.speed_label}",
            "internal_name": spec.id,
            "family": spec.family,
            "speed_label": spec.speed_label,
            "accuracy_stars": spec.quality_stars,
            "ram_usage": ram_str,
            "download_size": f"{spec.download_size_mb} MB",
            "languages": spec.languages_summary,
            "description": spec.description,
        }
    return info


MODEL_INFO: dict[str, dict[str, str]] = _build_model_info()


# ---------------------------------------------------------------------------
# System detection
# ---------------------------------------------------------------------------


def get_system_info() -> dict[str, float | int]:
    """Detect basic hardware characteristics.

    Returns:
        A dict with keys ``ram_gb`` (float) and ``cpu_cores`` (int).
    """
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    cpu_cores = psutil.cpu_count(logical=True) or 1

    logger.debug("System info: %.1f GB RAM, %d CPU cores.", ram_gb, cpu_cores)
    return {"ram_gb": ram_gb, "cpu_cores": cpu_cores}


# ---------------------------------------------------------------------------
# Model recommendation
# ---------------------------------------------------------------------------


def recommend_model(ram_gb: float, cpu_cores: int) -> tuple[str, str]:
    """Suggest a curated ONNX speech model based on available hardware.

    Args:
        ram_gb: Total physical RAM in gigabytes.
        cpu_cores: Number of logical CPU cores.

    Returns:
        A ``(model_id, explanation)`` tuple where *model_id* matches
        a key in :data:`SPEECH_MODELS` / :data:`MODEL_INFO`.
    """
    if ram_gb < 4 or cpu_cores < 4:
        model = "whisper-tiny"
        reason = (
            f"With {ram_gb:.1f} GB of RAM and {cpu_cores} cores, Whisper Tiny "
            "(or Parakeet 110M for English-only) is the lightest choice to avoid "
            "memory pressure while keeping dictation responsive."
        )
    elif ram_gb < 16 or cpu_cores < 8:
        model = "whisper-base"
        reason = (
            f"{ram_gb:.1f} GB RAM and {cpu_cores} cores comfortably run Whisper Base "
            "for multilingual dictation, or Parakeet Unified 0.6B for fast true-streaming English."
        )
    else:
        model = "parakeet-unified-0.6b-en"
        reason = (
            f"With {ram_gb:.1f} GB RAM and {cpu_cores} cores, Parakeet Unified 0.6B "
            "provides top-tier live streaming English accuracy (or choose Whisper Small / "
            "Parakeet TDT 0.6B v3 for multilingual dictation)."
        )

    logger.info("Recommended model: %s (%s).", model, reason)
    return model, reason


# ---------------------------------------------------------------------------
# Model descriptions
# ---------------------------------------------------------------------------


def get_model_description(model_name: str) -> str:
    """Return a human-readable description for a speech model.

    Accepts both curated IDs (e.g. ``'whisper-base'``, ``'parakeet-110m-en'``)
    and legacy keys (e.g. ``'base'``).
    """
    info = MODEL_INFO.get(model_name)
    if info is None:
        resolved = resolve_speech_model_id(model_name)
        if resolved != model_name and model_name in (
            "tiny",
            "tiny.en",
            "base",
            "small",
            "medium",
            "large",
            "large-v2",
            "large-v3",
            "turbo",
        ):
            info = MODEL_INFO.get(resolved)
    if info is None:
        logger.warning("Unknown model name: %r", model_name)
        return f"No description available for model '{model_name}'."
    return info["description"]


__all__ = [
    "MODEL_INFO",
    "evaluate_ram_suitability",
    "get_model_description",
    "get_system_info",
    "recommend_model",
]
