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

"""Curated Speech (Parakeet + Whisper) and AI (GGUF) model catalogs and storage manager.

All downloaded or imported models are managed under:
  - ``~/.local/share/tuxvox/models/speech-models/<Model Name>/``
  - ``~/.local/share/tuxvox/models/cleanup-models/<Model Name>/`` (Phase 2+)
"""

from __future__ import annotations

import os
import shutil
import tarfile
import tempfile
import threading
import urllib.request
from dataclasses import dataclass
from typing import Callable

from tuxvox import __version__
from tuxvox.logger import logger
from tuxvox.paths import get_cleanup_models_dir, get_speech_models_dir

_SHERPA_RELEASE_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"


@dataclass(frozen=True)
class SpeechModelSpec:
    """Metadata describing a curated ONNX speech-to-text model."""

    id: str
    name: str
    folder_name: str
    family: str  # "parakeet" | "whisper"
    backend: str  # "nemo_transducer_offline" | "nemo_parakeet_unified_online" | "whisper_offline"
    archive_url: str
    download_size_mb: int
    ram_mb: int
    min_ram_gb: float
    speed_label: str
    quality_stars: str
    language_mode: str  # "english_only" | "multilingual_selectable" | "multilingual_auto"
    languages_summary: str
    supports_true_streaming: bool
    supports_confidence: bool
    description: str


@dataclass(frozen=True)
class AIModelSpec:
    """Metadata describing a curated local GGUF AI cleanup model (Phase 2+)."""

    id: str
    name: str
    folder_name: str
    tier: str  # "thinking" | "fast" | "high_capacity"
    tier_label: str
    quant: str
    gguf_url: str
    gguf_filename: str
    download_size_mb: int
    min_ram_gb: float
    supports_thinking: bool
    description: str


# ---------------------------------------------------------------------------
# Curated Speech Model Catalog (Parakeet + Whisper via sherpa-onnx)
# ---------------------------------------------------------------------------

SPEECH_MODELS: dict[str, SpeechModelSpec] = {
    # ── Parakeet Family ──────────────────────────────────────────────────
    "parakeet-110m-en": SpeechModelSpec(
        id="parakeet-110m-en",
        name="Parakeet 110M (English)",
        folder_name="Parakeet 110M (English)",
        family="parakeet",
        backend="nemo_transducer_offline",
        archive_url=(
            f"{_SHERPA_RELEASE_BASE}/"
            "sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8.tar.bz2"
        ),
        download_size_mb=103,
        ram_mb=250,
        min_ram_gb=2.0,
        speed_label="Ultra Fast",
        quality_stars="★★★★☆",
        language_mode="english_only",
        languages_summary="English",
        supports_true_streaming=False,
        supports_confidence=False,
        description=(
            "Compact NVIDIA Parakeet TDT 110M English transducer (INT8). "
            "Extremely fast on CPU with native punctuation and capitalization."
        ),
    ),
    "parakeet-unified-0.6b-en": SpeechModelSpec(
        id="parakeet-unified-0.6b-en",
        name="Parakeet Unified 0.6B (English)",
        folder_name="Parakeet Unified 0.6B (English)",
        family="parakeet",
        backend="nemo_parakeet_unified_online",
        archive_url=(
            f"{_SHERPA_RELEASE_BASE}/"
            "sherpa-onnx-nemo-parakeet-unified-en-0.6b-int8-streaming-560ms.tar.bz2"
        ),
        download_size_mb=478,
        ram_mb=900,
        min_ram_gb=4.0,
        speed_label="Fast (True Streaming)",
        quality_stars="★★★★★",
        language_mode="english_only",
        languages_summary="English (Streaming + Offline)",
        supports_true_streaming=True,
        supports_confidence=False,
        description=(
            "NVIDIA Parakeet Unified 0.6B (INT8, 560ms streaming). Delivers true "
            "low-latency live streaming in Test Field plus full-utterance accuracy for Inline Mode."
        ),
    ),
    "parakeet-tdt-0.6b-v3": SpeechModelSpec(
        id="parakeet-tdt-0.6b-v3",
        name="Parakeet TDT 0.6B v3 (Multilingual INT8)",
        folder_name="Parakeet TDT 0.6B v3 (Multilingual)",
        family="parakeet",
        backend="nemo_transducer_offline",
        archive_url=(
            f"{_SHERPA_RELEASE_BASE}/" "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8.tar.bz2"
        ),
        download_size_mb=466,
        ram_mb=950,
        min_ram_gb=4.0,
        speed_label="Fast",
        quality_stars="★★★★★",
        language_mode="multilingual_auto",
        languages_summary="~25 European languages (Auto)",
        supports_true_streaming=False,
        supports_confidence=False,
        description=(
            "High-accuracy multilingual Parakeet TDT v3 (INT8) with automatic "
            "language detection across ~25 European languages and native punctuation."
        ),
    ),
    # ── Whisper Family ───────────────────────────────────────────────────
    "whisper-tiny": SpeechModelSpec(
        id="whisper-tiny",
        name="Whisper Tiny",
        folder_name="Whisper Tiny",
        family="whisper",
        backend="whisper_offline",
        archive_url=f"{_SHERPA_RELEASE_BASE}/sherpa-onnx-whisper-tiny.tar.bz2",
        download_size_mb=111,
        ram_mb=200,
        min_ram_gb=2.0,
        speed_label="Fastest",
        quality_stars="★★☆☆☆",
        language_mode="multilingual_selectable",
        languages_summary="Multilingual (99+ languages)",
        supports_true_streaming=False,
        supports_confidence=False,
        description=(
            "Smallest multilingual Whisper ONNX model. Ideal for older or "
            "low-RAM Linux machines when instant response matters most."
        ),
    ),
    "whisper-tiny.en": SpeechModelSpec(
        id="whisper-tiny.en",
        name="Whisper Tiny.en",
        folder_name="Whisper Tiny.en",
        family="whisper",
        backend="whisper_offline",
        archive_url=f"{_SHERPA_RELEASE_BASE}/sherpa-onnx-whisper-tiny.en.tar.bz2",
        download_size_mb=113,
        ram_mb=200,
        min_ram_gb=2.0,
        speed_label="Fastest",
        quality_stars="★★★☆☆",
        language_mode="english_only",
        languages_summary="English",
        supports_true_streaming=False,
        supports_confidence=False,
        description=(
            "English-specialized Whisper Tiny ONNX model. Slightly sharper "
            "English recognition than multilingual Tiny at the same tiny footprint."
        ),
    ),
    "whisper-base": SpeechModelSpec(
        id="whisper-base",
        name="Whisper Base",
        folder_name="Whisper Base",
        family="whisper",
        backend="whisper_offline",
        archive_url=f"{_SHERPA_RELEASE_BASE}/sherpa-onnx-whisper-base.tar.bz2",
        download_size_mb=198,
        ram_mb=350,
        min_ram_gb=4.0,
        speed_label="Fast",
        quality_stars="★★★☆☆",
        language_mode="multilingual_selectable",
        languages_summary="Multilingual (99+ languages)",
        supports_true_streaming=False,
        supports_confidence=False,
        description=(
            "Balanced everyday multilingual Whisper ONNX model. Runs smoothly "
            "on modest CPUs while handling clear dictation reliably."
        ),
    ),
    "whisper-small": SpeechModelSpec(
        id="whisper-small",
        name="Whisper Small",
        folder_name="Whisper Small",
        family="whisper",
        backend="whisper_offline",
        archive_url=f"{_SHERPA_RELEASE_BASE}/sherpa-onnx-whisper-small.tar.bz2",
        download_size_mb=610,
        ram_mb=650,
        min_ram_gb=8.0,
        speed_label="Balanced",
        quality_stars="★★★★☆",
        language_mode="multilingual_selectable",
        languages_summary="Multilingual (99+ languages)",
        supports_true_streaming=False,
        supports_confidence=False,
        description=(
            "Strong multilingual accuracy with moderate CPU latency. "
            "Recommended for systems with 8 GB+ RAM."
        ),
    ),
    "whisper-turbo": SpeechModelSpec(
        id="whisper-turbo",
        name="Whisper Large-v3-Turbo (Quantized)",
        folder_name="Whisper Large-v3-Turbo (Quantized)",
        family="whisper",
        backend="whisper_offline",
        archive_url=f"{_SHERPA_RELEASE_BASE}/sherpa-onnx-whisper-turbo.tar.bz2",
        download_size_mb=538,
        ram_mb=1400,
        min_ram_gb=12.0,
        speed_label="Moderate",
        quality_stars="★★★★★",
        language_mode="multilingual_selectable",
        languages_summary="Multilingual (99+ languages)",
        supports_true_streaming=False,
        supports_confidence=False,
        description=(
            "Quantized INT8 Whisper Large-v3-Turbo. Near-flagship multilingual "
            "accuracy at a fraction of full Large-v3 CPU latency (12 GB+ RAM recommended)."
        ),
    ),
}

DEFAULT_SPEECH_MODEL_ID: str = "whisper-base"

# Legacy model keys from TuxVox v0.1–v0.4 mapped non-destructively to curated IDs
LEGACY_MODEL_ALIASES: dict[str, str] = {
    "tiny": "whisper-tiny",
    "tiny.en": "whisper-tiny.en",
    "base": "whisper-base",
    "base.en": "whisper-base",
    "small": "whisper-small",
    "small.en": "whisper-small",
    "medium": "whisper-small",
    "large": "whisper-turbo",
    "large-v2": "whisper-turbo",
    "large-v3": "whisper-turbo",
    "turbo": "whisper-turbo",
}


def resolve_speech_model_id(model_key: str | None) -> str:
    """Resolve a configured or legacy speech model key to a curated catalog ID."""
    if not model_key:
        return DEFAULT_SPEECH_MODEL_ID
    if model_key in SPEECH_MODELS:
        return model_key
    mapped = LEGACY_MODEL_ALIASES.get(model_key)
    if mapped and mapped in SPEECH_MODELS:
        return mapped
    return DEFAULT_SPEECH_MODEL_ID


def get_speech_model_spec(model_key: str | None) -> SpeechModelSpec:
    """Return the :class:`SpeechModelSpec` for *model_key* (falling back safely)."""
    return SPEECH_MODELS[resolve_speech_model_id(model_key)]


# ---------------------------------------------------------------------------
# Curated Local AI Model Catalog (Phase 2 preview metadata — text-only Q4_K_M)
# ---------------------------------------------------------------------------

AI_MODELS: dict[str, AIModelSpec] = {
    # Thinking / Reasoning-Capable
    "lfm2.5-1.2b-thinking": AIModelSpec(
        id="lfm2.5-1.2b-thinking",
        name="LFM2.5-1.2B-Thinking",
        folder_name="LFM2.5-1.2B-Thinking",
        tier="thinking",
        tier_label="Thinking / Reasoning",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/LiquidAI/LFM2.5-1.2B-Thinking-GGUF/resolve/main/"
            "LFM2.5-1.2B-Thinking-Q4_K_M.gguf"
        ),
        gguf_filename="LFM2.5-1.2B-Thinking-Q4_K_M.gguf",
        download_size_mb=697,
        min_ram_gb=8.0,
        supports_thinking=True,
        description="Compact reasoning-capable model for careful grammar and STT error repair.",
    ),
    "deepseek-r1-distill-qwen-1.5b": AIModelSpec(
        id="deepseek-r1-distill-qwen-1.5b",
        name="DeepSeek-R1-Distill-Qwen-1.5B",
        folder_name="DeepSeek-R1-Distill-Qwen-1.5B",
        tier="thinking",
        tier_label="Thinking / Reasoning",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/unsloth/DeepSeek-R1-Distill-Qwen-1.5B-GGUF/resolve/main/"
            "DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf"
        ),
        gguf_filename="DeepSeek-R1-Distill-Qwen-1.5B-Q4_K_M.gguf",
        download_size_mb=1066,
        min_ram_gb=8.0,
        supports_thinking=True,
        description="Distilled reasoning model well-suited for tricky punctuation and restructuring.",
    ),
    "qwen3-1.7b": AIModelSpec(
        id="qwen3-1.7b",
        name="Qwen3-1.7B",
        folder_name="Qwen3-1.7B",
        tier="thinking",
        tier_label="Thinking / Reasoning",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/unsloth/Qwen3-1.7B-GGUF/resolve/main/" "Qwen3-1.7B-Q4_K_M.gguf"
        ),
        gguf_filename="Qwen3-1.7B-Q4_K_M.gguf",
        download_size_mb=1056,
        min_ram_gb=8.0,
        supports_thinking=True,
        description="Dual thinking / non-thinking local model balancing speed and accuracy.",
    ),
    # Fast Non-Thinking / Low-RAM
    "ibm-granite-4.0-nano-350m": AIModelSpec(
        id="ibm-granite-4.0-nano-350m",
        name="IBM Granite 4.0 Nano (350M)",
        folder_name="IBM Granite 4.0 Nano 350M",
        tier="fast",
        tier_label="Fast / Low-RAM",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/ibm-granite/granite-4.0-h-350m-GGUF/resolve/main/"
            "granite-4.0-h-350m-Q4_K_M.gguf"
        ),
        gguf_filename="granite-4.0-h-350m-Q4_K_M.gguf",
        download_size_mb=212,
        min_ram_gb=4.0,
        supports_thinking=False,
        description="Ultra-lightweight CPU model for near-instant proofreading on low-RAM devices.",
    ),
    "ibm-granite-4.0-nano-1b": AIModelSpec(
        id="ibm-granite-4.0-nano-1b",
        name="IBM Granite 4.0 Nano (1B)",
        folder_name="IBM Granite 4.0 Nano 1B",
        tier="fast",
        tier_label="Fast / Low-RAM",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/ibm-granite/granite-4.0-h-1b-GGUF/resolve/main/"
            "granite-4.0-h-1b-Q4_K_M.gguf"
        ),
        gguf_filename="granite-4.0-h-1b-Q4_K_M.gguf",
        download_size_mb=859,
        min_ram_gb=4.0,
        supports_thinking=False,
        description="Fast, disciplined non-thinking model tuned for concise instruction following.",
    ),
    "qwen3-0.6b": AIModelSpec(
        id="qwen3-0.6b",
        name="Qwen3-0.6B",
        folder_name="Qwen3-0.6B",
        tier="fast",
        tier_label="Fast / Low-RAM",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/" "Qwen3-0.6B-Q4_K_M.gguf"
        ),
        gguf_filename="Qwen3-0.6B-Q4_K_M.gguf",
        download_size_mb=378,
        min_ram_gb=4.0,
        supports_thinking=False,
        description="Very fast sub-billion parameter model for low-latency CPU cleanup.",
    ),
    "qwen3.5-0.8b": AIModelSpec(
        id="qwen3.5-0.8b",
        name="Qwen3.5-0.8B",
        folder_name="Qwen3.5-0.8B",
        tier="fast",
        tier_label="Fast / Low-RAM",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/"
            "Qwen3.5-0.8B-Q4_K_M.gguf"
        ),
        gguf_filename="Qwen3.5-0.8B-Q4_K_M.gguf",
        download_size_mb=508,
        min_ram_gb=4.0,
        supports_thinking=False,
        description="Compact next-gen Qwen text model for responsive local proofreading.",
    ),
    "gemma-3-1b": AIModelSpec(
        id="gemma-3-1b",
        name="Gemma 3-1B",
        folder_name="Gemma 3-1B",
        tier="fast",
        tier_label="Fast / Low-RAM",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/"
            "gemma-3-1b-it-Q4_K_M.gguf"
        ),
        gguf_filename="gemma-3-1b-it-Q4_K_M.gguf",
        download_size_mb=769,
        min_ram_gb=4.0,
        supports_thinking=False,
        description="Clean, natural-sounding text editing on CPU with low memory overhead.",
    ),
    # Higher-Capacity (16GB+ RAM Desktops)
    "qwen3.5-2b": AIModelSpec(
        id="qwen3.5-2b",
        name="Qwen3.5-2B",
        folder_name="Qwen3.5-2B",
        tier="high_capacity",
        tier_label="Higher-Capacity (16 GB+ RAM)",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/main/" "Qwen3.5-2B-Q4_K_M.gguf"
        ),
        gguf_filename="Qwen3.5-2B-Q4_K_M.gguf",
        download_size_mb=1222,
        min_ram_gb=16.0,
        supports_thinking=False,
        description="Stronger language fidelity and custom-prompt following for 16 GB+ desktops.",
    ),
    "lfm2.5-2.6b": AIModelSpec(
        id="lfm2.5-2.6b",
        name="LFM2.5-2.6B",
        folder_name="LFM2.5-2.6B",
        tier="high_capacity",
        tier_label="Higher-Capacity (16 GB+ RAM)",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/LiquidAI/LFM2.5-2.6B-GGUF/resolve/main/"
            "LFM2.5-2.6B-Q4_K_M.gguf"
        ),
        gguf_filename="LFM2.5-2.6B-Q4_K_M.gguf",
        download_size_mb=1597,
        min_ram_gb=16.0,
        supports_thinking=False,
        description="High-quality hybrid architecture with strong CPU throughput on 16 GB+ machines.",
    ),
    "ibm-granite-4.0-micro-3b": AIModelSpec(
        id="ibm-granite-4.0-micro-3b",
        name="IBM Granite 4.0 Micro (3B)",
        folder_name="IBM Granite 4.0 Micro 3B",
        tier="high_capacity",
        tier_label="Higher-Capacity (16 GB+ RAM)",
        quant="Q4_K_M",
        gguf_url=(
            "https://huggingface.co/ibm-granite/granite-4.0-micro-GGUF/resolve/main/"
            "granite-4.0-micro-Q4_K_M.gguf"
        ),
        gguf_filename="granite-4.0-micro-Q4_K_M.gguf",
        download_size_mb=2002,
        min_ram_gb=16.0,
        supports_thinking=False,
        description="Top-tier local proofreading and creative prompt adherence for 16 GB+ desktops.",
    ),
}


def is_valid_gguf_file(path: str) -> bool:
    """Return ``True`` if *path* is an existing file starting with the ``GGUF`` magic header."""
    if not path or not os.path.isfile(path):
        return False
    try:
        with open(path, "rb") as fh:
            return fh.read(4) == b"GGUF"
    except OSError:
        return False


def get_ai_model_display_name(model_id: str | None) -> str:
    """Return a clean human-readable display name for a curated or imported AI model ID."""
    if not model_id:
        return "None"
    if model_id in AI_MODELS:
        return AI_MODELS[model_id].name
    if model_id.startswith("local:"):
        return f"{model_id[6:]} (Imported)"
    return model_id


# ---------------------------------------------------------------------------
# Managed Model Storage & Downloader
# ---------------------------------------------------------------------------


class DownloadCancelledError(Exception):
    """Raised when a user cancels an active model download."""


def _find_matching_file(directory: str, patterns: list[str]) -> str | None:
    """Return the first matching file in *directory* (or one nested subdir)."""
    candidates: list[str] = []
    if not os.path.isdir(directory):
        return None

    for root, dirs, files in os.walk(directory):
        rel = os.path.relpath(root, directory)
        depth = 0 if rel == "." else rel.count(os.sep) + 1
        if depth > 2:
            dirs[:] = []
            continue
        for fname in sorted(files):
            candidates.append(os.path.join(root, fname))

    for pat in patterns:
        for path in candidates:
            low = os.path.basename(path).lower()
            if all(part in low for part in pat.split("*")):
                return path
    return None


def safe_extract_tar(
    archive_path: str,
    dest_dir: str,
    cancel_event: threading.Event | None = None,
) -> None:
    """Safely extract a tar archive into *dest_dir*, stripping a single top-level folder.

    Rejects absolute paths, ``..`` path traversal, and unsafe links.
    """
    os.makedirs(dest_dir, exist_ok=True)
    dest_real = os.path.realpath(dest_dir)

    with tarfile.open(archive_path, "r:*") as tar:
        members = tar.getmembers()
        # Determine if all non-empty paths share a common top-level directory
        top_dirs: set[str] = set()
        for m in members:
            cleaned = m.name.lstrip("./")
            if not cleaned:
                continue
            parts = cleaned.split("/", 1)
            top_dirs.add(parts[0])
        strip_prefix = len(top_dirs) == 1

        for member in members:
            if cancel_event and cancel_event.is_set():
                raise DownloadCancelledError("Extraction cancelled by user.")

            # Skip links and special device nodes for safety
            if member.issym() or member.islnk() or member.isdev():
                continue

            raw_name = member.name.lstrip("/")
            if raw_name.startswith("./"):
                raw_name = raw_name[2:]
            if not raw_name or raw_name == ".":
                continue

            parts = [p for p in raw_name.split("/") if p and p != "."]
            if any(p == ".." for p in parts):
                raise ValueError(f"Unsafe archive member path: {member.name}")

            if strip_prefix:
                parts = parts[1:]
                if not parts:
                    continue

            rel_path = os.path.join(*parts)
            target_path = os.path.realpath(os.path.join(dest_real, rel_path))
            if not (target_path == dest_real or target_path.startswith(dest_real + os.sep)):
                raise ValueError(f"Archive path escapes target directory: {member.name}")

            if member.isdir():
                os.makedirs(target_path, exist_ok=True)
            elif member.isfile():
                os.makedirs(os.path.dirname(target_path), exist_ok=True)
                src = tar.extractfile(member)
                if src is not None:
                    with src, open(target_path, "wb") as out:
                        shutil.copyfileobj(src, out, length=256 * 1024)


class ModelManager:
    """Manages installation, inspection, and removal of local speech & AI models."""

    def __init__(
        self,
        speech_root: str | None = None,
        cleanup_root: str | None = None,
    ) -> None:
        self._speech_root = speech_root
        self._cleanup_root = cleanup_root
        self._download_lock = threading.Lock()
        self._active_speech_downloads: set[str] = set()
        self._active_ai_downloads: set[str] = set()

    def is_speech_download_active(self, model_id: str) -> bool:
        """Return ``True`` if *model_id* currently has an active download in progress."""
        spec = get_speech_model_spec(model_id)
        with self._download_lock:
            return spec.id in self._active_speech_downloads

    def is_ai_download_active(self, model_id: str) -> bool:
        """Return ``True`` if AI *model_id* currently has an active download in progress."""
        with self._download_lock:
            return model_id in self._active_ai_downloads

    @property
    def speech_root(self) -> str:
        return self._speech_root or get_speech_models_dir()

    @property
    def cleanup_root(self) -> str:
        return self._cleanup_root or get_cleanup_models_dir()

    def speech_model_dir(self, model_id: str) -> str:
        """Return the managed directory for a speech model."""
        spec = get_speech_model_spec(model_id)
        return os.path.join(self.speech_root, spec.folder_name)

    def cleanup_model_dir(self, folder_name: str) -> str:
        """Return the managed directory for a local GGUF cleanup model (Phase 2+)."""
        return os.path.join(self.cleanup_root, folder_name)

    def resolve_speech_model_files(self, model_id: str) -> dict[str, str] | None:
        """Locate the ONNX files and ``tokens.txt`` for an installed speech model.

        Returns a dict of resolved file paths if all required files exist,
        otherwise ``None``.
        """
        spec = get_speech_model_spec(model_id)
        model_dir = self.speech_model_dir(spec.id)
        if not os.path.isdir(model_dir):
            return None

        tokens = _find_matching_file(model_dir, ["tokens.txt"])
        if not tokens:
            return None

        if spec.backend == "whisper_offline":
            encoder = _find_matching_file(model_dir, ["encoder*int8.onnx", "encoder*.onnx"])
            decoder = _find_matching_file(model_dir, ["decoder*int8.onnx", "decoder*.onnx"])
            if encoder and decoder:
                return {"encoder": encoder, "decoder": decoder, "tokens": tokens}
            return None

        if spec.backend in ("nemo_transducer_offline", "nemo_parakeet_unified_online"):
            encoder = _find_matching_file(model_dir, ["encoder*int8.onnx", "encoder*.onnx"])
            decoder = _find_matching_file(model_dir, ["decoder*int8.onnx", "decoder*.onnx"])
            joiner = _find_matching_file(model_dir, ["joiner*int8.onnx", "joiner*.onnx"])
            if encoder and decoder and joiner:
                return {
                    "encoder": encoder,
                    "decoder": decoder,
                    "joiner": joiner,
                    "tokens": tokens,
                }
            return None

        return None

    def is_speech_model_installed(self, model_id: str) -> bool:
        """Return ``True`` if all required files for *model_id* are present."""
        return self.resolve_speech_model_files(model_id) is not None

    def list_installed_speech_models(self) -> list[str]:
        """Return IDs of all curated speech models currently installed."""
        return [mid for mid in SPEECH_MODELS if self.is_speech_model_installed(mid)]

    def get_installed_size_mb(self, model_id: str) -> float:
        """Return disk space used by an installed speech model in megabytes."""
        model_dir = self.speech_model_dir(model_id)
        if not os.path.isdir(model_dir):
            return 0.0
        total = 0
        for root, _dirs, files in os.walk(model_dir):
            for fname in files:
                try:
                    total += os.path.getsize(os.path.join(root, fname))
                except OSError:
                    pass
        return round(total / (1024 * 1024), 1)

    def download_speech_model(
        self,
        model_id: str,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Download and extract a curated speech model into managed XDG storage.

        Args:
            model_id: Curated speech model ID.
            progress_callback: Optional ``(current_bytes, total_bytes, phase)``
                callback where ``phase`` is ``"downloading"`` or ``"extracting"``.
            cancel_event: Optional :class:`threading.Event` to abort cleanly.

        Returns:
            The destination directory path where the model was installed.
        """
        spec = get_speech_model_spec(model_id)
        with self._download_lock:
            if spec.id in self._active_speech_downloads:
                raise RuntimeError(f"'{spec.name}' is already downloading.")
            self._active_speech_downloads.add(spec.id)

        os.makedirs(self.speech_root, exist_ok=True)
        dest_dir = self.speech_model_dir(spec.id)

        logger.info("Downloading speech model '%s' from %s", spec.name, spec.archive_url)
        tmp_dir = tempfile.mkdtemp(prefix="tuxvox_dl_", dir=self.speech_root)
        archive_path = os.path.join(tmp_dir, "model.tar.bz2")
        extract_dir = os.path.join(tmp_dir, "extracted")

        try:
            if progress_callback:
                progress_callback(0, 0, "connecting")
            req = urllib.request.Request(
                spec.archive_url,
                headers={"User-Agent": f"TuxVox/{__version__}"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                total_header = resp.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
                downloaded = 0

                with open(archive_path, "wb") as out:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise DownloadCancelledError("Download cancelled by user.")
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress_callback:
                            progress_callback(downloaded, total_bytes, "downloading")

            if cancel_event and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled by user.")

            if progress_callback:
                progress_callback(1, 1, "extracting")
            logger.info("Extracting speech model '%s'...", spec.name)
            safe_extract_tar(archive_path, extract_dir, cancel_event=cancel_event)

            # Atomically replace destination directory
            if os.path.exists(dest_dir):
                shutil.rmtree(dest_dir)
            shutil.move(extract_dir, dest_dir)

            if not self.is_speech_model_installed(spec.id):
                shutil.rmtree(dest_dir, ignore_errors=True)
                raise RuntimeError(
                    f"Extracted archive for '{spec.name}' is missing required ONNX/tokens files."
                )

            logger.info("Speech model '%s' installed at %s", spec.name, dest_dir)
            return dest_dir

        except Exception:
            raise
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            with self._download_lock:
                self._active_speech_downloads.discard(spec.id)

    def delete_speech_model(self, model_id: str) -> bool:
        """Delete an installed speech model directory from managed storage."""
        model_dir = self.speech_model_dir(model_id)
        if os.path.isdir(model_dir):
            shutil.rmtree(model_dir)
            logger.info("Deleted speech model directory: %s", model_dir)
            return True
        return False

    # ── AI Cleanup Models (GGUF) ──────────────────────────────────────

    def _ai_folder_for_id(self, model_id: str) -> str | None:
        if not model_id:
            return None
        if model_id in AI_MODELS:
            return self.cleanup_model_dir(AI_MODELS[model_id].folder_name)
        if model_id.startswith("local:"):
            folder = model_id[6:].strip()
            if not folder or "/" in folder or "\\" in folder or folder in (".", ".."):
                return None
            root_real = os.path.realpath(self.cleanup_root)
            target = os.path.realpath(os.path.join(root_real, folder))
            if target.startswith(root_real + os.sep):
                return target
        return None

    def resolve_ai_model_path(self, model_id: str | None) -> str | None:
        """Return the path to the installed ``.gguf`` file for *model_id*, or ``None``."""
        if not model_id:
            return None
        folder = self._ai_folder_for_id(model_id)
        if not folder or not os.path.isdir(folder):
            return None
        if model_id in AI_MODELS:
            expected = os.path.join(folder, AI_MODELS[model_id].gguf_filename)
            if os.path.isfile(expected):
                return expected
        for fname in sorted(os.listdir(folder)):
            if fname.lower().endswith(".gguf"):
                candidate = os.path.join(folder, fname)
                if os.path.isfile(candidate):
                    return candidate
        return None

    def is_ai_model_installed(self, model_id: str | None) -> bool:
        """Return ``True`` if a ``.gguf`` file is installed for *model_id*."""
        return self.resolve_ai_model_path(model_id) is not None

    def get_ai_installed_size_mb(self, model_id: str) -> float:
        """Return disk space used by an installed AI GGUF model in megabytes."""
        path = self.resolve_ai_model_path(model_id)
        if not path:
            return 0.0
        try:
            return round(os.path.getsize(path) / (1024 * 1024), 1)
        except OSError:
            return 0.0

    def list_installed_ai_models(self) -> list[dict]:
        """List all installed curated and locally imported AI GGUF models."""
        results: list[dict] = []
        curated_folders: set[str] = set()

        for model_id, spec in AI_MODELS.items():
            curated_folders.add(spec.folder_name)
            path = self.resolve_ai_model_path(model_id)
            if path:
                results.append(
                    {
                        "id": model_id,
                        "name": spec.name,
                        "path": path,
                        "size_mb": self.get_ai_installed_size_mb(model_id),
                        "is_local": False,
                    }
                )

        if os.path.isdir(self.cleanup_root):
            for entry in sorted(os.listdir(self.cleanup_root)):
                if entry in curated_folders or entry.startswith("tuxvox_dl_"):
                    continue
                folder_path = os.path.join(self.cleanup_root, entry)
                if not os.path.isdir(folder_path):
                    continue
                local_id = f"local:{entry}"
                path = self.resolve_ai_model_path(local_id)
                if path:
                    results.append(
                        {
                            "id": local_id,
                            "name": f"{entry} (Imported)",
                            "path": path,
                            "size_mb": self.get_ai_installed_size_mb(local_id),
                            "is_local": True,
                        }
                    )

        return results

    def download_ai_model(
        self,
        model_id: str,
        progress_callback: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> str:
        """Download a curated ``.gguf`` model into ``cleanup-models/<Model Name>/``."""
        if model_id not in AI_MODELS:
            raise ValueError(f"Unknown curated AI model ID: {model_id}")
        spec = AI_MODELS[model_id]
        with self._download_lock:
            if model_id in self._active_ai_downloads:
                raise RuntimeError(f"'{spec.name}' is already downloading.")
            self._active_ai_downloads.add(model_id)

        os.makedirs(self.cleanup_root, exist_ok=True)
        dest_dir = self.cleanup_model_dir(spec.folder_name)
        dest_file = os.path.join(dest_dir, spec.gguf_filename)

        logger.info("Downloading AI model '%s' from %s", spec.name, spec.gguf_url)
        tmp_dir = tempfile.mkdtemp(prefix="tuxvox_dl_", dir=self.cleanup_root)
        part_path = os.path.join(tmp_dir, spec.gguf_filename + ".part")

        try:
            if progress_callback:
                progress_callback(0, 0, "connecting")
            req = urllib.request.Request(
                spec.gguf_url,
                headers={"User-Agent": f"TuxVox/{__version__}"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                total_header = resp.headers.get("Content-Length")
                total_bytes = int(total_header) if total_header and total_header.isdigit() else 0
                downloaded = 0

                with open(part_path, "wb") as out:
                    while True:
                        if cancel_event and cancel_event.is_set():
                            raise DownloadCancelledError("Download cancelled by user.")
                        chunk = resp.read(256 * 1024)
                        if not chunk:
                            break
                        out.write(chunk)
                        downloaded += len(chunk)
                        if progress_callback:
                            progress_callback(downloaded, total_bytes, "downloading")

            if cancel_event and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled by user.")

            if progress_callback:
                progress_callback(1, 1, "verifying")
            if not is_valid_gguf_file(part_path):
                raise ValueError(f"Downloaded file for '{spec.name}' is not a valid GGUF binary.")

            os.makedirs(dest_dir, exist_ok=True)
            if os.path.exists(dest_file):
                os.remove(dest_file)
            shutil.move(part_path, dest_file)
            logger.info("AI model '%s' installed at %s", spec.name, dest_file)
            return dest_file
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            with self._download_lock:
                self._active_ai_downloads.discard(model_id)

    def import_local_gguf(
        self,
        source_path: str,
        display_name: str | None = None,
    ) -> tuple[str, str]:
        """Copy a local ``.gguf`` file cleanly into ``cleanup-models/<Name>/``.

        Returns:
            ``(model_id, display_name)`` where ``model_id`` is ``"local:<folder>"``.
        """
        if not source_path or not source_path.lower().endswith(".gguf"):
            raise ValueError("Please choose a file with the .gguf extension.")
        if not is_valid_gguf_file(source_path):
            raise ValueError("Selected file does not have a valid GGUF header.")

        basename = os.path.basename(source_path)
        stem = os.path.splitext(basename)[0]
        raw_folder = (display_name or stem).strip()
        # Sanitize folder name safely
        safe_folder = "".join(
            ch if (ch.isalnum() or ch in (" ", "-", "_", ".")) else "_" for ch in raw_folder
        ).strip(" .")
        if not safe_folder:
            safe_folder = "Imported Model"

        curated_names = {s.folder_name for s in AI_MODELS.values()}
        os.makedirs(self.cleanup_root, exist_ok=True)

        candidate = safe_folder
        suffix = 2
        while candidate in curated_names or os.path.exists(self.cleanup_model_dir(candidate)):
            candidate = f"{safe_folder} ({suffix})"
            suffix += 1

        dest_dir = self.cleanup_model_dir(candidate)
        dest_file = os.path.join(dest_dir, basename)
        tmp_dir = tempfile.mkdtemp(prefix="tuxvox_dl_", dir=self.cleanup_root)
        staged = os.path.join(tmp_dir, basename)

        try:
            shutil.copy2(source_path, staged)
            os.makedirs(dest_dir, exist_ok=True)
            shutil.move(staged, dest_file)
            logger.info("Imported local GGUF model to %s", dest_file)
            return f"local:{candidate}", f"{candidate} (Imported)"
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    def delete_ai_model(self, model_id: str) -> bool:
        """Delete an installed curated or imported AI model directory."""
        folder = self._ai_folder_for_id(model_id)
        if folder and os.path.isdir(folder):
            shutil.rmtree(folder)
            logger.info("Deleted AI model directory: %s", folder)
            return True
        return False


def evaluate_ram_suitability(min_ram_gb: float, system_ram_gb: float) -> tuple[str, str]:
    """Classify a model's RAM suitability for the host system.

    Returns:
        ``(level, label)`` where ``level`` is ``"recommended"``,
        ``"compatible"``, or ``"heavy"``.
    """
    if system_ram_gb >= min_ram_gb * 2.0:
        return "recommended", "Great fit"
    if system_ram_gb >= min_ram_gb:
        return "compatible", "Compatible"
    return "heavy", f"Needs {min_ram_gb:.0f} GB+ RAM"
