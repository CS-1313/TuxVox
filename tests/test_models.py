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

"""Unit tests for XDG paths, ModelManager, and curated Speech/AI catalogs."""

import io
import os
import tarfile
import tempfile
from unittest.mock import patch

import pytest

from tuxvox.models import (
    AI_MODELS,
    SPEECH_MODELS,
    ModelManager,
    evaluate_ram_suitability,
    get_ai_model_display_name,
    is_valid_gguf_file,
    resolve_speech_model_id,
    safe_extract_tar,
)
from tuxvox.paths import (
    get_cleanup_models_dir,
    get_config_dir,
    get_speech_models_dir,
)


def test_xdg_paths_respect_environment_vars():
    with patch.dict(
        os.environ,
        {
            "XDG_CONFIG_HOME": "/tmp/tv_cfg",
            "XDG_DATA_HOME": "/tmp/tv_data",
        },
    ):
        assert get_config_dir() == "/tmp/tv_cfg/tuxvox"
        assert get_speech_models_dir() == "/tmp/tv_data/tuxvox/models/speech-models"
        assert get_cleanup_models_dir() == "/tmp/tv_data/tuxvox/models/cleanup-models"


def test_curated_catalogs_cover_parakeet_whisper_and_ai_tiers():
    parakeet_ids = [m.id for m in SPEECH_MODELS.values() if m.family == "parakeet"]
    whisper_ids = [m.id for m in SPEECH_MODELS.values() if m.family == "whisper"]
    assert len(parakeet_ids) == 3
    assert len(whisper_ids) == 5
    assert SPEECH_MODELS["parakeet-unified-0.6b-en"].supports_true_streaming is True
    assert SPEECH_MODELS["parakeet-tdt-0.6b-v3"].language_mode == "multilingual_auto"
    assert SPEECH_MODELS["whisper-tiny.en"].language_mode == "english_only"
    assert SPEECH_MODELS["whisper-base"].language_mode == "multilingual_selectable"

    ai_tiers = {m.tier for m in AI_MODELS.values()}
    assert ai_tiers == {"thinking", "fast", "high_capacity"}


def test_resolve_speech_model_id_legacy_aliases():
    assert resolve_speech_model_id("base") == "whisper-base"
    assert resolve_speech_model_id("tiny") == "whisper-tiny"
    assert resolve_speech_model_id("large-v3") == "whisper-turbo"
    assert resolve_speech_model_id("parakeet-110m-en") == "parakeet-110m-en"
    assert resolve_speech_model_id("unknown-id") == "whisper-base"


def test_model_manager_prefers_int8_onnx_and_deletes_cleanly():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = ModelManager(speech_root=tmpdir)
        assert mgr.is_speech_model_installed("whisper-base") is False

        model_dir = mgr.speech_model_dir("whisper-base")
        os.makedirs(model_dir, exist_ok=True)
        for fname in [
            "base-encoder.onnx",
            "base-encoder.int8.onnx",
            "base-decoder.onnx",
            "base-decoder.int8.onnx",
            "base-tokens.txt",
        ]:
            with open(os.path.join(model_dir, fname), "wb") as f:
                f.write(b"0" * 1024)

        resolved = mgr.resolve_speech_model_files("whisper-base")
        assert resolved is not None
        assert resolved["encoder"].endswith("base-encoder.int8.onnx")
        assert resolved["decoder"].endswith("base-decoder.int8.onnx")
        assert resolved["tokens"].endswith("base-tokens.txt")
        assert mgr.is_speech_model_installed("whisper-base") is True
        assert mgr.get_installed_size_mb("whisper-base") >= 0.0

        assert mgr.delete_speech_model("whisper-base") is True
        assert mgr.is_speech_model_installed("whisper-base") is False


def test_model_manager_resolves_parakeet_transducer_files():
    with tempfile.TemporaryDirectory() as tmpdir:
        mgr = ModelManager(speech_root=tmpdir)
        model_dir = mgr.speech_model_dir("parakeet-110m-en")
        os.makedirs(model_dir, exist_ok=True)
        for fname in [
            "encoder.int8.onnx",
            "decoder.int8.onnx",
            "joiner.int8.onnx",
            "tokens.txt",
        ]:
            with open(os.path.join(model_dir, fname), "wb") as f:
                f.write(b"data")

        resolved = mgr.resolve_speech_model_files("parakeet-110m-en")
        assert resolved is not None
        assert set(resolved.keys()) == {"encoder", "decoder", "joiner", "tokens"}


def test_safe_extract_tar_strips_top_dir_and_blocks_traversal():
    with tempfile.TemporaryDirectory() as tmpdir:
        good_tar = os.path.join(tmpdir, "good.tar.bz2")
        with tarfile.open(good_tar, "w:bz2") as tf:
            payload = b"hello tokens"
            info = tarfile.TarInfo("top_folder/tokens.txt")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

        dest = os.path.join(tmpdir, "out")
        safe_extract_tar(good_tar, dest)
        assert os.path.isfile(os.path.join(dest, "tokens.txt"))

        bad_tar = os.path.join(tmpdir, "bad.tar.bz2")
        with tarfile.open(bad_tar, "w:bz2") as tf:
            payload = b"evil"
            info = tarfile.TarInfo("../../escape.txt")
            info.size = len(payload)
            tf.addfile(info, io.BytesIO(payload))

        with pytest.raises(ValueError, match="Unsafe archive member path"):
            safe_extract_tar(bad_tar, os.path.join(tmpdir, "bad_out"))


def test_evaluate_ram_suitability():
    assert evaluate_ram_suitability(4.0, 16.0)[0] == "recommended"
    assert evaluate_ram_suitability(4.0, 6.0)[0] == "compatible"
    level, label = evaluate_ram_suitability(12.0, 8.0)
    assert level == "heavy"
    assert label == "Rec. 12 GB+ RAM"


def test_ai_catalog_urls_and_local_gguf_import():
    assert len(AI_MODELS) == 10
    assert "qwen3-0.6b" not in AI_MODELS
    assert "qwen3-1.7b" not in AI_MODELS
    assert "qwen3.5-0.8b" in AI_MODELS
    assert "qwen3.5-2b" in AI_MODELS
    assert "qwen3.5-4b" in AI_MODELS
    for spec in AI_MODELS.values():
        assert spec.gguf_url.startswith("https://huggingface.co/")
        assert spec.gguf_filename.endswith(".gguf")

    with tempfile.TemporaryDirectory() as tmpdir:
        src_dir = os.path.join(tmpdir, "src")
        cleanup_dir = os.path.join(tmpdir, "cleanup")
        os.makedirs(src_dir, exist_ok=True)

        # Invalid GGUF header should be rejected
        bad_file = os.path.join(src_dir, "bad.gguf")
        with open(bad_file, "wb") as f:
            f.write(b"NOT_GGUF_DATA")
        assert is_valid_gguf_file(bad_file) is False

        mgr = ModelManager(cleanup_root=cleanup_dir)
        with pytest.raises(ValueError, match="valid GGUF"):
            mgr.import_local_gguf(bad_file)

        # Valid GGUF header imports cleanly into cleanup-models/<Name>/
        good_file = os.path.join(src_dir, "MyCustomModel-Q4_K_M.gguf")
        with open(good_file, "wb") as f:
            f.write(b"GGUF\x03\x00\x00\x00" + b"\x00" * 1024)
        assert is_valid_gguf_file(good_file) is True

        model_id, display = mgr.import_local_gguf(good_file)
        assert model_id.startswith("local:")
        assert "(Imported)" in display
        assert get_ai_model_display_name(model_id) == display
        assert mgr.is_ai_model_installed(model_id) is True

        installed = mgr.list_installed_ai_models()
        assert len(installed) == 1
        assert installed[0]["id"] == model_id
        assert installed[0]["is_local"] is True

        assert mgr.delete_ai_model(model_id) is True
        assert mgr.is_ai_model_installed(model_id) is False


def test_download_speech_model_phases_and_active_guard(monkeypatch):
    """Whisper Base download emits connecting/downloading/extracting and guards duplicates."""
    import urllib.request

    with tempfile.TemporaryDirectory() as tmpdir:
        # Build a tiny valid Whisper Base tar.bz2 archive in memory
        archive_buf = io.BytesIO()
        with tarfile.open(fileobj=archive_buf, mode="w:bz2") as tf:
            for fname in (
                "sherpa-onnx-whisper-base/base-encoder.int8.onnx",
                "sherpa-onnx-whisper-base/base-decoder.int8.onnx",
                "sherpa-onnx-whisper-base/base-tokens.txt",
            ):
                data = b"dummy-onnx-data"
                info = tarfile.TarInfo(fname)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        archive_bytes = archive_buf.getvalue()

        mgr = ModelManager(speech_root=os.path.join(tmpdir, "speech"))
        phases: list[str] = []
        active_during_open: list[bool] = []
        duplicate_blocked: list[bool] = []

        class FakeResp:
            headers = {"Content-Length": str(len(archive_bytes))}

            def __init__(self) -> None:
                self._bio = io.BytesIO(archive_bytes)

            def read(self, n: int = -1) -> bytes:
                return self._bio.read(n)

            def __enter__(self):
                active_during_open.append(mgr.is_speech_download_active("whisper-base"))
                try:
                    mgr.download_speech_model("whisper-base")
                except RuntimeError as exc:
                    if "already downloading" in str(exc):
                        duplicate_blocked.append(True)
                return self

            def __exit__(self, *args):
                return False

        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=60: FakeResp())

        dest = mgr.download_speech_model(
            "whisper-base",
            progress_callback=lambda cur, tot, phase: phases.append(phase),
        )
        assert os.path.isdir(dest)
        assert mgr.is_speech_model_installed("whisper-base") is True
        assert mgr.is_speech_download_active("whisper-base") is False
        assert active_during_open == [True]
        assert duplicate_blocked == [True]
        assert phases[0] == "connecting"
        assert "downloading" in phases
        assert phases[-1] == "extracting"
