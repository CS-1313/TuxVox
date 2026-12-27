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

"""Unit tests for TuxVox core modules.

Tests cover configuration persistence and migrations, logger redaction,
system info recommendation logic, contraction-safe punctuation stripping,
Catchwords, Whisper 30s audio chunking, resampling, and Cold Start vs
Keep Warm speech model lifecycle.
"""

import json
import os
import tempfile
from unittest import mock

import numpy as np
import pytest

# ──────────────────────────────────────────────────────────────────────────────
# Logger tests
# ──────────────────────────────────────────────────────────────────────────────


class TestLogger:
    """Tests for tuxvox.logger module."""

    def test_setup_logging_is_idempotent(self):
        from tuxvox.logger import logger, setup_logging

        setup_logging()
        handler_count = len(logger.handlers)
        setup_logging()
        assert len(logger.handlers) == handler_count

    def test_get_full_log_returns_logged_messages(self):
        from tuxvox.logger import get_full_log, logger, setup_logging

        setup_logging()
        logger.info("Test message alpha")
        log_text = get_full_log()
        assert "Test message alpha" in log_text

    def test_get_redacted_log_redacts_transcription(self):
        from tuxvox.logger import get_redacted_log, logger, setup_logging

        setup_logging()
        logger.info('Transcription complete (2.1s): "Hello world, this is secret."')
        redacted = get_redacted_log()
        assert "[REDACTED]" in redacted
        assert "Hello world, this is secret." not in redacted

    def test_get_redacted_log_keeps_non_transcription_lines(self):
        from tuxvox.logger import get_redacted_log, logger, setup_logging

        setup_logging()
        logger.info("Model loaded in 1.5s")
        redacted = get_redacted_log()
        assert "Model loaded in 1.5s" in redacted


# ──────────────────────────────────────────────────────────────────────────────
# Config tests
# ──────────────────────────────────────────────────────────────────────────────


class TestConfig:
    """Tests for tuxvox.config module and Phase 1–3 North-Star schema."""

    def test_defaults(self):
        from tuxvox.config import Config

        cfg = Config()
        cfg._path = "/tmp/nonexistent_tuxvox_test.json"
        cfg.load()
        assert cfg.get("model") == "whisper-base"
        assert cfg.get("punctuation") is True
        assert cfg.get("language") == "auto"
        assert cfg.get("show_confidence") is None
        assert cfg.get("streaming_speed") is None
        assert cfg.get("confidence_threshold") is None
        assert cfg.get("dictation_mode") == "live_streaming"
        assert cfg.get("auto_stop_silence") is False
        assert cfg.get("silence_duration_sec") == pytest.approx(2.0)
        assert cfg.get("speech_memory_lifecycle") == "cold_start"
        assert cfg.get("ai_cleaning_enabled") is False
        assert len(cfg.get("catchwords")) == 3
        assert len(cfg.get("custom_prompts")) == 1
        assert cfg.get("ai_broom_profile")["temperature"] == pytest.approx(0.2)
        assert cfg.get("ai_custom_prompts_profile")["strip_commentary"] is True

    def test_set_and_get(self):
        from tuxvox.config import Config

        cfg = Config()
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg._path = os.path.join(tmpdir, "settings.json")
            cfg.load()
            cfg.set("model", "parakeet-110m-en")
            assert cfg.get("model") == "parakeet-110m-en"

    def test_save_and_reload(self):
        from tuxvox.config import Config

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")

            cfg1 = Config()
            cfg1._path = path
            cfg1.load()
            cfg1.set("model", "parakeet-tdt-0.6b-v3")
            cfg1.set("language", "fr")
            cfg1.set("speech_memory_lifecycle", "keep_warm")

            cfg2 = Config()
            cfg2._path = path
            cfg2.load()
            assert cfg2.get("model") == "parakeet-tdt-0.6b-v3"
            assert cfg2.get("language") == "fr"
            assert cfg2.get("speech_memory_lifecycle") == "keep_warm"
            assert cfg2.get("punctuation") is True

    def test_legacy_model_migration_non_destructive(self):
        from tuxvox.config import Config

        cases = {
            "tiny": "whisper-tiny",
            "base": "whisper-base",
            "small": "whisper-small",
            "medium": "whisper-small",
            "large": "whisper-turbo",
            "large-v3": "whisper-turbo",
        }
        for legacy_key, expected_id in cases.items():
            with tempfile.TemporaryDirectory() as tmpdir:
                path = os.path.join(tmpdir, "settings.json")
                with open(path, "w", encoding="utf-8") as fh:
                    json.dump(
                        {
                            "model": legacy_key,
                            "catchwords": [
                                {"phrase": "foo", "replacement": "bar", "enabled": True}
                            ],
                        },
                        fh,
                    )

                cfg = Config()
                cfg._path = path
                cfg.load()
                assert cfg.get("model") == expected_id
                # Existing user catchwords must be preserved verbatim
                assert cfg.get("catchwords") == [
                    {"phrase": "foo", "replacement": "bar", "enabled": True}
                ]

    def test_corrupt_config_falls_back_to_defaults(self):
        from tuxvox.config import Config

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "settings.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write("NOT VALID JSON {{{{")

            cfg = Config()
            cfg._path = path
            cfg.load()
            assert cfg.get("model") == "whisper-base"

    def test_defaults_are_deep_copied_between_instances(self):
        from tuxvox.config import Config

        cfg1 = Config()
        cfg2 = Config()
        cfg1.get("catchwords").append({"phrase": "x", "replacement": "y", "enabled": True})
        assert len(cfg2.get("catchwords")) == 3


# ──────────────────────────────────────────────────────────────────────────────
# System info / recommendation tests
# ──────────────────────────────────────────────────────────────────────────────


class TestSystemInfo:
    """Tests for tuxvox.system_info module."""

    def test_model_info_has_all_expected_keys(self):
        from tuxvox.system_info import MODEL_INFO

        required_keys = {
            "name",
            "display_name",
            "internal_name",
            "speed_label",
            "accuracy_stars",
            "ram_usage",
            "description",
        }
        for model_key, info in MODEL_INFO.items():
            assert required_keys.issubset(info.keys()), f"Missing keys in {model_key}"

    def test_recommend_tiny_for_low_ram(self):
        from tuxvox.system_info import recommend_model

        model, _explanation = recommend_model(ram_gb=3.0, cpu_cores=4)
        assert model == "whisper-tiny"

    def test_recommend_base_for_8gb(self):
        from tuxvox.system_info import recommend_model

        model, _explanation = recommend_model(ram_gb=8.0, cpu_cores=6)
        assert model == "whisper-base"

    def test_recommend_parakeet_for_high_spec(self):
        from tuxvox.system_info import recommend_model

        model, _explanation = recommend_model(ram_gb=32.0, cpu_cores=8)
        assert model == "parakeet-unified-0.6b-en"

    def test_get_model_description(self):
        from tuxvox.system_info import get_model_description

        desc = get_model_description("whisper-base")
        assert isinstance(desc, str)
        assert len(desc) > 10

        # Legacy key alias lookup also works cleanly
        legacy_desc = get_model_description("base")
        assert legacy_desc == desc

    def test_get_model_description_unknown(self):
        from tuxvox.system_info import get_model_description

        desc = get_model_description("nonexistent_model")
        assert "no description" in desc.lower() or "nonexistent" in desc.lower()

    @mock.patch("tuxvox.system_info.psutil")
    def test_get_system_info(self, mock_psutil):
        from tuxvox.system_info import get_system_info

        mock_psutil.virtual_memory.return_value.total = 16 * (1024**3)
        mock_psutil.cpu_count.return_value = 8

        info = get_system_info()
        assert info["ram_gb"] == pytest.approx(16.0, abs=0.2)
        assert info["cpu_cores"] == 8


# ──────────────────────────────────────────────────────────────────────────────
# Transcriber data class and contraction-safe punctuation tests
# ──────────────────────────────────────────────────────────────────────────────


class TestTranscriberDataClasses:
    """Tests for TranscriptionResult and WordInfo dataclasses."""

    def test_word_info_creation(self):
        from tuxvox.transcriber import WordInfo

        w = WordInfo(word="hello", start=0.0, end=0.5, probability=0.95)
        assert w.word == "hello"
        assert w.probability == 0.95

    def test_transcription_result_creation(self):
        from tuxvox.transcriber import TranscriptionResult, WordInfo

        result = TranscriptionResult(
            text="Hello world",
            words=[
                WordInfo("Hello", 0.0, 0.5, 0.9),
                WordInfo("world", 0.5, 1.0, 0.85),
            ],
            duration=1.5,
            language="en",
        )
        assert result.text == "Hello world"
        assert len(result.words) == 2
        assert result.language == "en"

    def test_transcription_result_defaults(self):
        from tuxvox.transcriber import TranscriptionResult

        result = TranscriptionResult(text="test")
        assert result.words == []
        assert result.duration == 0.0
        assert result.language == ""


class TestPunctuationStripping:
    """Tests for contraction-safe & hyphen-safe punctuation stripping + Catchwords."""

    def test_strip_preserves_contractions_and_hyphens(self):
        from tuxvox.transcriber import strip_punctuation_safe

        raw = "Hello, world! That's a well-known speech-to-text fact; I'm fine."
        assert (
            strip_punctuation_safe(raw)
            == "Hello world That's a well-known speech-to-text fact I'm fine"
        )

    def test_strip_removes_surrounding_quotes_and_dashes(self):
        from tuxvox.transcriber import strip_punctuation_safe

        raw = "Dr. Smith said: 'It works!' — wait--really? -leading- and users'"
        assert (
            strip_punctuation_safe(raw) == "Dr Smith said It works wait really leading and users"
        )

    def test_no_punctuation_passthrough(self):
        from tuxvox.transcriber import strip_punctuation_safe

        text = "No punctuation here"
        assert strip_punctuation_safe(text) == text

    def test_catchwords_work_when_punctuation_is_off_and_keep_contractions(self):
        from tuxvox.transcriber import Transcriber

        cws = [
            {"phrase": "exclamation point", "replacement": "!", "enabled": True},
            {"phrase": "colon", "replacement": ":", "enabled": True},
            {"phrase": "my email", "replacement": "me@example.com", "enabled": True},
        ]
        raw = "That's well-known, exclamation point. Send to, colon my email."
        out = Transcriber.apply_postprocessing(
            text=raw,
            words=[],
            punctuation=False,
            catchwords_mode=True,
            catchwords=cws,
        )
        assert out == "That's well-known! Send to: me@example.com"

    def test_catchwords_with_punctuation_on(self):
        from tuxvox.transcriber import Transcriber

        cws = [
            {"phrase": "exclamation point", "replacement": "!", "enabled": True},
        ]
        raw = "Awesome, exclamation point."
        out = Transcriber.apply_postprocessing(
            text=raw,
            words=[],
            punctuation=True,
            catchwords_mode=True,
            catchwords=cws,
        )
        assert out == "Awesome!"

    def test_catchwords_prevent_double_punctuation_and_preserve_emoji_spacing(self):
        from tuxvox.transcriber import Transcriber

        cws = [
            {"phrase": "question mark", "replacement": "?", "enabled": True},
            {"phrase": "exclamation point", "replacement": "!", "enabled": True},
            {"phrase": "smiley face", "replacement": "🙂", "enabled": True},
        ]

        assert (
            Transcriber.apply_postprocessing(
                "How have you been, question mark", [], True, True, cws
            )
            == "How have you been?"
        )
        assert (
            Transcriber.apply_postprocessing(
                "How are you doing? question mark", [], True, True, cws
            )
            == "How are you doing?"
        )
        assert (
            Transcriber.apply_postprocessing("Great job. exclamation point", [], True, True, cws)
            == "Great job!"
        )
        # Non-punctuation emoji Catchword must preserve natural preceding comma + space!
        assert (
            Transcriber.apply_postprocessing("How have you been, smiley face", [], True, True, cws)
            == "How have you been, 🙂"
        )
        # Pure-punctuation Catchword after an emoji must NOT eat the emoji!
        assert (
            Transcriber.apply_postprocessing("Great 🙂 exclamation point", [], True, True, cws)
            == "Great 🙂!"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Audio helpers & Speech Memory Lifecycle tests
# ──────────────────────────────────────────────────────────────────────────────


class TestAudioHelpersAndLifecycle:
    """Tests for resampling, Whisper 30s chunking, and Cold Start / Keep Warm lifecycle."""

    def test_resample_48k_to_16k(self):
        from tuxvox.transcriber import resample_to_16k

        samples = np.ones(48_000, dtype=np.float32)
        out = resample_to_16k(samples, 48_000)
        assert out.dtype == np.float32
        assert len(out) == 16_000

    def test_chunk_audio_for_whisper_short_and_long(self):
        from tuxvox.transcriber import chunk_audio_for_whisper

        short = np.ones(16_000 * 10, dtype=np.float32)
        assert len(chunk_audio_for_whisper(short)) == 1

        # 65 seconds of audio with a quiet valley at ~26s
        long_audio = np.ones(16_000 * 65, dtype=np.float32) * 0.3
        long_audio[16_000 * 25 : 16_000 * 27] = 0.0
        chunks = chunk_audio_for_whisper(long_audio, sample_rate=16_000, max_chunk_sec=28.0)
        assert len(chunks) >= 3
        for ch in chunks:
            assert len(ch) <= 16_000 * 28
        # Total samples conserved
        assert sum(len(ch) for ch in chunks) == len(long_audio)

    def test_cold_start_unloads_after_transcribe(self):
        from tuxvox.models import ModelManager
        from tuxvox.transcriber import Transcriber

        fake_mgr = mock.MagicMock(spec=ModelManager)
        fake_mgr.resolve_speech_model_files.return_value = {
            "encoder": "/fake/enc.onnx",
            "decoder": "/fake/dec.onnx",
            "tokens": "/fake/tokens.txt",
        }

        fake_stream = mock.MagicMock()
        fake_stream.result.text = "Hello world."
        fake_stream.result.lang = "en"
        fake_rec = mock.MagicMock()
        fake_rec.create_stream.return_value = fake_stream

        tr = Transcriber(model_manager=fake_mgr, lifecycle_mode="cold_start")
        with mock.patch.object(tr, "_build_recognizer", return_value=fake_rec):
            res = tr.transcribe_samples(
                np.zeros(16_000, dtype=np.float32),
                model_name="whisper-base",
            )
            assert res.text == "Hello world."
            assert tr.is_loaded is False

    def test_keep_warm_caches_and_manual_unload_clears(self):
        from tuxvox.models import ModelManager
        from tuxvox.transcriber import Transcriber

        fake_mgr = mock.MagicMock(spec=ModelManager)
        fake_mgr.resolve_speech_model_files.return_value = {
            "encoder": "/fake/enc.onnx",
            "decoder": "/fake/dec.onnx",
            "tokens": "/fake/tokens.txt",
        }

        fake_stream = mock.MagicMock()
        fake_stream.result.text = "Warm run."
        fake_stream.result.lang = "en"
        fake_rec = mock.MagicMock()
        fake_rec.create_stream.return_value = fake_stream

        tr = Transcriber(model_manager=fake_mgr, lifecycle_mode="keep_warm", idle_timeout_sec=60)
        try:
            with mock.patch.object(tr, "_build_recognizer", return_value=fake_rec) as build_mock:
                tr.transcribe_samples(
                    np.zeros(16_000, dtype=np.float32), model_name="whisper-base"
                )
                assert tr.is_loaded is True
                assert tr.loaded_model_id == "whisper-base"

                # Second call reuses warm recognizer without rebuilding
                tr.transcribe_samples(
                    np.zeros(16_000, dtype=np.float32), model_name="whisper-base"
                )
                assert build_mock.call_count == 1
        finally:
            tr.unload()
            assert tr.is_loaded is False
