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

"""Unit tests for embedded llama.cpp AIEngine lifecycle, streaming, and Inline Auto-Groom."""

import time
from unittest import mock

from tuxvox.ai_engine import AIEngine, AIEngineResult
from tuxvox.ai_safeguards import AIVerdict
from tuxvox.config import Config
from tuxvox.models import ModelManager


def _make_stream(tokens: list[str], delay: float = 0.0):
    def _gen():
        for tok in tokens:
            if delay:
                time.sleep(delay)
            yield {"choices": [{"delta": {"content": tok}}]}

    return _gen()


def _make_fake_manager() -> mock.MagicMock:
    mgr = mock.MagicMock(spec=ModelManager)
    mgr.resolve_ai_model_path.return_value = "/fake/cleanup-models/granite.gguf"
    mgr.is_ai_model_installed.return_value = True
    return mgr


class TestAIEngine:
    def test_cold_start_streams_tokens_and_unloads(self):
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {"general.architecture": "granite"}
        fake_llama.create_chat_completion.return_value = _make_stream(["Hello, ", "world!"])

        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        seen_tokens: list[str] = []

        with mock.patch.object(engine, "_build_llama", return_value=fake_llama):
            res = engine.run_broom(
                text="hello world",
                model_id="ibm-granite-4.0-nano-350m",
                profile={"temperature": 0.2, "similarity_threshold": 0.70},
                on_token=seen_tokens.append,
            )

        assert res.verdict == AIVerdict.ACCEPTED
        assert res.final_text == "Hello, world!"
        assert res.raw_output == "Hello, world!"
        assert seen_tokens == ["Hello, ", "world!"]
        assert res.template_name == "granite"
        assert engine.is_loaded is False
        assert "--- RAW OUTPUT ---" in engine.get_ai_diagnostic_log()
        assert "--- FINAL OUTPUT ---" in engine.get_ai_diagnostic_log()

    def test_keep_warm_caches_and_eject_unloads_safely(self):
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.side_effect = [
            _make_stream(["First fix."]),
            _make_stream(["Second fix."]),
        ]

        engine = AIEngine(
            model_manager=_make_fake_manager(),
            lifecycle_mode="keep_warm",
            idle_timeout_sec=120,
        )
        try:
            with mock.patch.object(engine, "_build_llama", return_value=fake_llama) as build_mock:
                engine.run_broom("first fx", "ibm-granite-4.0-nano-350m")
                assert engine.is_loaded is True
                engine.run_broom("second fx", "ibm-granite-4.0-nano-350m")
                assert build_mock.call_count == 1
        finally:
            engine.eject()
            assert engine.is_loaded is False
            fake_llama.close.assert_called_once()

    def test_mid_generation_stop_ai_cancel(self):
        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.return_value = _make_stream(
            ["one ", "two ", "three ", "four ", "five "]
        )

        def on_token(tok: str) -> None:
            if "two" in tok:
                engine.cancel_current()

        with mock.patch.object(engine, "_build_llama", return_value=fake_llama):
            res = engine.run_broom(
                text="one two three four five",
                model_id="ibm-granite-4.0-nano-350m",
                on_token=on_token,
            )

        assert res.verdict == AIVerdict.CANCELLED
        assert "five" not in res.raw_output

    def test_mid_generation_loop_aborted(self):
        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.return_value = _make_stream(
            [
                "Wait ",
                "for it ",
                "for it ",
                "for it ",
                "for it ",
                "should never reach here",
            ]
        )

        with mock.patch.object(engine, "_build_llama", return_value=fake_llama):
            res = engine.run_broom(
                text="Wait for it.",
                model_id="ibm-granite-4.0-nano-350m",
            )

        assert res.verdict == AIVerdict.LOOP_ABORTED
        assert "should never reach here" not in res.raw_output

    def test_retry_varies_sampling_even_at_zero_temperature(self):
        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.return_value = _make_stream(["Fixed text."])

        with mock.patch.object(engine, "_build_llama", return_value=fake_llama):
            engine.run_broom(
                text="fixed txt",
                model_id="ibm-granite-4.0-nano-350m",
                profile={"temperature": 0.0, "similarity_threshold": 0.70},
                is_retry=True,
            )

        call_kwargs = fake_llama.create_chat_completion.call_args.kwargs
        assert call_kwargs["temperature"] >= 0.35
        assert call_kwargs["seed"] is not None

    def test_thinking_mode_bumps_context_window_to_at_least_3072(self):
        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.return_value = _make_stream(["Fixed text."])

        with mock.patch.object(engine, "_build_llama", return_value=fake_llama) as build_mock:
            engine.run_broom(
                text="fixed txt",
                model_id="qwen3-1.7b",
                profile={"thinking_mode": True, "context_window": 2048},
            )

        assert build_mock.call_args.kwargs["n_ctx"] >= 3072


class TestInlineAutoGroomHook:
    def test_inline_auto_groom_applies_accepted_and_falls_back_on_reject(self):
        from tuxvox.inline import InlineManager

        cfg = Config()
        cfg._data["ai_cleaning_enabled"] = True
        cfg._data["ai_auto_groom"] = True
        cfg._data["ai_model"] = "ibm-granite-4.0-nano-350m"

        fake_engine = mock.MagicMock()
        fake_engine.model_manager.is_ai_model_installed.return_value = True

        fake_win = mock.MagicMock()
        fake_win._ai_engine = fake_engine

        mgr = InlineManager.__new__(InlineManager)
        mgr._config = cfg
        mgr._app_window = fake_win

        # Accepted case -> returns cleaned text
        fake_engine.run_broom_auto.return_value = AIEngineResult(
            verdict=AIVerdict.ACCEPTED,
            final_text="Hello, world!",
            raw_output="Hello, world!",
            original_text="hello world",
            similarity=0.95,
        )
        assert mgr._post_process_for_inline("hello world") == "Hello, world!"

        # Rejected / aborted case -> preserves original text safely
        fake_engine.run_broom_auto.return_value = AIEngineResult(
            verdict=AIVerdict.REJECTED_SIMILARITY,
            final_text="Completely unrelated reply",
            raw_output="Completely unrelated reply",
            original_text="hello world",
            similarity=0.12,
        )
        assert mgr._post_process_for_inline("hello world") == "hello world"

        # Disabled AI gate -> passes straight through without calling engine
        fake_engine.run_broom_auto.reset_mock()
        cfg._data["ai_cleaning_enabled"] = False
        assert mgr._post_process_for_inline("hello world") == "hello world"
        fake_engine.run_broom_auto.assert_not_called()


class TestPhase3CustomPromptsAndWarmStepper:
    def test_custom_prompt_strip_commentary_on_and_off(self):
        from tuxvox.ai_engine import STRIP_COMMENTARY_SUFFIX

        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.side_effect = [
            _make_stream(["Hello world 🎉🚀"]),
            _make_stream(["Output: Hello world 🎉"]),
        ]

        saved_prompt = "Add 2 emojis."
        with mock.patch.object(engine, "_build_llama", return_value=fake_llama):
            # Strip Commentary ON -> appends runtime suffix without mutating saved_prompt
            res_on = engine.run_custom_prompt(
                text="Hello world",
                model_id="ibm-granite-4.0-nano-350m",
                prompt_text=saved_prompt,
                profile={
                    "strip_commentary": True,
                    "temperature": 0.6,
                    "similarity_threshold": 0.0,
                },
            )
            msgs_on = fake_llama.create_chat_completion.call_args_list[0].kwargs["messages"]
            assert STRIP_COMMENTARY_SUFFIX in msgs_on[0]["content"]
            assert (
                "Apply the system instruction to this text (do not converse):"
                in msgs_on[1]["content"]
            )
            assert res_on.verdict == AIVerdict.ACCEPTED
            assert res_on.final_text == "Hello world 🎉🚀"
            assert saved_prompt == "Add 2 emojis."

            # Strip Commentary OFF -> omits suffix, and does NOT run generic intro-label regex
            res_off = engine.run_custom_prompt(
                text="Hello world",
                model_id="ibm-granite-4.0-nano-350m",
                prompt_text=saved_prompt,
                profile={
                    "strip_commentary": False,
                    "temperature": 0.6,
                    "similarity_threshold": 0.0,
                },
            )
            msgs_off = fake_llama.create_chat_completion.call_args_list[1].kwargs["messages"]
            assert STRIP_COMMENTARY_SUFFIX not in msgs_off[0]["content"]
            assert res_off.final_text == "Output: Hello world 🎉"

    def test_keep_warm_override_and_finish_session_for_stepper(self):
        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.side_effect = [
            _make_stream(["Sentence one fixed."]),
            _make_stream(["Sentence two fixed."]),
        ]

        with mock.patch.object(engine, "_build_llama", return_value=fake_llama) as build_mock:
            engine.run_broom(
                text="sentence one fixd",
                model_id="ibm-granite-4.0-nano-350m",
                keep_warm_override=True,
                chunk_index=1,
                chunk_count=2,
            )
            assert engine.is_loaded is True

            engine.run_broom(
                text="sentence two fixd",
                model_id="ibm-granite-4.0-nano-350m",
                keep_warm_override=True,
                chunk_index=2,
                chunk_count=2,
            )
            assert build_mock.call_count == 1
            assert engine.is_loaded is True

            # Ending stepper enforces Cold Start immediately
            engine.finish_session()
            assert engine.is_loaded is False

    def test_run_broom_auto_sentence_scope_preserves_newlines(self):
        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.side_effect = [
            _make_stream(["First line fixed."]),
            _make_stream(["Second line already good."]),
        ]

        text = "first line fixd\n\n\nSecond line already good."
        with mock.patch.object(engine, "_build_llama", return_value=fake_llama) as build_mock:
            res = engine.run_broom_auto(
                text=text,
                model_id="ibm-granite-4.0-nano-350m",
                profile={"proofreading_scope": "sentence", "similarity_threshold": 0.70},
            )

        assert build_mock.call_count == 1
        assert engine.is_loaded is False
        assert res.verdict == AIVerdict.ACCEPTED
        assert res.final_text == "First line fixed.\n\n\nSecond line already good."
