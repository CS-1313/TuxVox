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
    mgr.get_ai_installed_size_mb.return_value = 212.0
    mgr.list_installed_ai_models.return_value = []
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
                model_id="lfm2.5-1.2b-thinking",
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

        # Accepted case -> returns cleaned text & logs into Session Log
        fake_engine.run_broom_auto.return_value = AIEngineResult(
            verdict=AIVerdict.ACCEPTED,
            final_text="Hello, world!",
            raw_output="Hello, world!",
            original_text="hello world",
            similarity=0.95,
        )
        assert mgr._post_process_for_inline("hello world") == "Hello, world!"
        assert fake_win.log_session_ai_result.call_count == 1
        assert fake_win.log_session_ai_result.call_args.kwargs.get("source") == "Inline Auto-Groom"

        # Rejected / aborted case -> preserves original text safely & still logs into Session Log
        fake_engine.run_broom_auto.return_value = AIEngineResult(
            verdict=AIVerdict.REJECTED_SIMILARITY,
            final_text="Completely unrelated reply",
            raw_output="Completely unrelated reply",
            original_text="hello world",
            similarity=0.12,
        )
        assert mgr._post_process_for_inline("hello world") == "hello world"
        assert fake_win.log_session_ai_result.call_count == 2

        # Disabled AI gate -> passes straight through without calling engine
        fake_engine.run_broom_auto.reset_mock()
        fake_win.log_session_ai_result.reset_mock()
        cfg._data["ai_cleaning_enabled"] = False
        assert mgr._post_process_for_inline("hello world") == "hello world"
        fake_engine.run_broom_auto.assert_not_called()
        fake_win.log_session_ai_result.assert_not_called()


class TestPhase3CustomPromptsAndWarmStepper:
    def test_custom_prompt_strip_commentary_on_and_off(self):
        from tuxvox.ai_engine import STRIP_COMMENTARY_SUFFIX

        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.side_effect = [
            _make_stream(["Hello world 🎉🚀"]),
            _make_stream(["Output: Hello world 🎉"]),
            _make_stream(["Hello world 🌟"]),
        ]

        saved_prompt = "Add 2 emojis."
        with mock.patch.object(engine, "_build_llama", return_value=fake_llama):
            # Strip Commentary ON -> appends default guardrail suffix without mutating saved_prompt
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
                "Apply only the system instruction to this text "
                "(do not reply directly to the USER's message):" in msgs_on[1]["content"]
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

            # Custom user-edited system_prompt_suffix overrides default when Strip Commentary is ON
            res_custom = engine.run_custom_prompt(
                text="Hello world",
                model_id="ibm-granite-4.0-nano-350m",
                prompt_text=saved_prompt,
                profile={
                    "strip_commentary": True,
                    "system_prompt_suffix": "CUSTOM GUARDRAIL: text only.",
                    "temperature": 0.6,
                    "similarity_threshold": 0.0,
                },
            )
            msgs_custom = fake_llama.create_chat_completion.call_args_list[2].kwargs["messages"]
            assert "CUSTOM GUARDRAIL: text only." in msgs_custom[0]["content"]
            assert STRIP_COMMENTARY_SUFFIX not in msgs_custom[0]["content"]
            assert res_custom.final_text == "Hello world 🌟"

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

    def test_inspector_and_diagnostic_log_include_exact_input_section(self):
        engine = AIEngine(model_manager=_make_fake_manager(), lifecycle_mode="cold_start")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {"general.architecture": "qwen3"}
        fake_llama.create_chat_completion.return_value = _make_stream(["Fixed text."])

        seen_inputs: list[tuple[str, str]] = []
        with mock.patch.object(engine, "_build_llama", return_value=fake_llama):
            res = engine.run_broom(
                text="fixd text",
                model_id="qwen3.5-0.8b",
                profile={"system_prompt": "Proofread strictly.", "thinking_mode": False},
                on_input=lambda s, u: seen_inputs.append((s, u)),
            )

        assert len(seen_inputs) == 1
        sys_sent, user_sent = seen_inputs[0]
        assert "Proofread strictly." in sys_sent
        assert "/no_think" in sys_sent
        assert "```text" in user_sent
        assert "fixd text" in user_sent

        block = engine.format_diagnostic_block(res)
        assert "--- INPUT ---" in block
        assert "[SYSTEM]" in block
        assert "[USER]" in block
        assert block.index("--- INPUT ---") < block.index("--- RAW OUTPUT ---")
        assert block.index("--- RAW OUTPUT ---") < block.index("--- FINAL OUTPUT ---")

        # AI Diagnostic Log (View/Copy Log) must contain the same --- INPUT --- section
        diag_log = engine.get_ai_diagnostic_log()
        assert "--- INPUT ---" in diag_log
        assert "Proofread strictly." in diag_log
        assert "fixd text" in diag_log


class TestResourceAndContextGuardrails:
    """Tests for Smart / Dynamic, Safe / Reject, and No Guardrails pre-flight checks."""

    def test_smart_dynamic_auto_scales_context_and_respects_thinking_budget(self):
        from tuxvox.ai_engine import estimate_required_context

        # Thinking mode budgets ~3.2x input + 768 vs ~2.2x + 256 for non-thinking
        long_text = "word " * 800  # ~1,140 tokens
        in_nt, ctx_nt = estimate_required_context("Fix text.", long_text, thinking_mode=False)
        in_th, ctx_th = estimate_required_context("Fix text.", long_text, thinking_mode=True)
        assert in_nt == in_th
        assert ctx_th > ctx_nt + 1000

        mgr = _make_fake_manager()
        engine = AIEngine(model_manager=mgr, lifecycle_mode="cold_start", guardrail_mode="smart")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.return_value = _make_stream([long_text.strip()])

        with (
            mock.patch("tuxvox.ai_engine.get_system_ram_snapshot", return_value=(4.0, 16.0, 12.0)),
            mock.patch.object(engine, "_build_llama", return_value=fake_llama) as build_mock,
        ):
            res = engine.run_broom(
                text=long_text.strip(),
                model_id="ibm-granite-4.0-nano-350m",
                profile={"context_window": 2048, "thinking_mode": False},
            )

        assert res.ctx_auto_scaled is True
        assert res.context_window > 2048
        assert build_mock.call_args.kwargs["n_ctx"] == res.context_window
        block = engine.format_diagnostic_block(res)
        assert "--- GUARDRAIL ---" in block
        assert "(auto)" in block

    def test_smart_dynamic_reroutes_to_smaller_installed_or_imported_gguf_on_low_ram(self):
        mgr = _make_fake_manager()
        mgr.get_ai_installed_size_mb.side_effect = lambda mid: (
            2002.0 if mid == "ibm-granite-4.0-micro-3b" else 550.0
        )
        mgr.list_installed_ai_models.return_value = [
            {
                "id": "ibm-granite-4.0-micro-3b",
                "name": "IBM Granite 4.0 Micro (3B)",
                "path": "/fake/3b.gguf",
                "size_mb": 2002.0,
                "is_local": False,
            },
            {
                "id": "local:MyFastImported",
                "name": "MyFastImported (Imported)",
                "path": "/fake/imported.gguf",
                "size_mb": 550.0,
                "is_local": True,
            },
        ]
        mgr.resolve_ai_model_path.side_effect = lambda mid: (
            "/fake/imported.gguf" if mid == "local:MyFastImported" else "/fake/3b.gguf"
        )

        engine = AIEngine(model_manager=mgr, lifecycle_mode="cold_start", guardrail_mode="smart")
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.return_value = _make_stream(["Hello, world!"])

        # Only 2.0 GB available -> 3B (~2.7 GB + 0.75 headroom) won't fit, 550 MB imported (~0.77 GB) fits!
        with (
            mock.patch("tuxvox.ai_engine.get_system_ram_snapshot", return_value=(6.0, 8.0, 2.0)),
            mock.patch.object(engine, "_build_llama", return_value=fake_llama) as build_mock,
        ):
            res = engine.run_broom(
                text="hello world",
                model_id="ibm-granite-4.0-micro-3b",
                profile={"context_window": 2048},
            )

        assert res.verdict == AIVerdict.ACCEPTED
        assert build_mock.call_args.kwargs["model_path"] == "/fake/imported.gguf"
        assert "MyFastImported (Imported)" in res.model_name
        assert "rerouted" in res.guardrail_report.lower()
        assert "--- GUARDRAIL ---" in engine.get_ai_diagnostic_log()

    def test_smart_dynamic_rejects_with_report_and_backup_suggestion_when_no_smaller_model(self):
        mgr = _make_fake_manager()
        mgr.get_ai_installed_size_mb.return_value = 2002.0
        mgr.list_installed_ai_models.return_value = [
            {
                "id": "ibm-granite-4.0-micro-3b",
                "name": "IBM Granite 4.0 Micro (3B)",
                "path": "/fake/3b.gguf",
                "size_mb": 2002.0,
                "is_local": False,
            }
        ]
        engine = AIEngine(model_manager=mgr, lifecycle_mode="cold_start", guardrail_mode="smart")

        with (
            mock.patch("tuxvox.ai_engine.get_system_ram_snapshot", return_value=(6.0, 8.0, 2.0)),
            mock.patch.object(engine, "_build_llama") as build_mock,
        ):
            res = engine.run_broom(
                text="hello world",
                model_id="ibm-granite-4.0-micro-3b",
                profile={"context_window": 2048},
            )

        build_mock.assert_not_called()
        assert res.verdict == AIVerdict.REJECTED_MEMORY
        assert "Smart / Dynamic" in res.guardrail_report
        assert "6.0 / 8.0 GB used (2.0 GB available)" in res.guardrail_report
        assert "backup smaller model" in res.guardrail_report
        # Report is logged in both AI Inspector formatter and AI Diagnostic Log
        assert "--- GUARDRAIL ---" in engine.format_diagnostic_block(res)
        assert "--- GUARDRAIL ---" in engine.get_ai_diagnostic_log()

    def test_safe_reject_enforces_context_and_memory_strictly_while_none_bypasses(self):
        mgr = _make_fake_manager()
        mgr.get_ai_installed_size_mb.return_value = 2002.0
        long_text = "word " * 900  # exceeds 2048 context window

        # Safe / Reject rejects over-context immediately
        engine_safe = AIEngine(
            model_manager=mgr, lifecycle_mode="cold_start", guardrail_mode="safe"
        )
        with (
            mock.patch("tuxvox.ai_engine.get_system_ram_snapshot", return_value=(2.0, 16.0, 14.0)),
            mock.patch.object(engine_safe, "_build_llama") as build_mock,
        ):
            res_ctx = engine_safe.run_broom(
                text=long_text.strip(),
                model_id="ibm-granite-4.0-micro-3b",
                profile={"context_window": 2048},
            )
        build_mock.assert_not_called()
        assert res_ctx.verdict == AIVerdict.REJECTED_CONTEXT
        assert "Safe / Reject" in res_ctx.guardrail_report

        # No Guardrails bypasses RAM & context checks completely
        engine_none = AIEngine(
            model_manager=mgr, lifecycle_mode="cold_start", guardrail_mode="none"
        )
        fake_llama = mock.MagicMock()
        fake_llama.metadata = {}
        fake_llama.create_chat_completion.return_value = _make_stream(["Hello, world!"])
        with (
            mock.patch("tuxvox.ai_engine.get_system_ram_snapshot", return_value=(7.8, 8.0, 0.2)),
            mock.patch.object(engine_none, "_build_llama", return_value=fake_llama) as build_mock,
        ):
            res_none = engine_none.run_broom(
                text="hello world",
                model_id="ibm-granite-4.0-micro-3b",
                profile={"context_window": 2048},
            )
        assert build_mock.call_count == 1
        assert res_none.verdict == AIVerdict.ACCEPTED
        assert res_none.guardrail_report == ""


class TestThinkingModeControl:
    """Verify Thinking Mode OFF/ON produces proper Jinja enable_thinking + closed <think> prefills."""

    def _make_template_llama(self, template: str):
        captured: dict[str, object] = {}

        class _FakeTemplateLlama:
            metadata = {"tokenizer.chat_template": template}

            def token_bos(self):
                return 1

            def token_eos(self):
                return 2

            def detokenize(self, toks, special=False):
                if not special:
                    return b""
                return b"<|startoftext|>" if toks == [1] else b"<|im_end|>"

            def tokenize(self, data: bytes, add_bos: bool = True, special: bool = False):
                captured["prompt"] = data.decode("utf-8")
                captured["add_bos"] = add_bos
                captured["special"] = special
                return [1, 2, 3]

            def create_completion(self, **kwargs):
                captured["completion_kwargs"] = kwargs
                return iter([{"choices": [{"text": "I went to the store."}]}])

        return _FakeTemplateLlama(), captured

    def test_thinking_off_closes_forced_think_templates_and_sets_enable_thinking_false(self):
        # Always verify pure-Python prefill helper (zero optional dependencies)
        assert AIEngine._apply_no_think_prefill("...<think>\n", False).endswith(
            "<think>\n\n</think>\n\n"
        )
        assert AIEngine._apply_no_think_prefill("...<think>", False).endswith(
            "<think>\n\n</think>\n\n"
        )
        assert AIEngine._apply_no_think_prefill("...assistant\n", False).endswith(
            "<think>\n\n</think>\n\n"
        )
        assert AIEngine._apply_no_think_prefill("...<think>\n", True).endswith("<think>\n")

        # 1. Qwen3.5-4B style (checks enable_thinking)
        qwen_tmpl = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n"
            "{% if enable_thinking is defined and enable_thinking is false %}"
            "<think>\n\n</think>\n\n{% else %}<think>\n{% endif %}{% endif %}"
        )
        llm_q, cap_q = self._make_template_llama(qwen_tmpl)
        tokens, stop = AIEngine._try_build_thinking_controlled_prompt(
            llm_q, [{"role": "user", "content": "hi"}], "qwen3.5-4b", thinking_mode=False
        )
        assert tokens == [1, 2, 3]
        assert cap_q["special"] is True
        assert cap_q["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert "<|im_end|>" in stop

        # Thinking ON passes enable_thinking=True -> leaves <think>\n open
        AIEngine._try_build_thinking_controlled_prompt(
            llm_q, [{"role": "user", "content": "hi"}], "qwen3.5-4b", thinking_mode=True
        )
        assert cap_q["prompt"].endswith("<|im_start|>assistant\n<think>\n")

        # 2. LFM2.5-2.6B / DeepSeek-R1 style (unconditionally injects <think>)
        lfm_tmpl = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n<think>{% endif %}"
        )
        llm_l, cap_l = self._make_template_llama(lfm_tmpl)
        AIEngine._try_build_thinking_controlled_prompt(
            llm_l, [{"role": "user", "content": "hi"}], "lfm2.5-2.6b", thinking_mode=False
        )
        assert cap_l["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

        # 3. LFM2.5-1.2B-Thinking style (no <think> in gen prompt, but supports_thinking=True)
        lfm12_tmpl = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        llm_12, cap_12 = self._make_template_llama(lfm12_tmpl)
        AIEngine._try_build_thinking_controlled_prompt(
            llm_12,
            [{"role": "user", "content": "hi"}],
            "lfm2.5-1.2b-thinking",
            thinking_mode=False,
        )
        assert cap_12["prompt"].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")

        # 4. Non-thinking model with no <think> in template returns None (uses standard chat API)
        plain_tmpl = (
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
        )
        llm_p, _ = self._make_template_llama(plain_tmpl)
        assert (
            AIEngine._try_build_thinking_controlled_prompt(
                llm_p,
                [{"role": "user", "content": "hi"}],
                "ibm-granite-4.0-nano-350m",
                thinking_mode=False,
            )
            is None
        )
