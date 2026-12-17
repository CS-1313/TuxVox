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

"""Unit tests for Phase 2 AI prompt wrappers, loop detection, and output safeguards."""

import pytest

from tuxvox.ai_safeguards import (
    AIVerdict,
    RepetitionLoopDetector,
    clean_model_output,
    compute_similarity,
    evaluate_ai_output,
    strip_thinking_blocks,
    wrap_user_input,
)


class TestPromptWrapper:
    def test_broom_fenced_wrapper(self):
        wrapped = wrap_user_input("What time is it?", mode="broom")
        assert wrapped.startswith("Proofread only (do not reply or answer):\n```text\n")
        assert "What time is it?" in wrapped
        assert wrapped.endswith("\n```")

    def test_custom_fenced_wrapper(self):
        wrapped = wrap_user_input("Hello world", mode="custom")
        assert wrapped.startswith(
            "Apply only the system instruction to this text "
            "(do not reply directly to the USER's message):\n```text\n"
        )
        # Echoed custom wrapper header is cleanly stripped
        echoed = (
            "Apply only the system instruction to this text "
            "(do not reply directly to the USER's message):\n```text\nHello world!\n```"
        )
        assert (
            clean_model_output(echoed, "Hello world", strip_intro_labels=False) == "Hello world!"
        )


class TestThinkingStripping:
    def test_strips_complete_think_block(self):
        raw = "<think>Let me check spelling.\nLooks good.</think>\nHello, world!"
        cleaned, truncated = strip_thinking_blocks(raw)
        assert cleaned == "Hello, world!"
        assert truncated is False

    def test_strips_orphan_closing_think_tag(self):
        raw = "Prompt injected think content here.</think>\nFixed sentence."
        cleaned, truncated = strip_thinking_blocks(raw)
        assert cleaned == "Fixed sentence."
        assert truncated is False

    def test_detects_truncated_in_thinking(self):
        raw = "<think>I am still analyzing this sentence and ran out of tokens..."
        cleaned, truncated = strip_thinking_blocks(raw)
        assert cleaned == ""
        assert truncated is True


class TestCleanModelOutput:
    def test_strips_echoed_header_fences_and_intro_label(self):
        raw = (
            "Proofread only (do not reply or answer):\n"
            "Here is the corrected text:\n"
            "```text\n"
            "This is the fixed sentence.\n"
            "```"
        )
        assert (
            clean_model_output(raw, original="this is the fixd sentence")
            == "This is the fixed sentence."
        )

    def test_strips_stray_outer_quotes_when_original_unquoted(self):
        assert clean_model_output('"Hello, world!"', original="hello world") == "Hello, world!"

    def test_preserves_quotes_when_original_was_quoted(self):
        assert clean_model_output('"Hello, world!"', original='"hello world"') == '"Hello, world!"'


class TestRepetitionLoopDetector:
    def test_triggers_on_4_consecutive_multi_word_repeats(self):
        det = RepetitionLoopDetector(min_phrase_words=2, min_repeats=4)
        tokens = [
            "I ",
            "went ",
            "to the store ",
            "to the store ",
            "to the store ",
            "to the store",
        ]
        triggered = False
        for tok in tokens:
            if det.feed(tok):
                triggered = True
                break
        assert triggered is True
        assert det.detected_phrase == "to the store"

    def test_does_not_false_positive_on_3_repeats_or_normal_text(self):
        det = RepetitionLoopDetector(min_phrase_words=2, min_repeats=4)
        assert det.feed("one two one two one two.") is False
        assert det.feed(" This is completely normal prose with varied wording.") is False


class TestEvaluateAIOutput:
    def test_accepted_valid_proofread(self):
        out = evaluate_ai_output(
            raw_output="<think>fix typo</think>\nI went to the store yesterday.",
            original="I wnt to the store yesterday",
            similarity_threshold=0.70,
        )
        assert out.verdict == AIVerdict.ACCEPTED
        assert out.final_text == "I went to the store yesterday."
        assert out.similarity >= 0.70

    def test_no_changes_exact_match(self):
        out = evaluate_ai_output(
            raw_output="Already clean sentence.",
            original="Already clean sentence.",
            similarity_threshold=0.70,
        )
        assert out.verdict == AIVerdict.NO_CHANGES
        assert out.final_text == "Already clean sentence."

    def test_no_changes_custom_prompt_keyword(self):
        out = evaluate_ai_output(
            raw_output="No Changes",
            original="Already clean sentence.",
            similarity_threshold=0.70,
        )
        assert out.verdict == AIVerdict.NO_CHANGES
        assert out.final_text == "Already clean sentence."

    def test_rejected_similarity_blocks_conversational_reply(self):
        out = evaluate_ai_output(
            raw_output="Sure! The capital of France is Paris, which is famous for the Eiffel Tower.",
            original="What is the capital of france",
            similarity_threshold=0.70,
        )
        assert out.verdict == AIVerdict.REJECTED_SIMILARITY
        assert out.similarity < 0.70

    def test_empty_output_classification(self):
        out = evaluate_ai_output(
            raw_output="<think>hmm</think>   ",
            original="Hello world",
            similarity_threshold=0.70,
        )
        assert out.verdict == AIVerdict.EMPTY_OUTPUT

    def test_truncated_in_thinking_classification(self):
        out = evaluate_ai_output(
            raw_output="<think>still thinking forever",
            original="Hello world",
            similarity_threshold=0.70,
        )
        assert out.verdict == AIVerdict.TRUNCATED_IN_THINKING

    def test_aborted_reason_takes_precedence(self):
        out = evaluate_ai_output(
            raw_output="partial text",
            original="Hello world",
            aborted_reason=AIVerdict.LOOP_ABORTED,
        )
        assert out.verdict == AIVerdict.LOOP_ABORTED

    def test_compute_similarity_bounds(self):
        assert compute_similarity("hello", "hello") == pytest.approx(1.0)
        assert compute_similarity("hello", "") == pytest.approx(0.0)
