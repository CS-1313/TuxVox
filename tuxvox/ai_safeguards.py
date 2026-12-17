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

"""Pure-Python prompt wrappers, repetition-loop detection, and output safeguards.

Keeps ``raw_output`` completely untouched for the AI Hacker Terminal while
cleaning thinking tags, echoed wrapper headers, outer code fences, and common
intro labels before computing similarity and classifying the final verdict.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Verdict constants
# ---------------------------------------------------------------------------


class AIVerdict:
    """Safeguard verdict classifications for local AI inference passes."""

    ACCEPTED = "ACCEPTED"
    NO_CHANGES = "NO_CHANGES"
    REJECTED_SIMILARITY = "REJECTED_SIMILARITY"
    REJECTED_MEMORY = "REJECTED_MEMORY"
    REJECTED_CONTEXT = "REJECTED_CONTEXT"
    EMPTY_OUTPUT = "EMPTY_OUTPUT"
    TRUNCATED_IN_THINKING = "TRUNCATED_IN_THINKING"
    LOOP_ABORTED = "LOOP_ABORTED"
    TIMEOUT = "TIMEOUT"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


# ---------------------------------------------------------------------------
# Prompt Fenced Input Wrapper
# ---------------------------------------------------------------------------

_BROOM_WRAPPER_HEADER = "Proofread only (do not reply or answer):"
_CUSTOM_WRAPPER_HEADER = (
    "Apply only the system instruction to this text "
    "(do not reply directly to the USER's message):"
)


def wrap_user_input(text: str, mode: str = "broom") -> str:
    """Wrap user text inside a non-conversational fenced block.

    Prevents small chat-tuned models from replying to questions or commands
    inside dictated text.
    """
    header = _CUSTOM_WRAPPER_HEADER if mode == "custom" else _BROOM_WRAPPER_HEADER
    return f"{header}\n```text\n{text}\n```"


# ---------------------------------------------------------------------------
# Mid-Generation Repetition Loop Detector (LOOP_ABORTED)
# ---------------------------------------------------------------------------

_WORD_CLEAN_RE = re.compile(r"^[^\w']+|[^\w']+$", re.UNICODE)


class RepetitionLoopDetector:
    """Detects runaway consecutive phrase loops during token streaming.

    Triggers immediately when any multi-word phrase (2 to 24 words) repeats
    ``min_repeats`` (default 4) consecutive times at the tail of the stream.
    """

    def __init__(
        self,
        min_phrase_words: int = 2,
        max_phrase_words: int = 24,
        min_repeats: int = 4,
    ) -> None:
        self._min_phrase_words = max(2, int(min_phrase_words))
        self._max_phrase_words = max(self._min_phrase_words, int(max_phrase_words))
        self._min_repeats = max(2, int(min_repeats))
        self._buffer = ""
        self._detected_phrase: str | None = None

    @property
    def detected_phrase(self) -> str | None:
        return self._detected_phrase

    def reset(self) -> None:
        self._buffer = ""
        self._detected_phrase = None

    def feed(self, delta: str) -> bool:
        """Append *delta* and return ``True`` if a repetition loop is detected."""
        if not delta:
            return False
        self._buffer += delta
        # Bound scanned tail so runtime stays O(1) even on very long generations
        if len(self._buffer) > 8192:
            self._buffer = self._buffer[-8192:]

        raw_tokens = self._buffer.lower().split()
        words = [w for w in (_WORD_CLEAN_RE.sub("", tok) for tok in raw_tokens) if w]
        n = len(words)
        if n < self._min_phrase_words * self._min_repeats:
            return False

        max_k = min(self._max_phrase_words, n // self._min_repeats)
        for k in range(self._min_phrase_words, max_k + 1):
            tail = words[n - k : n]
            is_loop = True
            for r in range(2, self._min_repeats + 1):
                if words[n - r * k : n - (r - 1) * k] != tail:
                    is_loop = False
                    break
            if is_loop:
                self._detected_phrase = " ".join(tail)
                return True

        return False


# ---------------------------------------------------------------------------
# Thinking Tag & Output Post-Processing
# ---------------------------------------------------------------------------

_COMPLETE_THINK_RE = re.compile(r"<(think|thought)>.*?</\1>", re.IGNORECASE | re.DOTALL)
_ORPHAN_CLOSE_THINK_RE = re.compile(r"^.*?</(?:think|thought)>\s*", re.IGNORECASE | re.DOTALL)
_OPEN_THINK_RE = re.compile(r"<(?:think|thought)>.*$", re.IGNORECASE | re.DOTALL)

_ECHOED_HEADERS_RE = re.compile(
    r"^\s*(?:Proofread only \(do not reply or answer\)|"
    r"Apply (?:only )?the system instruction to this text "
    r"\(do not (?:converse|reply directly to the USER's message)\))\s*:?\s*\n?",
    re.IGNORECASE,
)

_INTRO_LABEL_RE = re.compile(
    r"^\s*(?:"
    r"here(?:'s| is) the (?:corrected|proofread|revised|edited|fixed|cleaned|updated|final) "
    r"(?:text|version|output|sentence|paragraph)"
    r"|(?:corrected|proofread|revised|edited|fixed|cleaned|final) (?:text|version|output)"
    r"|(?:output|result)"
    r")\s*:\s*\n?",
    re.IGNORECASE,
)

_OUTER_FENCE_RE = re.compile(
    r"^\s*```(?:[a-zA-Z0-9_-]+)?\s*\n?(.*?)\n?\s*```\s*$",
    re.DOTALL,
)

_NO_CHANGES_RE = re.compile(r"^\s*[\"']?no\s+changes\.?!?[\"']?\s*$", re.IGNORECASE)


def strip_thinking_blocks(raw: str) -> tuple[str, bool]:
    """Strip ``<think>...</think>`` and orphan ``</think>`` blocks.

    Returns:
        ``(cleaned_text, truncated_in_thinking)`` where ``truncated_in_thinking``
        is ``True`` when the model opened a ``<think>`` block and terminated
        before closing it with no usable output outside thinking.
    """
    if not raw:
        return "", False

    # 1. Remove all well-formed <think>...</think> (and <thought>...</thought>) blocks
    text = _COMPLETE_THINK_RE.sub("", raw)

    # 2. Handle prompt-injected <think> / orphan </think> (everything before last </think>)
    if re.search(r"</(?:think|thought)>", text, re.IGNORECASE):
        text = _ORPHAN_CLOSE_THINK_RE.sub("", text)

    # 3. Handle unclosed <think> (model ran out of tokens or timed out inside thinking)
    if re.search(r"<(?:think|thought)>", text, re.IGNORECASE):
        before_think = _OPEN_THINK_RE.sub("", text).strip()
        if not before_think:
            return "", True
        text = before_think

    return text.strip(), False


def clean_model_output(
    text: str,
    original: str,
    strip_intro_labels: bool = True,
) -> str:
    """Strip echoed wrapper headers, intro labels, outer fences, and stray quotes."""
    cleaned = text.strip()
    orig_stripped = original.strip()

    # Up to two passes handle both "Header:\n```text\n...\n```" and "```\nHeader:\n...\n```"
    for _ in range(2):
        cleaned = _ECHOED_HEADERS_RE.sub("", cleaned).strip()
        if strip_intro_labels:
            cleaned = _INTRO_LABEL_RE.sub("", cleaned).strip()

        if not orig_stripped.startswith("```"):
            m = _OUTER_FENCE_RE.match(cleaned)
            if m:
                cleaned = m.group(1).strip()

    # Strip stray outer straight quotes if original was not wrapped in quotes
    if (
        len(cleaned) >= 2
        and cleaned[0] == '"'
        and cleaned[-1] == '"'
        and not (orig_stripped.startswith('"') and orig_stripped.endswith('"'))
        and '"' not in cleaned[1:-1]
    ):
        cleaned = cleaned[1:-1].strip()

    return cleaned


def compute_similarity(original: str, candidate: str) -> float:
    """Compute normalized similarity ratio in ``[0.0, 1.0]`` between two strings."""
    a = " ".join(original.lower().split())
    b = " ".join(candidate.lower().split())
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return float(difflib.SequenceMatcher(None, a, b).ratio())


@dataclass
class SafeguardOutcome:
    """Result of running output safeguards on a raw LLM generation."""

    verdict: str
    final_text: str
    similarity: float
    reason: str = ""


def evaluate_ai_output(
    raw_output: str,
    original: str,
    similarity_threshold: float = 0.70,
    aborted_reason: str | None = None,
    strip_intro_labels: bool = True,
) -> SafeguardOutcome:
    """Classify *raw_output* through the full TuxVox safeguard pipeline."""
    orig = original.strip()

    if aborted_reason:
        return SafeguardOutcome(
            verdict=aborted_reason,
            final_text="",
            similarity=0.0,
            reason=f"Aborted ({aborted_reason})",
        )

    without_thinking, truncated_in_thinking = strip_thinking_blocks(raw_output)
    if truncated_in_thinking:
        return SafeguardOutcome(
            verdict=AIVerdict.TRUNCATED_IN_THINKING,
            final_text="",
            similarity=0.0,
            reason="Generation ended before closing <think> block.",
        )

    cleaned = clean_model_output(
        without_thinking,
        original=orig,
        strip_intro_labels=strip_intro_labels,
    )

    if not cleaned:
        return SafeguardOutcome(
            verdict=AIVerdict.EMPTY_OUTPUT,
            final_text="",
            similarity=0.0,
            reason="Model returned empty output.",
        )

    # Automatic NO_CHANGES classification (exact match or explicit "No Changes")
    if cleaned == orig or _NO_CHANGES_RE.match(cleaned):
        return SafeguardOutcome(
            verdict=AIVerdict.NO_CHANGES,
            final_text=orig,
            similarity=1.0,
            reason="No changes needed.",
        )

    sim = compute_similarity(orig, cleaned)
    if similarity_threshold > 0.0 and sim < similarity_threshold:
        return SafeguardOutcome(
            verdict=AIVerdict.REJECTED_SIMILARITY,
            final_text=cleaned,
            similarity=sim,
            reason=(
                f"Similarity {sim * 100:.0f}% fell below threshold "
                f"{similarity_threshold * 100:.0f}%."
            ),
        )

    return SafeguardOutcome(
        verdict=AIVerdict.ACCEPTED,
        final_text=cleaned,
        similarity=sim,
        reason="Passed all safeguards.",
    )
