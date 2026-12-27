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

"""Lossless Smart Sentence Splitter for TuxVox Sentence-by-Sentence Broom.

Rules:
  1. Every newline (``\\n``, ``\\n\\n``, ``\\n\\n\\n``) is a strict hard boundary —
     segments never merge across newlines, and all original newlines and
     whitespace outside sentence spans are preserved verbatim.
  2. Within a continuous line, sentences split on terminal punctuation
     (``.``, ``!``, ``?``) followed by horizontal whitespace (avoiding common
     abbreviations and single-letter initials).
  3. Intra-line fragments shorter than ``min_fragment_words`` (default 7) are
     merged with their adjacent intra-line neighbor so stray mid-sentence STT
     periods stay grouped cleanly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "a.m",
        "p.m",
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "e.g",
        "i.e",
        "u.s",
        "u.s.a",
        "u.k",
        "ph.d",
        "m.d",
        "b.c",
        "a.d",
        "approx",
        "dept",
        "est",
        "fig",
        "gov",
        "no",
        "inc",
        "ltd",
        "co",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
    }
)

# Dotted multi-letter initialisms/abbreviations like "a.m", "p.m", "u.k", "u.s.a"
_DOTTED_ABBREV_RE = re.compile(r"^(?:[a-z]\.)+[a-z]$")

# Terminal punctuation (+ optional closing quotes/brackets) followed by horizontal spaces
_TERMINAL_SPLIT_RE = re.compile(r"([.!?]+[\"'”’\)\]]*)([ \t]+)")


@dataclass(frozen=True)
class SentenceSegment:
    """An exact slice ``original[start:end]`` representing one proofreading chunk."""

    text: str
    start: int
    end: int


def _word_count(text: str) -> int:
    return len(text.split())


def _is_abbreviation_before(line: str, punct_pos: int, punct_text: str) -> bool:
    """Return ``True`` if the punctuation at *punct_pos* should NOT split a sentence.

    Protects:
      - Ellipses (``..``, ``...``)
      - Common abbreviations & dotted time markers / acronyms
        (``a.m.``, ``p.m.``, ``U.K.``, ``U.S.``, ``e.g.``, ``i.e.``, ``Mr.``, ``Dr.``)
      - Single-letter initials (``J.``, ``A.``)
    """
    if punct_text.startswith(".."):
        return True
    if not punct_text.startswith("."):
        return False
    # Extract the token immediately preceding the period
    i = punct_pos - 1
    while i >= 0 and not line[i].isspace():
        i -= 1
    token = line[i + 1 : punct_pos].lstrip("\"'“‘([").lower()
    if not token:
        return False
    if token in _ABBREVIATIONS or _DOTTED_ABBREV_RE.match(token):
        return True
    # Single-letter initials like "J." or "A."
    if len(token) == 1 and token.isalpha():
        return True
    return False


def _starts_with_lowercase_continuation(line: str, next_pos: int) -> bool:
    """Return ``True`` if text at *next_pos* starts with a lowercase letter."""
    idx = next_pos
    while idx < len(line) and line[idx] in "\"'“‘([":
        idx += 1
    return idx < len(line) and line[idx].islower()


def _split_continuous_line(line: str, min_fragment_words: int = 7) -> list[tuple[int, int]]:
    """Split one newline-free trimmed line into smart ``(start, end)`` spans."""
    if not line:
        return []

    spans: list[tuple[int, int]] = []
    cur_start = 0

    for match in _TERMINAL_SPLIT_RE.finditer(line):
        punct = match.group(1)
        if _is_abbreviation_before(line, match.start(1), punct):
            continue
        # A single period followed by a lowercase word (e.g. "2 p.m. near..." or stray
        # mid-sentence period before a lowercase continuation) is not a sentence boundary.
        if punct.startswith(".") and _starts_with_lowercase_continuation(line, match.end(2)):
            continue
        seg_end = match.end(1)
        # Trim leading horizontal whitespace on segment
        while cur_start < seg_end and line[cur_start] in (" ", "\t"):
            cur_start += 1
        if seg_end > cur_start:
            spans.append((cur_start, seg_end))
        cur_start = match.end(2)

    # Trailing remainder of the line
    while cur_start < len(line) and line[cur_start] in (" ", "\t"):
        cur_start += 1
    if cur_start < len(line):
        spans.append((cur_start, len(line)))

    if not spans:
        return [(0, len(line))]

    if min_fragment_words <= 1 or len(spans) <= 1:
        return spans

    # Pass 1: merge leading short fragments (< min_fragment_words) forward on this line
    while len(spans) > 1 and _word_count(line[spans[0][0] : spans[0][1]]) < min_fragment_words:
        spans[1] = (spans[0][0], spans[1][1])
        spans.pop(0)

    # Pass 2: merge any subsequent short fragments backward into the prior span on this line
    merged: list[tuple[int, int]] = [spans[0]]
    for s, e in spans[1:]:
        if _word_count(line[s:e]) < min_fragment_words:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    return merged


def split_sentences_smart(text: str, min_fragment_words: int = 7) -> list[SentenceSegment]:
    """Split *text* into lossless :class:`SentenceSegment` chunks.

    Every newline (``\\n``, ``\\n\\n``, ``\\n\\n\\n``) acts as a strict hard boundary.
    Intra-line fragments shorter than *min_fragment_words* (default 7) are merged
    with their adjacent neighbor on the same continuous line.
    """
    if not text or not text.strip():
        return []

    segments: list[SentenceSegment] = []
    pos = 0
    total_len = len(text)

    while pos < total_len:
        nl_idx = text.find("\n", pos)
        line_end = total_len if nl_idx == -1 else nl_idx
        raw_line = text[pos:line_end]

        # Trim leading/trailing horizontal spaces & carriage returns without touching newlines
        lead = 0
        while lead < len(raw_line) and raw_line[lead] in (" ", "\t", "\r"):
            lead += 1
        trail = len(raw_line)
        while trail > lead and raw_line[trail - 1] in (" ", "\t", "\r"):
            trail -= 1

        if trail > lead:
            trimmed = raw_line[lead:trail]
            base_offset = pos + lead
            for rel_s, rel_e in _split_continuous_line(
                trimmed, min_fragment_words=min_fragment_words
            ):
                abs_s = base_offset + rel_s
                abs_e = base_offset + rel_e
                segments.append(
                    SentenceSegment(
                        text=text[abs_s:abs_e],
                        start=abs_s,
                        end=abs_e,
                    )
                )

        if nl_idx == -1:
            break
        pos = nl_idx + 1

    return segments


def reconstruct_text(
    original: str,
    segments: list[SentenceSegment],
    replacements: dict[int, str],
) -> str:
    """Reconstruct *original* by splicing accepted *replacements* into *segments*.

    Every newline, blank line, and whitespace character outside edited spans
    is preserved verbatim.
    """
    if not segments or not replacements:
        return original

    out: list[str] = []
    cursor = 0
    for idx, seg in enumerate(segments):
        if seg.start > cursor:
            out.append(original[cursor : seg.start])
        if idx in replacements:
            out.append(replacements[idx])
        else:
            out.append(original[seg.start : seg.end])
        cursor = seg.end

    if cursor < len(original):
        out.append(original[cursor:])

    return "".join(out)
