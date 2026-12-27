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

"""Unit tests for the lossless Smart Sentence Splitter."""

from tuxvox.sentence_splitter import reconstruct_text, split_sentences_smart


class TestSmartSentenceSplitter:
    def test_empty_and_whitespace_inputs(self):
        assert split_sentences_smart("") == []
        assert split_sentences_smart("   \n\n\t  ") == []

    def test_newlines_are_strict_hard_boundaries_never_merged(self):
        text = "Hi.\nThere.\n\nShort line.\n\n\nEnd."
        segs = split_sentences_smart(text)
        assert [s.text for s in segs] == ["Hi.", "There.", "Short line.", "End."]

        # Reconstructing preserves every \n, \n\n, and \n\n\n verbatim
        rebuilt = reconstruct_text(text, segs, {0: "Hello!", 3: "Finished."})
        assert rebuilt == "Hello!\nThere.\n\nShort line.\n\n\nFinished."

    def test_merges_short_fragments_under_7_words_on_same_line(self):
        # Trailing short fragment ("Yesterday.") merges backward into preceding sentence
        text = (
            "I went to the big grocery store down the street. Yesterday. "
            "Then I cooked a really delicious pasta dinner for all of my friends."
        )
        segs = split_sentences_smart(text)
        assert len(segs) == 2
        assert segs[0].text == "I went to the big grocery store down the street. Yesterday."
        assert (
            segs[1].text == "Then I cooked a really delicious pasta dinner for all of my friends."
        )

    def test_merges_leading_short_fragment_forward_on_same_line(self):
        text = (
            "Well. I think we should go to the park later this afternoon. "
            "After that we can stop by the bakery and pick up fresh sourdough bread."
        )
        segs = split_sentences_smart(text)
        assert len(segs) == 2
        assert segs[0].text == "Well. I think we should go to the park later this afternoon."
        assert (
            segs[1].text
            == "After that we can stop by the bakery and pick up fresh sourdough bread."
        )

    def test_does_not_split_abbreviations_or_decimals(self):
        text = (
            "Dr. Smith measured exactly 3.14 liters of water during the morning experiment. "
            "Mr. Jones recorded every single number carefully in the laboratory notebook."
        )
        segs = split_sentences_smart(text)
        assert len(segs) == 2
        assert segs[0].text.startswith("Dr. Smith measured exactly 3.14")
        assert segs[1].text.startswith("Mr. Jones recorded")

    def test_preserves_leading_and_trailing_indentation_and_newlines(self):
        text = "  First full sentence with plenty of words to stand alone.\n\n  Second full sentence with enough words here too.\n"
        segs = split_sentences_smart(text)
        assert len(segs) == 2
        rebuilt = reconstruct_text(text, segs, {0: "FIXED ONE.", 1: "FIXED TWO."})
        assert rebuilt == "  FIXED ONE.\n\n  FIXED TWO.\n"

    def test_protects_time_markers_dotted_abbreviations_ellipses_and_lowercase_continuations(self):
        # "2 p.m." / "9 A.M." / "U.K." / "e.g." / "i.e." / ellipses must not split mid-sentence
        s1 = "I'll meet you at 2 p.m. near the north entrance of the park after lunch."
        assert [s.text for s in split_sentences_smart(s1, min_fragment_words=1)] == [s1]

        s2 = (
            "The conference begins at 9 A.M. sharp in the U.K. branch office, "
            "e.g. Room 4B, i.e. the main hall... please arrive early."
        )
        assert [s.text for s in split_sentences_smart(s2, min_fragment_words=1)] == [s2]

        # Even a stray period before a lowercase continuation must not trigger a false split
        s3 = "We grabbed coffee at 3 P.M. and walked over to the bookstore."
        assert [s.text for s in split_sentences_smart(s3, min_fragment_words=1)] == [s3]

        # Genuine two-sentence input with a time marker in sentence 1 still splits cleanly
        two = (
            "I'll meet you at 2 p.m. near the north entrance of the big park. "
            "After that we can walk over to the coffee shop on Main Street."
        )
        segs = split_sentences_smart(two)
        assert len(segs) == 2
        assert segs[0].text == "I'll meet you at 2 p.m. near the north entrance of the big park."
        assert segs[1].text == "After that we can walk over to the coffee shop on Main Street."
