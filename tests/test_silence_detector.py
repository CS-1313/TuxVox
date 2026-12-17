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

"""Unit tests for Recorder SilenceDetector (Auto-Stop on Silence)."""

import sys
from unittest.mock import MagicMock

try:
    import sounddevice  # noqa: F401
except (OSError, ImportError):
    sys.modules["sounddevice"] = MagicMock()

from tuxvox.recorder import SilenceDetector


def test_silence_detector_ignores_initial_silence_before_speech():
    fired = []
    det = SilenceDetector(
        silence_duration_sec=1.5,
        rms_threshold=0.02,
        on_silence_timeout=lambda: fired.append(True),
    )

    for _ in range(10):
        assert det.process_chunk(rms=0.001, chunk_duration_sec=0.5) is False

    assert det.speech_detected is False
    assert det.triggered is False
    assert fired == []


def test_silence_detector_triggers_once_after_speech_and_silence():
    fired = []
    det = SilenceDetector(
        silence_duration_sec=1.5,
        rms_threshold=0.02,
        on_silence_timeout=lambda: fired.append(True),
    )

    # Speech detected
    assert det.process_chunk(rms=0.05, chunk_duration_sec=0.5) is False
    assert det.speech_detected is True

    # Silence accumulates: 0.5s, 1.0s, 1.5s -> triggers!
    assert det.process_chunk(rms=0.005, chunk_duration_sec=0.5) is False
    assert det.process_chunk(rms=0.005, chunk_duration_sec=0.5) is False
    assert det.process_chunk(rms=0.005, chunk_duration_sec=0.5) is True
    assert det.triggered is True
    assert len(fired) == 1

    # Subsequent chunks do not re-trigger
    assert det.process_chunk(rms=0.001, chunk_duration_sec=1.0) is False
    assert len(fired) == 1


def test_silence_detector_resets_timer_when_speech_resumes():
    fired = []
    det = SilenceDetector(
        silence_duration_sec=2.0,
        rms_threshold=0.02,
        on_silence_timeout=lambda: fired.append(True),
    )

    det.process_chunk(rms=0.06, chunk_duration_sec=0.5)
    det.process_chunk(rms=0.001, chunk_duration_sec=1.5)
    assert det.triggered is False

    # User speaks again -> timer resets
    det.process_chunk(rms=0.05, chunk_duration_sec=0.5)
    assert det.silent_elapsed == 0.0

    det.process_chunk(rms=0.001, chunk_duration_sec=1.5)
    assert det.triggered is False
    assert fired == []

    # Complete 2.0s silence -> triggers
    assert det.process_chunk(rms=0.001, chunk_duration_sec=0.5) is True
    assert len(fired) == 1
