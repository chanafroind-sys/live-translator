"""tools/hear_incoming.py: the Hebrew voice placed as the app would play it; no network.

    .venv\\Scripts\\python -m unittest tests.test_hear_incoming
"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import hear_incoming as hear  # noqa: E402


class FakeVoice:
    """One second of a 0.5 tone per piece, at 24 kHz."""
    sample_rate = 24000

    def speak(self, text):
        yield np.full(24000, 0.5, np.float32)


class Schedule(unittest.TestCase):
    def test_on_time_piece_starts_after_voicing_at_normal_speed(self):
        self.assertEqual(hear.start_and_rate(ready=2.0, prev_end=0.0, waiting_chars=0), (2.2, 1.0))

    def test_late_piece_waits_for_the_voice_and_speeds_up(self):
        start, rate = hear.start_and_rate(ready=2.0, prev_end=6.0, waiting_chars=40)
        self.assertEqual(start, 6.0)
        self.assertGreater(rate, 1.0)
        self.assertLessEqual(rate, 1.3)


class Render(unittest.TestCase):
    def test_pieces_never_overlap_and_english_stays_soft(self):
        english = np.full(16000 * 3, 0.4, np.float32)
        mix, rows = hear.render(english, [("א", 0.5), ("ב", 0.6)], FakeVoice(), duck=0.25)
        self.assertEqual(rows[0]["start"], 0.7)
        self.assertGreaterEqual(rows[1]["start"], rows[0]["end"])
        self.assertAlmostEqual(float(mix[int(0.1 * 24000)]), 0.1, places=3)  # English alone, ducked
        self.assertAlmostEqual(float(mix[int(1.0 * 24000)]), 0.6, places=2)  # voice over it

    def test_last_voiced_second(self):
        audio = np.concatenate([np.full(16000, 0.2, np.float32), np.zeros(16000, np.float32)])
        self.assertAlmostEqual(hear.last_voiced_sec(audio), 1.0, delta=0.03)  # one 30 ms frame


if __name__ == "__main__":
    unittest.main()
