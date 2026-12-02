"""tools/grade_incoming.py: the counting, done in code; no network.

    .venv\\Scripts\\python -m unittest tests.test_grade_incoming
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import grade_incoming as g  # noqa: E402

REF = """# comment
Host: I'm good.
Host: Coming over, was it to land in your current job? Tell me more about it.
Jerry Davis: Yeah.
Jerry Davis: I said, "Leadership is scalable to any size." It doesn't matter.
"""


class Units(unittest.TestCase):
    def test_sentences_with_speakers_short_ones_left_out(self):
        self.assertEqual(g.units(REF), [
            ("Host", "Coming over, was it to land in your current job?"),
            ("Host", "Tell me more about it."),
            ("Jerry Davis", 'I said, "Leadership is scalable to any size."'),
            ("Jerry Davis", "It doesn't matter."),
        ])


class Score(unittest.TestCase):
    def test_partial_is_half_and_skipped_is_missing(self):
        verdicts = [{"n": 1, "verdict": "correct"}, {"n": 2, "verdict": "partial"}, {"n": 3, "verdict": "wrong"}]
        self.assertEqual(g.score(verdicts, 4), 37.5)


class Counts(unittest.TestCase):
    def test_latin_words(self):
        self.assertEqual(g.latin_words("מערכות ה-IT ב-Ames, לא קוברנטיס"), ["IT", "Ames"])

    def test_voice_ends_after_the_speaker(self):
        # 113 Hebrew characters ~ 10 s of voice, ready when they stop at 5 s
        self.assertAlmostEqual(g.voice_end([("א" * 113, 5.0)], 5.0), 10.2, delta=0.1)

    def test_recognition_ignores_extra_spoken_words(self):
        share, diffs = g.recognition("Host: It was a departure for me.",
                                     "So, um, it was, you know, a departure for me")
        self.assertEqual(share, 1.0)
        self.assertEqual(diffs, [])
        share, diffs = g.recognition("Host: You're leaving NASA now.", "you know even NASA now")
        self.assertEqual(diffs, ["re leaving  ->  know even"])
        self.assertAlmostEqual(share, 3 / 5)


if __name__ == "__main__":
    unittest.main()
