"""Tests for the word error rate used by tools/measure_speak.py.

    .venv\\Scripts\\python -m unittest tests.test_measure_speak
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from measure_speak import wer, words  # noqa: E402


class WordErrorRate(unittest.TestCase):
    def test_punctuation_and_hyphens_do_not_count(self):
        self.assertEqual(words("הכנסנו קוברנטיס ו-CI/CD, מהר!"), ["הכנסנו", "קוברנטיס", "ו", "ci", "cd", "מהר"])

    def test_identical_text_is_zero(self):
        self.assertEqual(wer("שלום, ותודה שהזמנתם אותי.", "שלום ותודה שהזמנתם אותי")[0], 0)

    def test_wrong_missing_and_extra_words(self):
        rate, diffs = wer("אני מפתחת תוכנה כבר שש שנים", "אני מפתחת תוכנית כבר שנים רבות")
        self.assertAlmostEqual(rate, 3 / 6)
        self.assertEqual(diffs, ["תוכנה  ->  תוכנית", "שש  ->  -", "-  ->  רבות"])


if __name__ == "__main__":
    unittest.main()
