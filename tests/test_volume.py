"""Tests for the bubble's volume sliders (value maths, no window).

    .venv\Scripts\python -m unittest discover tests
"""
import unittest

from livetranslator.ui_volume import PAD, WIDTH, percent, snap, x_to_value


class SliderMaths(unittest.TestCase):
    def test_snaps_to_tidy_five_percent_steps(self):
        self.assertEqual(snap(0.23), 0.25)
        self.assertEqual(snap(0.15000000000000002), 0.15)

    def test_never_leaves_zero_to_hundred(self):
        self.assertEqual(snap(-0.3), 0.0)
        self.assertEqual(snap(1.7), 1.0)

    def test_track_ends_are_zero_and_full(self):
        self.assertEqual(x_to_value(PAD), 0.0)
        self.assertEqual(x_to_value(WIDTH - PAD), 1.0)
        self.assertEqual(x_to_value(0), 0.0)  # left of the track

    def test_percent_text(self):
        self.assertEqual(percent(0.25), "25%")


if __name__ == "__main__":
    unittest.main()
