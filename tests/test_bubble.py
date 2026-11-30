"""Tests for the floating bubble's state logic (colour and panel rows).

    .venv\\Scripts\\python -m unittest discover tests
"""
import unittest

from livetranslator.config import Settings
from livetranslator.ui_bubble import BLUE, GREEN, GREY, ITEMS, SIZE, bubble_color, place_on_screen, rows


class BubbleColor(unittest.TestCase):
    def test_grey_when_nothing_is_on(self):
        self.assertEqual(bubble_color({}), GREY)

    def test_green_when_my_speech_is_translated(self):
        self.assertEqual(bubble_color({"speak": True, "visible": True}), GREEN)

    def test_blue_when_only_listening_features_are_on(self):
        for key in ("visible", "narrate", "explain"):
            with self.subTest(key=key):
                self.assertEqual(bubble_color({key: True}), BLUE)


class Rows(unittest.TestCase):
    def test_one_row_per_feature_with_state_and_hotkey(self):
        r = rows({"speak": True, "polish": False}, Settings())
        self.assertEqual(len(r), len(ITEMS))
        event, label, on, hotkey = r[0]
        self.assertEqual((event, on, hotkey), ("speak_toggle", True, "Ctrl + Alt + Y"))
        self.assertFalse(r[1][2])  # polish off

    def test_every_row_has_a_hebrew_label(self):
        for _event, label, _on, _hk in rows({}, Settings()):
            self.assertTrue(any("֐" <= ch <= "׿" for ch in label))


class PlaceOnScreen(unittest.TestCase):
    def test_no_saved_position_goes_to_right_edge(self):
        x, y = place_on_screen(-1, -1, 1920, 1080)
        self.assertEqual(x, 1920 - SIZE - 24)

    def test_position_off_screen_is_pulled_back(self):
        # e.g. saved on a second monitor that is now unplugged
        x, y = place_on_screen(3500, 2000, 1920, 1080)
        self.assertLessEqual(x + SIZE, 1920)
        self.assertLessEqual(y + SIZE, 1080)

    def test_position_on_screen_is_kept(self):
        self.assertEqual(place_on_screen(800, 400, 1920, 1080), (800, 400))


if __name__ == "__main__":
    unittest.main()
