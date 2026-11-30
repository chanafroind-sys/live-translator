"""Tests for the guard that keeps the model's own notes out of the live voice.

Every case here was seen live: whatever the guard lets through is spoken to
the other side of the call.

    .venv\\Scripts\\python -m unittest discover tests
"""
import unittest

from livetranslator.claude_translate import _is_commentary, split_aside


class SplitAside(unittest.TestCase):
    def test_parenthesis_note_is_cut(self):
        chunk = 'Mostly I deal with AI and... (the recognizer is cut off here: "בחביית" may be misheard)'
        self.assertEqual(split_aside(chunk), ("Mostly I deal with AI and... ", True))

    def test_second_line_is_cut(self):
        self.assertEqual(split_aside("Hello everyone.\n\nWait, let me correct that"), ("Hello everyone.", True))

    def test_bracket_is_cut(self):
        self.assertEqual(split_aside("I moved it [unclear]"), ("I moved it ", True))

    def test_plain_translation_passes(self):
        self.assertEqual(split_aside("I did a refactor of the backend."), ("I did a refactor of the backend.", False))


class IsCommentary(unittest.TestCase):
    def test_meta_phrases(self):
        for text in ["Kubernetes-ו-NetExt? No, the phrase is:", "Wait, let me correct that",
                     "the recognizer is cut off here", "I'm leaving it as is", "this may be misheard",
                     "Unintelligible.", "[inaudible]"]:
            with self.subTest(text=text):
                self.assertTrue(_is_commentary(text, "x", "en"))

    def test_hebrew_target_rejects_unsaid_english(self):
        self.assertTrue(_is_commentary("Kubernetes-ו-NetExt? No, the phrase is", "Outputs", "he"))

    def test_hebrew_target_keeps_said_names(self):
        self.assertFalse(_is_commentary("לפני זה עבדתי שנתיים ב-Matrix IT", "I spent two years at Matrix IT", "he"))

    def test_normal_translation_passes(self):
        self.assertFalse(_is_commentary("I did a refactor of the entire backend.", "x", "en"))


if __name__ == "__main__":
    unittest.main()
