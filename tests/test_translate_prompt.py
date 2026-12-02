"""What ClaudeTranslator adds to every phrase, per direction (no network).

    .venv\\Scripts\\python -m unittest tests.test_translate_prompt
"""
import os
import unittest
from unittest import mock

from livetranslator.claude_translate import HALF_SENTENCE_REMINDER, ClaudeTranslator


def _translator(src, tgt):
    with mock.patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test"}):
        return ClaudeTranslator(src, tgt, "claude-haiku-5-5", "", fallback=None)


class Reminder(unittest.TestCase):
    def test_your_voice_is_told_not_to_complete_half_sentences(self):
        self.assertEqual(_translator("he", "en").reminder, HALF_SENTENCE_REMINDER)

    def test_their_voice_keeps_the_hebrew_letters_reminder(self):
        reminder = _translator("en", "he").reminder
        self.assertIn("Hebrew letters only", reminder)
        self.assertNotIn("half a sentence", reminder)


if __name__ == "__main__":
    unittest.main()
