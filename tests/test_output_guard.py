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
                     "Unintelligible.", "[inaudible]",
                     # her 8-minute recording, on garbled recognition
                     "Hmm, that's unclear. Possible reading: but the",
                     'a cold snap... no, translating: "the chill stuck"']:
            with self.subTest(text=text):
                self.assertTrue(_is_commentary(text, "x", "en"))

    def test_hebrew_letters_in_english_are_commentary(self):
        self.assertTrue(_is_commentary('Chani\'s sentence: "עודד משתפר" — here it is likely', "עודד משתפר.", "en"))

    def test_she_may_say_unclear_herself(self):
        for text, source in [("And if something is unclear, just tell me.", "ואם משהו לא ברור, תגיד."),
                             ("That could mean a lot of downtime.", "זה יכול להיות הרבה זמן השבתה."),
                             ("I built myself a voice translator.", "בניתי לעצמי מתרגם קולי.")]:
            with self.subTest(text=text):
                self.assertFalse(_is_commentary(text, source, "en"))

    def test_real_sentences_with_one_meta_word_pass(self):
        # Dropped live before: the interviewer heard nothing at all.
        for text, source in [("Hold on, let me close the mic for you.", "רגע, אני אסגור לך את המיקרופון."),
                             ("Let me explain how we scaled it.", "תנו לי להסביר איך הגדלנו את זה."),
                             ("I started with my own translation.", "התחלתי עם תרגום שלי."),
                             ("I built a real-time translation app, and let me show you.",
                              "בניתי אפליקציה לתרגום בזמן אמת, ותנו לי להראות לכם.")]:
            with self.subTest(text=text):
                self.assertFalse(_is_commentary(text, source, "en"))

    def test_two_weak_meta_words_are_commentary(self):
        self.assertTrue(_is_commentary("Wait, the translation should be: hello", "שלום", "en"))

    def test_hebrew_target_rejects_unsaid_english(self):
        self.assertTrue(_is_commentary("Kubernetes-ו-NetExt? No, the phrase is", "Outputs", "he"))

    def test_hebrew_target_keeps_said_names(self):
        self.assertFalse(_is_commentary("לפני זה עבדתי שנתיים ב-Matrix IT", "I spent two years at Matrix IT", "he"))

    def test_normal_translation_passes(self):
        self.assertFalse(_is_commentary("I did a refactor of the entire backend.", "x", "en"))


if __name__ == "__main__":
    unittest.main()
