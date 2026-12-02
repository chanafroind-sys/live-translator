"""turn_recap.py: when their turn ends, and what gets translated; no network.

    .venv\\Scripts\\python -m unittest tests.test_turn_recap
"""
import threading
import time
import unittest
from unittest import mock

from livetranslator.config import Settings
from livetranslator.turn_recap import TurnRecap, TurnTracker, build_prompt
from livetranslator.ui_turn import tail


class Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def wait_for(cond, timeout=2.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        time.sleep(0.01)
    return cond()


class Tracker(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.tr = TurnTracker(1.5, self.clock)

    def test_turn_ends_after_the_pause_with_all_committed_parts(self):
        self.tr.heard("Tell me about")
        self.tr.heard("Tell me about your last project.")
        self.tr.commit("Tell me about your last project.")
        self.clock.t += 0.7
        self.tr.heard("What did you")
        self.tr.commit("What did you build there?")
        self.clock.t += 1.4
        self.assertIsNone(self.tr.take_if_over())  # a short thinking pause stays inside the turn
        self.clock.t += 0.2
        self.assertEqual(self.tr.take_if_over(),
                         ("Tell me about your last project. What did you build there?", 100.7))
        self.assertIsNone(self.tr.take_if_over())  # taken once

    def test_waits_for_the_commit_before_ending(self):
        self.tr.heard("So the role is mostly")
        self.clock.t += 1.6
        self.assertIsNone(self.tr.take_if_over())  # words not final yet
        self.tr.commit("So the role is mostly backend.")
        self.assertEqual(self.tr.take_if_over()[0], "So the role is mostly backend.")

    def test_a_lost_commit_still_ends_the_turn(self):
        self.tr.heard("Any questions for me")
        self.clock.t += 3.0
        self.assertEqual(self.tr.take_if_over()[0], "Any questions for me")

    def test_repeated_partial_is_not_new_speech(self):
        self.tr.heard("Great.")
        self.clock.t += 1.0
        self.assertFalse(self.tr.heard("Great."))
        self.tr.commit("Great.")
        self.clock.t += 0.6
        self.assertIsNotNone(self.tr.take_if_over())

    def test_caption_is_the_whole_turn_so_far(self):
        self.tr.commit("First part.")
        self.tr.heard("and the second")
        self.assertEqual(self.tr.caption(), "First part. and the second")

    def test_nothing_said_nothing_to_translate(self):
        self.clock.t += 10
        self.assertIsNone(self.tr.take_if_over())


class FakeClaude:
    def __init__(self):
        self.asked = []

    def ask(self, system, prompt, max_tokens):
        self.asked.append(prompt)
        return "תרגום"


class Recap(unittest.TestCase):
    def test_whole_turn_translated_once_with_earlier_turns_as_context(self):
        clock, claude, captions, turns = Clock(), FakeClaude(), [], []
        recap = TurnRecap(claude, captions.append, lambda en, he, lag: turns.append((en, he, lag)), 1.5, clock)
        try:
            recap.heard("Hi Chana,")
            recap.commit("Hi Chana, thanks for coming.")
            clock.t += 1.5
            self.assertTrue(wait_for(lambda: turns))
            recap.heard("So tell me")
            recap.commit("So tell me about yourself.")
            clock.t += 2.0
            self.assertTrue(wait_for(lambda: len(turns) == 2))
        finally:
            recap.close()
        self.assertEqual(captions[:2], ["Hi Chana,", "Hi Chana, thanks for coming."])
        self.assertEqual(turns[0], ("Hi Chana, thanks for coming.", "תרגום", 1.5))
        self.assertIn("Hi Chana, thanks for coming.", claude.asked[1].split("His turn")[0])
        self.assertIn("His turn to translate:\nSo tell me about yourself.", claude.asked[1])

    def test_claude_failure_falls_back_to_the_local_translator(self):
        class Down:
            def ask(self, *a):
                return ""

            class fallback:
                @staticmethod
                def translate(text):
                    return f"LOCAL({text})"

        recap = TurnRecap(Down(), lambda en: None, lambda *a: None)
        recap.close()
        self.assertEqual(recap.translate("Hello."), "LOCAL(Hello.)")

    def test_local_translator_without_claude(self):
        class Local:
            def translate(self, text):
                return f"HE({text})"

        recap = TurnRecap(Local(), lambda en: None, lambda *a: None)
        recap.close()
        self.assertEqual(recap.translate("Hello."), "HE(Hello.)")

    def test_prompt_without_history_is_just_the_turn(self):
        self.assertTrue(build_prompt("Hello.", []).startswith("His turn to translate:\nHello.\n"))


class Wiring(unittest.TestCase):
    """StreamingIncoming hands commits on, so the recap sees final text."""

    def test_commit_reaches_on_commit(self):
        from livetranslator import incoming_stream

        class FakeRecognizer:
            def __init__(self, language, on_partial, on_commit, **kw):
                self.on_partial, self.on_commit, self.failed = on_partial, on_commit, None

        class Quiet:
            def translate_stream(self, text):
                return iter(())

        got = []
        with mock.patch.object(incoming_stream, "StreamRecognizer", FakeRecognizer), \
                mock.patch.object(incoming_stream, "keyterms_from_vocabulary", lambda: []), \
                mock.patch.object(incoming_stream, "their_terms", lambda: []):
            inc = incoming_stream.StreamingIncoming(Settings(), Quiet(), on_line=lambda *a: None,
                                                    on_commit=got.append)
        inc.asr.on_commit("That's all from me.")
        self.assertEqual(got, ["That's all from me."])


class Panel(unittest.TestCase):
    """The window panel: English above, full Hebrew below, old Hebrew greys out."""

    def test_caption_then_turn_then_next_turn(self):
        import tkinter as tk

        from livetranslator.ui_turn import FULL, MUTED, TurnPanel

        root = tk.Tk()
        root.withdraw()
        try:
            panel = TurnPanel(root, Settings(), 600)
            panel.frame.pack()
            panel.caption("Tell me")
            self.assertEqual(panel.english.cget("text"), "Tell me")
            self.assertEqual(panel.hebrew.winfo_manager(), "")  # nothing to show yet
            panel.turn("Tell me about yourself.", "ספרי לי על עצמך.")
            self.assertIn("ספרי לי על עצמך.", panel.hebrew.cget("text"))
            self.assertEqual(panel.hebrew.cget("fg"), FULL)
            panel.caption("Next question")
            self.assertEqual(panel.hebrew.cget("fg"), MUTED)
            self.assertEqual(panel.frame.pack_slaves(), [panel.english, panel.hebrew])
            panel.clear()
            self.assertEqual(panel.frame.pack_slaves(), [])
        finally:
            root.destroy()


class CaptionTail(unittest.TestCase):
    def test_short_text_unchanged(self):
        self.assertEqual(tail("Tell me  about it."), "Tell me about it.")

    def test_long_text_keeps_the_end_from_a_word(self):
        text = " ".join(f"word{i}" for i in range(100))
        out = tail(text, 50)
        self.assertTrue(out.startswith("…word"))
        self.assertTrue(out.endswith("word99"))
        self.assertLessEqual(len(out), 51)


if __name__ == "__main__":
    unittest.main()
