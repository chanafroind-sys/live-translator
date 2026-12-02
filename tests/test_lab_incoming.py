"""The lab's English -> Hebrew forms (tools/lab/engine.py, hear.py); no network.

    .venv\\Scripts\\python -m unittest tests.test_lab_incoming
"""
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools" / "lab")]

import engine  # noqa: E402
import hear  # noqa: E402

from livetranslator.config import Settings  # noqa: E402


class FakeRecognizer:
    def __init__(self, language, on_partial, on_commit, **kw):
        self.on_partial, self.on_commit, self.failed = on_partial, on_commit, None

    def push(self, frame):
        pass

    def close(self):
        pass


class Collect:
    def __init__(self):
        self.got = []

    def add(self, text, ready_at):
        self.got.append(text)


def wait_for(cond, timeout=2.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        time.sleep(0.01)
    return cond()


class Forms(unittest.TestCase):
    def make(self, turn_end_sec=0.2):
        settings = Settings()
        settings.turn_end_sec = turn_end_sec
        with mock.patch.object(engine, "StreamRecognizer", FakeRecognizer), \
                mock.patch.object(engine, "keyterms_from_vocabulary", lambda: []), \
                mock.patch.object(engine, "their_terms", lambda: []):
            src = engine.StreamSource(settings, "en", "scribe_v3_live", lambda t: None, lambda t, r: None)
        utter, turn = Collect(), Collect()
        src.views["commit"].append(utter)
        src.views["turn"].append(turn)
        self.addCleanup(src.closed.set)
        return src, utter, turn

    def test_each_pause_and_the_whole_turn(self):
        src, utter, turn = self.make()
        src.asr.on_partial("Tell me about")
        src.asr.on_commit("Tell me about yourself.")
        src.asr.on_partial("Where did")
        src.asr.on_commit("Where did you start?")
        self.assertEqual(utter.got, ["Tell me about yourself.", "Where did you start?"])
        self.assertTrue(wait_for(lambda: turn.got))
        self.assertEqual(turn.got, ["Tell me about yourself. Where did you start?"])

    def test_end_of_recording_ends_the_last_turn(self):
        src, _, turn = self.make(turn_end_sec=30)
        src.asr.on_partial("Any questions")
        src.asr.on_commit("Any questions for us?")
        src.close()
        self.assertEqual(turn.got, ["Any questions for us?"])

    def test_hebrew_side_options_unchanged(self):
        self.assertEqual([o[0] for o in engine.options_for("he")], ["now", "google", "v2", "phrase"])
        self.assertEqual([o[0] for o in engine.options_for("en")], ["now", "utter", "turn", "google"])


class TurnTranslatorContext(unittest.TestCase):
    def test_earlier_turns_are_context(self):
        class Claude:
            asked = []

            def ask(self, system, prompt, max_tokens):
                self.asked.append(prompt)
                return "תרגום"

        claude = Claude()
        tr = engine.TurnTranslator(claude)
        with mock.patch("livetranslator.turn_recap.their_world", lambda: ""):
            self.assertEqual(list(tr.translate_stream("Hi Chani.")), ["תרגום"])
            list(tr.translate_stream("Tell me about yourself."))
        self.assertIn("Hi Chani.", claude.asked[1].split("His turn")[0])


class HearPieces(unittest.TestCase):
    def test_pieces_and_times_without_errors(self):
        results = {"pieces": {"now": [{"target": "שלום", "at": 1.2}, {"target": "[שגיאה: x]", "at": 2.0},
                                      {"target": "", "at": 3.0}]}}
        self.assertEqual(hear.pieces_of(results, "now"), [("שלום", 1.2)])
        self.assertEqual(hear.pieces_of(results, "turn"), [])


if __name__ == "__main__":
    unittest.main()
