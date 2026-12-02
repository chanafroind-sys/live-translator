"""StreamingIncoming: clauses go to translation while they talk; no network.

    .venv\\Scripts\\python -m unittest tests.test_incoming_stream
"""
import threading
import time
import unittest
from unittest import mock

from livetranslator.config import Settings


class FakeRecognizer:
    def __init__(self, language, on_partial, on_commit, **kw):
        self.on_partial, self.on_commit = on_partial, on_commit
        self.failed = None

    def push(self, frame):
        pass

    def close(self):
        pass


class SlowTranslator:
    """Records what it was asked; the first call blocks until released."""

    def __init__(self):
        self.asked, self.release = [], threading.Event()

    def translate_stream(self, text):
        self.asked.append(text)
        if len(self.asked) == 1:
            self.release.wait(2)
        yield f"HE({text})"


def make(translator, lines):
    from livetranslator import incoming_stream

    with mock.patch.object(incoming_stream, "StreamRecognizer", FakeRecognizer), \
            mock.patch.object(incoming_stream, "keyterms_from_vocabulary", lambda: []), \
            mock.patch.object(incoming_stream, "their_terms", lambda: []):
        return incoming_stream.StreamingIncoming(Settings(), translator, on_line=lambda en, he, lag: lines.append(he))


def wait_for(cond, timeout=2.0):
    end = time.time() + timeout
    while not cond() and time.time() < end:
        time.sleep(0.01)
    return cond()


class Flow(unittest.TestCase):
    def test_clause_is_translated_before_the_speaker_stops(self):
        tr, lines = SlowTranslator(), []
        tr.release.set()
        inc = make(tr, lines)
        inc.asr.on_partial("So tell me about your experience, with the")
        self.assertTrue(wait_for(lambda: lines))
        self.assertEqual(tr.asked, ["So tell me about your experience,"])
        inc.asr.on_commit("So tell me about your experience with the backend.")
        self.assertTrue(wait_for(lambda: len(lines) == 2))
        self.assertEqual(tr.asked[1], "with the backend.")

    def test_pieces_waiting_while_behind_are_sent_together(self):
        tr, lines = SlowTranslator(), []
        inc = make(tr, lines)
        inc.asr.on_partial("First we deploy it, then we")
        self.assertTrue(wait_for(lambda: tr.asked))  # the translator is now busy
        inc.asr.on_partial("First we deploy it, then we test it, and only")
        inc.asr.on_commit("First we deploy it, then we test it, and only then we ship it.")
        tr.release.set()
        self.assertTrue(wait_for(lambda: len(tr.asked) == 2))
        self.assertEqual(tr.asked[1], "then we test it, and only then we ship it.")
        self.assertEqual(inc.merges, 1)


class GuessedSentenceEnd(unittest.TestCase):
    """A sentence end the recognizer only guessed is never said twice."""

    def test_taken_back_piece_is_not_shown(self):
        from livetranslator.sentence_guess import Check, Piece

        tr, lines = SlowTranslator(), []
        tr.release.set()
        inc = make(tr, lines)
        check = Check()
        inc.pieces.put((Piece("Did you deploy it to Cuba.", check), time.time(), None))
        self.assertTrue(wait_for(lambda: tr.asked))
        check.decide(False)
        inc.pieces.put((Piece("Did you deploy it to Kubernetes yourself?"), time.time(), None))
        self.assertTrue(wait_for(lambda: lines))
        time.sleep(0.05)
        self.assertEqual(lines, ["HE(Did you deploy it to Kubernetes yourself?)"])

    def test_standing_piece_is_shown(self):
        from livetranslator.sentence_guess import Check, Piece

        tr, lines = SlowTranslator(), []
        tr.release.set()
        inc = make(tr, lines)
        check = Check()
        check.decide(True)
        inc.pieces.put((Piece("Tell me about yourself.", check), time.time(), None))
        self.assertTrue(wait_for(lambda: lines))

    def test_waiting_piece_taken_back_is_not_merged(self):
        from livetranslator.incoming_stream import _join
        from livetranslator.sentence_guess import Check, Piece

        guess, later = Check(), Check()
        guess.decide(False)
        joined = _join(Piece("to Cuba.", guess), Piece("to Kubernetes yourself?", later))
        self.assertEqual(joined, "to Kubernetes yourself?")
        joined = _join("First,", Piece("then this.", later))
        self.assertEqual((joined, joined.check), ("First, then this.", later))


if __name__ == "__main__":
    unittest.main()
