"""Tests for streaming your Hebrew clause by clause (no network, no audio).

    .venv\\Scripts\\python -m unittest tests.test_speak_stream
"""
import time
import unittest
from unittest import mock

from livetranslator.config import Settings
from livetranslator.sentence_guess import Check, Piece
from livetranslator.speak_stream import HebrewCutter, SpeechStream, is_he_joiner


def _cutter():
    s = Settings()
    return HebrewCutter(min_words=s.speak_stream_min_words, lookahead=s.speak_stream_lookahead)


class Cutter(unittest.TestCase):
    def test_clause_goes_out_once_the_next_word_is_written(self):
        c = _cutter()
        self.assertEqual(c.partial("בתפקיד האחרון שלי הובלתי צוות,"), [])  # the comma may still change
        self.assertEqual(c.partial("בתפקיד האחרון שלי הובלתי צוות, ובניתי"), ["בתפקיד האחרון שלי הובלתי צוות,"])

    def test_short_bits_wait_for_more_words(self):
        self.assertEqual(_cutter().partial("כן, אז ככה"), [])

    def test_commit_returns_only_what_was_not_sent(self):
        c = _cutter()
        c.partial("הבעיה הכי גדולה הייתה העומס, אז עברנו")
        self.assertEqual(c.commit("הבעיה הכי גדולה הייתה העומס, אז עברנו למיקרוסרוויסים."), "אז עברנו למיקרוסרוויסים.")

    def test_long_run_without_commas_is_cut_before_a_clause_opener(self):
        words = "אני עובדת כבר חמש שנים בתור מפתחת בצוות קטן של סטארטאפ בתל אביב אבל עכשיו אני מחפשת"
        pieces = _cutter().partial(words)
        self.assertEqual(pieces, ["אני עובדת כבר חמש שנים בתור מפתחת בצוות קטן של סטארטאפ בתל אביב"])

    def test_clause_openers(self):
        for w in ("אבל", "כי", "ובניתי", "כשעברנו", "ולכן,"):
            self.assertTrue(is_he_joiner(w), w)
        for w in ("ו", "צוות", "כש", "מערכת"):
            self.assertFalse(is_he_joiner(w), w)


class Stream(unittest.TestCase):
    def test_pieces_flow_from_partials_and_commit(self):
        got = []
        with mock.patch("livetranslator.speak_stream.StreamRecognizer") as rec:
            stream = SpeechStream(Settings(), lambda he, t: got.append(he))
        self.assertEqual(rec.call_args.args[0], "he")
        stream._partial("מה שהכי חשוב לי זה קוד נקי, ולכן")
        stream._commit("מה שהכי חשוב לי זה קוד נקי, ולכן אני כותבת טסטים.")
        self.assertEqual(got, ["מה שהכי חשוב לי זה קוד נקי,", "ולכן אני כותבת טסטים."])

    def test_sentence_end_goes_out_without_waiting_for_your_next_word(self):
        c = HebrewCutter(min_words=4, lookahead=1)
        self.assertEqual(c.partial("אני מפתחת תוכנה כבר שלוש שנים."), ["אני מפתחת תוכנה כבר שלוש שנים."])

    def test_your_voice_uses_the_fast_live_model(self):
        s = Settings()
        with mock.patch("livetranslator.speak_stream.StreamRecognizer") as rec:
            SpeechStream(s, lambda he, t: None)
        self.assertEqual(rec.call_args.kwargs["model"], s.stream_model)


class SpeakFallback(unittest.TestCase):
    def _pipeline(self):
        from livetranslator.speak import SpeakPipeline

        p = SpeakPipeline(Settings(), models_dir=None, on_line=None, on_status=None, on_error=None)
        p.enabled.set()
        return p

    def test_refused_stream_falls_back_to_the_phrase_path(self):
        p = self._pipeline()
        with mock.patch("livetranslator.speak_stream.StreamRecognizer") as rec:
            rec.return_value.failed = "HTTP 401: missing the permission speech_to_text"
            self.assertIsNone(p._stream())
        self.assertTrue(p.stream_off)
        self.assertIsNone(p._stream())  # and stays on the phrase path

    def test_turbo_uses_the_phrase_path(self):
        p = self._pipeline()
        p.turbo = True
        self.assertIsNone(p._stream())

    def test_pieces_go_to_translation_but_fillers_do_not(self):
        p = self._pipeline()
        p._stream_piece("אממ", 1.0)
        p._stream_piece("אני מפתחת כבר חמש שנים,", 2.0)
        self.assertEqual(p.texts.get_nowait(), ("אני מפתחת כבר חמש שנים,", 2.0, False))
        self.assertTrue(p.texts.empty())

    def _voice(self, piece):
        """Run the voice loop on one piece; returns (what was voiced, the fake translator)."""
        import threading

        p = self._pipeline()
        p.on_line = lambda *a: None
        p.translator = mock.Mock()
        p.translator.translate_stream = lambda text: iter(["So first we added a cache."])
        voiced = []
        p._queue_voice = lambda clause: voiced.append(clause) or 1.0
        p.texts.put((piece, 1.0, False))
        loop = threading.Thread(target=p._voice_loop, daemon=True)
        loop.start()
        time.sleep(0.3)
        p.stopping.set()
        loop.join(1)
        return voiced, p.translator

    def test_a_taken_back_guess_is_not_spoken(self):
        check = Check()
        check.decide(False)
        voiced, translator = self._voice(Piece("אז קודם עשו את זה.", check))
        self.assertEqual(voiced, [])
        translator.forget.assert_called_once_with("אז קודם עשו את זה.")

    def test_a_guess_that_stands_is_spoken(self):
        check = Check()
        check.decide(True)
        voiced, _ = self._voice(Piece("אז קודם הוספנו קאש.", check))
        self.assertEqual(voiced, ["So first we added a cache."])


if __name__ == "__main__":
    unittest.main()
