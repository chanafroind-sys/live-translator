"""Tests for clause-by-clause cutting of your speech and the Groq quota backup.

No network, no audio devices: speech is a synthetic tone, pauses are quiet
noise, fed in 30 ms frames like the microphone delivers them.

    .venv\\Scripts\\python -m unittest tests.test_clause_cut
"""
import unittest
import urllib.error
from unittest import mock

import numpy as np

from livetranslator.audio import FRAME, SAMPLE_RATE
from livetranslator.clause_cut import is_cut_hallucination, make_speech_segmenter
from livetranslator.config import Settings
from livetranslator.cloud_asr import GroqRecognizer

RNG = np.random.default_rng(0)


def _noise(sec, level=0.0003):
    return RNG.normal(0, level, int(sec * SAMPLE_RATE)).astype(np.float32)


def _speech(sec):
    t = np.arange(int(sec * SAMPLE_RATE)) / SAMPLE_RATE
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32) + _noise(sec)


def _comma(sec=0.4):
    """A comma pause: breath and room noise, well above silence, far below words."""
    return _noise(sec, level=0.002)


def _feed(seg, audio):
    """Return [(time the phrase ended, phrase length, starts_mid_speech)]."""
    out = []
    for i in range(0, len(audio) - FRAME + 1, FRAME):
        phrase = seg.push(audio[i:i + FRAME])
        if phrase is not None:
            out.append(((i + FRAME) / SAMPLE_RATE, len(phrase) / SAMPLE_RATE, seg.starts_mid_speech))
    return out


def _segmenter():
    return make_speech_segmenter(Settings())  # the shipped defaults


class ClauseCut(unittest.TestCase):
    def test_cuts_at_a_comma_without_waiting_for_silence(self):
        audio = np.concatenate([_noise(1), _speech(3), _comma(), _speech(1), _noise(1)])
        phrases = _feed(_segmenter(), audio)
        self.assertEqual(len(phrases), 2)
        ended, _, _ = phrases[0]
        self.assertGreater(ended, 4.25)  # inside the comma...
        self.assertLess(ended, 4.4)  # ...0.3 s into it, before it would count as the end

    def test_no_cut_at_a_comma_before_the_clause_length(self):
        audio = np.concatenate([_noise(1), _speech(1.5), _comma(), _speech(1.5), _noise(1)])
        self.assertEqual(len(_feed(_segmenter(), audio)), 1)

    def test_short_gaps_between_words_are_not_commas(self):
        # Real speech dips ~0.15 s between words; cutting there gave
        # one-word phrases that Whisper misheard.
        words = [part for _ in range(7) for part in (_speech(0.4), _comma(0.15))]
        phrases = _feed(_segmenter(), np.concatenate([_noise(1), *words, _noise(1)]))
        self.assertEqual(len(phrases), 2)
        self.assertGreater(phrases[0][1], 3.5)  # cut only at the 4 s cap

    def test_cap_cuts_at_the_quietest_moment_and_keeps_every_word(self):
        gap = _noise(0.06)  # too short to be a comma
        audio = np.concatenate([_noise(1), _speech(3.4), gap, _speech(2), _noise(1)])
        phrases = _feed(_segmenter(), audio)
        self.assertEqual(len(phrases), 2)
        first, second = phrases
        self.assertAlmostEqual(first[1], 0.3 + 3.4, delta=0.1)  # 300 ms lead-in + words up to the gap
        self.assertFalse(first[2])
        self.assertTrue(second[2])  # began right after a cut at the cap
        self.assertGreater(first[1] + second[1], 5.4)  # nothing dropped

    def test_end_of_speech_still_ends_the_phrase(self):
        phrases = _feed(_segmenter(), np.concatenate([_noise(1), _speech(0.8), _noise(1)]))
        self.assertEqual(len(phrases), 1)


class CutHallucination(unittest.TestCase):
    def test_lone_thanks_after_a_cap_cut_is_dropped(self):
        self.assertTrue(is_cut_hallucination("תודה רבה.", True))
        self.assertTrue(is_cut_hallucination("Thank you!", True))

    def test_real_thanks_is_kept(self):
        self.assertFalse(is_cut_hallucination("תודה רבה.", False))
        self.assertFalse(is_cut_hallucination("תודה רבה על ההזדמנות", True))


class GroqQuotaBackup(unittest.TestCase):
    def _recognizer(self, backup):
        r = GroqRecognizer.__new__(GroqRecognizer)  # no key, no network session
        r.model, r.backup_model, r.context = "whisper-large-v3", backup, ""
        r.failures, r.retry_at = 0, 0.0
        r._fallback = mock.Mock()
        r._fallback.transcribe.return_value = "local"
        return r

    def _busy(self, model):
        if model == "whisper-large-v3":
            raise urllib.error.HTTPError("u", 429, "rate limit", {}, None)
        return {"segments": [{"text": "שלום", "no_speech_prob": 0.0, "avg_logprob": -0.1}]}

    def test_quota_full_uses_the_backup_model(self):
        r = self._recognizer("whisper-large-v3-turbo")
        with mock.patch.object(r, "_send", side_effect=lambda a, m: self._busy(m)) as send:
            self.assertEqual(r.transcribe(np.zeros(16000, np.float32)), "שלום")
        self.assertEqual([c.args[1] for c in send.call_args_list], ["whisper-large-v3", "whisper-large-v3-turbo"])

    def test_without_backup_falls_back_to_local(self):
        r = self._recognizer("")
        with mock.patch.object(r, "_send", side_effect=lambda a, m: self._busy(m)):
            self.assertEqual(r.transcribe(np.zeros(16000, np.float32)), "local")


if __name__ == "__main__":
    unittest.main()
