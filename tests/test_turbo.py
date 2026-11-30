"""Tests for turbo mode's switching logic (no network, no audio).

    .venv\\Scripts\\python -m unittest discover tests
"""
import os
import unittest
from unittest import mock

from livetranslator.config import Settings
from livetranslator.speak import SpeakPipeline


def _pipeline(voice_pref: str) -> SpeakPipeline:
    s = Settings()
    s.tts_engine = voice_pref
    p = SpeakPipeline(s, models_dir=None, on_line=None, on_status=None, on_error=None)
    p.voices = {"kokoro": "KOKORO", "piper": "PIPER"}  # stand-ins for loaded voices
    p.voice = p.voices[voice_pref]
    return p


class Turbo(unittest.TestCase):
    def test_needs_groq(self):
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            self.assertIsNone(_pipeline("piper").toggle_turbo())

    def test_uses_fast_voice_and_restores_the_preference(self):
        p = _pipeline("kokoro")
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test"}):
            self.assertTrue(p.toggle_turbo())
            self.assertEqual(p.voice, "PIPER")
            self.assertFalse(p.toggle_turbo())
            self.assertEqual(p.voice, "KOKORO")

    def test_voice_switch_during_turbo_waits_until_turbo_ends(self):
        p = _pipeline("piper")
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "test"}), \
                mock.patch("livetranslator.config.save_setting"):
            p.toggle_turbo()
            p.toggle_voice()  # preference -> kokoro, but turbo keeps piper
            self.assertEqual(p.voice, "PIPER")
            p.toggle_turbo()
            self.assertEqual(p.voice, "KOKORO")


if __name__ == "__main__":
    unittest.main()
