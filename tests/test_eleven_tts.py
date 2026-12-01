"""Tests for the ElevenLabs voice's stream decoding and offline fallback
(no network: the cloud call is made to fail on purpose).

    .venv\\Scripts\\python -m unittest discover tests
"""
import io
import os
import unittest
from unittest import mock

import numpy as np

from livetranslator.eleven_tts import RATE, ElevenVoice, pcm_chunks


class PcmChunks(unittest.TestCase):
    def test_odd_byte_boundaries_lose_nothing(self):
        samples = np.arange(-500, 500, dtype=np.int16)
        stream = io.BytesIO(samples.tobytes())
        out = np.concatenate(list(pcm_chunks(stream.read, chunk_bytes=7)))  # odd on purpose
        np.testing.assert_allclose(out, samples.astype(np.float32) / 32768)

    def test_empty_stream(self):
        self.assertEqual(list(pcm_chunks(io.BytesIO(b"").read)), [])


class _LocalVoice:
    sample_rate = 22050

    def speak(self, text):
        yield np.ones(22050, np.float32)  # one second


class Fallback(unittest.TestCase):
    def test_cloud_failure_falls_back_to_local_voice_at_cloud_rate(self):
        with mock.patch.dict(os.environ, {"ELEVENLABS_API_KEY": "test"}):
            v = ElevenVoice("voice", "eleven_v4_turbo", "en", make_fallback=_LocalVoice)
        v.session.request = mock.Mock(side_effect=OSError("offline"))
        out = list(v.speak("hello"))
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]), RATE)  # resampled to 24 kHz: still one second
        self.assertGreater(v.retry_at, 0)  # cloud paused before the next try

    def test_needs_key(self):
        with mock.patch.dict(os.environ, {"ELEVENLABS_API_KEY": ""}):
            with self.assertRaises(RuntimeError):
                ElevenVoice("voice", "m", "en", make_fallback=_LocalVoice)


if __name__ == "__main__":
    unittest.main()
