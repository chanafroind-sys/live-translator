"""Tempo: faster narration with the same pitch, only when behind.

    .venv\\Scripts\\python -m unittest tests.test_tempo
"""
import unittest

import numpy as np

from livetranslator.tempo import MAX_RATE, Stretcher, rate_for

RATE = 24000


def tone(freq=220.0, sec=2.0):
    t = np.arange(int(RATE * sec)) / RATE
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def stretch_streamed(x, rate, chunk=2400):
    s = Stretcher(rate, RATE)
    out = [s.process(x[i:i + chunk]) for i in range(0, len(x), chunk)]
    return np.concatenate(out + [s.flush()])


def main_freq(x):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    return np.argmax(spec) * RATE / len(x)


class Policy(unittest.TestCase):
    def test_normal_speed_until_there_is_a_backlog(self):
        self.assertEqual(rate_for(0.0), 1.0)
        self.assertEqual(rate_for(0.8), 1.0)
        self.assertGreater(rate_for(2.0), 1.0)
        self.assertEqual(rate_for(10.0), MAX_RATE)


class Stretching(unittest.TestCase):
    def test_rate_one_passes_audio_untouched(self):
        x = tone()
        self.assertTrue(np.array_equal(stretch_streamed(x, 1.0), x))

    def test_faster_is_shorter_by_the_rate(self):
        x = tone(sec=3.0)
        y = stretch_streamed(x, 1.25)
        self.assertAlmostEqual(len(y) / len(x), 1 / 1.25, delta=0.03)

    def test_pitch_is_kept(self):
        y = stretch_streamed(tone(220.0, 3.0), 1.3)
        self.assertAlmostEqual(main_freq(y[RATE // 2:-RATE // 2]), 220.0, delta=3.0)

    def test_no_clicks_from_window_joins(self):
        y = stretch_streamed(tone(220.0, 2.0), 1.2)
        body = y[2000:-2000]
        self.assertLess(np.abs(np.diff(body)).max(), 0.05)  # a 220 Hz tone at 0.5 moves < 0.03/sample


if __name__ == "__main__":
    unittest.main()
