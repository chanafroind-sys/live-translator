"""Tests that your plain voice can't fall behind in the pass-through mixer.

    .venv\\Scripts\\python -m unittest discover tests
"""
import queue
import unittest

import numpy as np

from livetranslator.speak import MAX_BACKLOG_FRAMES, catch_up


def _frames(n):
    return [np.full(480, i, np.float32) for i in range(n)]


class CatchUp(unittest.TestCase):
    def test_small_backlog_is_left_alone(self):
        q = queue.Queue()
        for f in _frames(MAX_BACKLOG_FRAMES):
            q.put(f)
        current = np.zeros(480, np.float32)
        self.assertIs(catch_up(q, current), current)
        self.assertEqual(q.qsize(), MAX_BACKLOG_FRAMES)

    def test_big_backlog_skips_to_recent_audio(self):
        q = queue.Queue()
        for f in _frames(50):  # 1.5 s piled up
            q.put(f)
        frame = catch_up(q, np.zeros(480, np.float32))
        self.assertEqual(q.qsize(), MAX_BACKLOG_FRAMES)
        self.assertEqual(frame[0], 50 - MAX_BACKLOG_FRAMES - 1)  # jumped forward


if __name__ == "__main__":
    unittest.main()
