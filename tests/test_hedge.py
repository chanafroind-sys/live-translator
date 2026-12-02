"""first_to_answer: a slow answer is asked again; the first to start wins.

    .venv\\Scripts\\python -m unittest tests.test_hedge
"""
import time
import unittest

from livetranslator.hedge import first_to_answer


def tries(*plans):
    """plans[i] = (seconds before the first piece, pieces) for try i."""
    started = []

    def attempt(i):
        started.append(i)
        wait, pieces = plans[i]
        time.sleep(wait)
        if isinstance(pieces, Exception):
            raise pieces
        yield from pieces

    return attempt, started


class Hedge(unittest.TestCase):
    def test_a_fast_answer_is_not_asked_twice(self):
        attempt, started = tries((0.05, ["שלום,", "מה נשמע?"]), (0.0, ["X"]))
        self.assertEqual(list(first_to_answer(attempt, 0.3)), ["שלום,", "מה נשמע?"])
        self.assertEqual(started, [0])

    def test_a_slow_answer_loses_to_the_second_try(self):
        attempt, started = tries((1.0, ["slow"]), (0.05, ["fast,", "and whole"]))
        t0 = time.time()
        self.assertEqual(list(first_to_answer(attempt, 0.2)), ["fast,", "and whole"])
        self.assertLess(time.time() - t0, 0.6)
        self.assertEqual(started, [0, 1])

    def test_a_filler_answers_nothing_without_a_second_try(self):
        attempt, started = tries((0.05, []), (0.0, ["X"]))
        self.assertEqual(list(first_to_answer(attempt, 0.3)), [])
        self.assertEqual(started, [0])

    def test_a_failed_second_try_still_waits_for_the_first(self):
        attempt, _ = tries((0.5, ["late but good"]), (0.0, OSError("offline")))
        self.assertEqual(list(first_to_answer(attempt, 0.1)), ["late but good"])


if __name__ == "__main__":
    unittest.main()
