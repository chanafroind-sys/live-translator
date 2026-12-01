"""StreamCutter: hand out complete clauses while the speaker keeps talking.

    .venv\\Scripts\\python -m unittest tests.test_stream_cut
"""
import unittest

from livetranslator.stream_cut import StreamCutter


def feed(cutter, text):
    """Simulate partials growing one word at a time; collect the pieces."""
    words, out = text.split(), []
    for i in range(1, len(words) + 1):
        out += cutter.partial(" ".join(words[:i]))
    return out


class Cutting(unittest.TestCase):
    def test_clause_is_sent_once_the_recognizer_moved_past_it(self):
        c = StreamCutter()
        self.assertEqual(c.partial("So tell me about your experience,"), [])  # may still change
        self.assertEqual(c.partial("So tell me about your experience, with the"),
                         ["So tell me about your experience,"])
        self.assertEqual(c.partial("So tell me about your experience, with the backend"), [])

    def test_short_clauses_wait_for_more_words(self):
        self.assertEqual(feed(StreamCutter(), "Yes, of course we can do that"), [])

    def test_long_run_without_punctuation_is_cut_before_a_joining_word(self):
        text = "we moved the whole billing service to the new cluster last week and then we started on the reports"
        self.assertEqual(feed(StreamCutter(), text),
                         ["we moved the whole billing service to the new cluster last week"])

    def test_several_ready_clauses_come_out_in_order(self):
        pieces = StreamCutter().partial("First we deploy it, then we test it, and only then we ship it")
        self.assertEqual(pieces, ["First we deploy it,", "then we test it,"])


class Commit(unittest.TestCase):
    def test_commit_returns_only_what_was_not_sent(self):
        c = StreamCutter()
        feed(c, "So tell me about your experience, with the backend refactor")
        self.assertEqual(c.commit("So tell me about your experience with the backend refactor."),
                         "with the backend refactor.")
        self.assertEqual(c.commit("Okay."), "Okay.")  # next utterance starts fresh

    def test_rewritten_partial_sends_nothing_and_commit_settles_it(self):
        c = StreamCutter()
        c.partial("I worked at Matrix, for two years")
        self.assertTrue(c.sent)  # "I worked at Matrix," was sent
        self.assertEqual(c.partial("I worked in matrix IT for two years and"), [])  # the start changed
        self.assertEqual(c.commit("I worked at Matrix for two years and then left."),
                         "for two years and then left.")


if __name__ == "__main__":
    unittest.main()
