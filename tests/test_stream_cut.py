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

    def test_sentence_end_is_sent_at_once_without_waiting_for_the_next_word(self):
        c = StreamCutter()
        self.assertEqual(c.partial("and quick code reviews."), ["and quick code reviews."])
        self.assertEqual(c.partial("and quick code reviews. Have you"), [])

    def test_trailing_off_is_not_a_sentence_end(self):
        self.assertEqual(StreamCutter().partial("so what I mean is..."), [])


class Commit(unittest.TestCase):
    def test_commit_returns_only_what_was_not_sent(self):
        c = StreamCutter()
        feed(c, "So tell me about your experience, with the backend refactor")
        self.assertEqual(c.commit("So tell me about your experience with the backend refactor."),
                         "with the backend refactor.")
        self.assertEqual(c.commit("Okay."), "Okay.")  # next utterance starts fresh

    def test_rewritten_sent_words_do_not_stop_the_cutting(self):
        c = StreamCutter()
        self.assertEqual(c.partial("And the second thing I wanna understand is, how you"),
                         ["And the second thing I wanna understand is,"])
        # "wanna" became "want to": the next clause still comes out
        self.assertEqual(c.partial("And the second thing I want to understand is, how you work with the team, because we"),
                         ["how you work with the team,"])

    def test_words_joined_differently_lose_nothing(self):
        # seen in her recording: "ה backend" became "ה-backend" and "ב-Java" was lost
        c = StreamCutter(min_words=4, lookahead=1)
        self.assertEqual(c.partial("ושם עבדתי בעיקר על ה backend, ב"), ["ושם עבדתי בעיקר על ה backend,"])
        self.assertEqual(c.partial("ושם עבדתי בעיקר על ה-backend, ב-Java וב-Spring. הפרויקט הכי"),
                         [])  # too short alone: waits for more words
        self.assertEqual(c.commit("ושם עבדתי בעיקר על ה-backend, ב-Java וב-Spring. הפרויקט הכי גדול."),
                         "ב-Java וב-Spring. הפרויקט הכי גדול.")

    def test_rewritten_last_sent_words_do_not_stop_the_cutting(self):
        # her fast recording: the end of what was sent was rewritten, and
        # nothing more was cut until she stopped (50 words at once)
        c = StreamCutter(min_words=4, lookahead=1)
        self.assertEqual(c.partial("כי כל המשתמשים נכנסו באותו זמן והדטבייס לא עמד בהיקף. אז"),
                         ["כי כל המשתמשים נכנסו באותו זמן והדטבייס לא עמד בהיקף."])
        self.assertEqual(c.partial("כי כל המשתמשים נכנסו באותו זמן והדאטה בייס לא עמד בעומס. "
                                   "אז קודם הוספנו קאש בשכבה שלפני הדאטה בייס, ואחר"),
                         ["אז קודם הוספנו קאש בשכבה שלפני הדאטה בייס,"])

    def test_words_the_commit_left_out_are_not_sent_again(self):
        # her 8-minute recording: the recogniser closed the utterance before
        # its last words and started the next one with them
        c = StreamCutter(min_words=3, lookahead=1)
        self.assertEqual(c.partial("מביא לו בקיצור, יש שם המון פיצ'רים."),
                         ["מביא לו בקיצור,", "יש שם המון פיצ'רים."])
        self.assertEqual(c.commit("מביא לו בקיצור,"), "")
        self.assertEqual(c.partial("יש שם"), [])  # still inside what was sent
        self.assertEqual(c.partial("יש שם המון פיצ'רים. אם תרצה אני אפרט לך. ו"),
                         ["אם תרצה אני אפרט לך."])

    def test_a_committed_part_repeated_in_new_spelling_goes_out_once(self):
        # her 10-minute recording: 4 times "asynchronous, supporting many users"
        c = StreamCutter(min_words=3, lookahead=1)
        self.assertEqual(c.commit("לבנות שרת אסנכרוני שתומך בהרבה משתמשים,"),
                         "לבנות שרת אסנכרוני שתומך בהרבה משתמשים,")
        self.assertEqual(c.partial("אסינכרוני שתומך בהרבה משתמשים, לחבר את זה לחברת סליקה חיצונית, ו"),
                         ["לחבר את זה לחברת סליקה חיצונית,"])
        self.assertEqual(c.commit("אסינכרוני שתומך בהרבה משתמשים, לחבר את זה לחברת סליקה חיצונית, ולשמור לוגים."),
                         "ולשמור לוגים.")

    def test_a_commit_that_only_repeats_says_nothing(self):
        c = StreamCutter(min_words=3, lookahead=1)
        c.commit("בין מבחינת זמן, בין מבחינת")
        self.assertEqual(c.commit("מבחינת זמן, בין מבחינת"), "")

    def test_carried_words_are_forgotten_when_the_next_utterance_is_new(self):
        c = StreamCutter(min_words=3, lookahead=1)
        c.partial("מביא לו בקיצור, יש שם המון פיצ'רים.")
        c.commit("מביא לו בקיצור,")
        self.assertEqual(c.partial("ועכשיו משהו אחר לגמרי, ו"), ["ועכשיו משהו אחר לגמרי,"])

    def test_a_guessed_sentence_end_that_changes_is_taken_back(self):
        # her fast recording: "אז קודם עשו את זה." was a guess, rewritten a moment later
        c = StreamCutter(min_words=3, lookahead=1)
        first, guess = c.partial("המערכת נפלה כל בוקר. אז קודם עשו את זה.")
        self.assertEqual((first, first.check), ("המערכת נפלה כל בוקר.", None))
        self.assertEqual(guess, "אז קודם עשו את זה.")
        self.assertFalse(guess.check.decided)
        self.assertEqual(c.partial("המערכת נפלה כל בוקר. אז קודם הוספנו קאש בשכבה, ואחר"),
                         ["אז קודם הוספנו קאש בשכבה,"])
        self.assertFalse(guess.check.wait(0))

    def test_a_guessed_sentence_end_that_stays_stands(self):
        c = StreamCutter(min_words=3, lookahead=1)
        (guess,) = c.partial("אז קודם הוספנו קאש.")
        self.assertEqual(c.partial("אז קודם הוספנו קאש. ואחר כך"), [])
        self.assertTrue(guess.check.decided and guess.check.wait(0))

    def test_a_sentence_that_goes_on_takes_its_half_back(self):
        # her recording: "אני חושבת מהר יותר." went out alone, and the
        # translator made up an ending for it
        c = StreamCutter(min_words=3, lookahead=1)
        (guess,) = c.partial("אני חושבת מהר יותר.")
        self.assertEqual(c.partial("אני חושבת מהר יותר ממה שאני מדברת, ובאנגלית"),
                         ["אני חושבת מהר יותר ממה שאני מדברת,"])
        self.assertFalse(guess.check.stands)

    def test_the_same_text_again_decides_nothing(self):
        c = StreamCutter(min_words=3, lookahead=1)
        (guess,) = c.partial("אז קודם הוספנו קאש.")
        self.assertEqual(c.partial("אז קודם הוספנו קאש."), [])
        self.assertFalse(guess.check.decided)

    def test_a_guess_with_nothing_after_it_stands(self):
        # no newer text: she paused, so the sentence end was real
        c = StreamCutter(min_words=3, lookahead=1)
        (guess,) = c.partial("אז קודם הוספנו קאש.")
        self.assertTrue(guess.check.wait(0.01))
        self.assertEqual(c.commit("אז קודם הוספנו קאש."), "")
        self.assertTrue(guess.check.decided)

    def test_a_commit_can_take_a_guess_back(self):
        c = StreamCutter(min_words=3, lookahead=1)
        (guess,) = c.partial("קולי מבוסס על AI.")
        self.assertEqual(c.commit("קולי מבוסס AI שיושב על המיקרופון שלי."), "קולי מבוסס AI שיושב על המיקרופון שלי.")
        self.assertFalse(guess.check.stands)

    def test_unrecognisable_rewrite_sends_nothing_and_commit_settles_it(self):
        c = StreamCutter()
        c.partial("I worked at Matrix, for two years")
        self.assertTrue(c.sent)  # "I worked at Matrix," was sent
        self.assertEqual(c.partial("We were at a startup, and then we moved"), [])  # nothing matches
        self.assertEqual(c.commit("I worked at Matrix for two years and then left."),
                         "for two years and then left.")


if __name__ == "__main__":
    unittest.main()
