"""Cut a live (streaming) transcript into pieces worth translating now.

Streaming speech recognition (stream_asr.py) sends the words of the current
utterance again and again as they grow ("partials"), then a final
"committed" text once the speaker pauses. Waiting for the commit means
waiting for a pause: with a talkative speaker that is 5-10 s of English
before any Hebrew. Translating every partial means translating half-words.

StreamCutter sits in between: as soon as a clause is complete and stable,
it hands it to the translator while the speaker keeps talking. A clause is
"complete" when it ends at punctuation (or before a joining word such as
"and", "but", "because" once it is long) and has at least `min_words`
words; "stable" when the recogniser has already written at least
`lookahead` words after it, so it will not rewrite that part any more.

Entry points: partial(text) -> pieces ready now; commit(text) -> the rest
of the utterance. Pure logic, no I/O (tests/test_stream_cut.py).
"""
from __future__ import annotations

import re

from .sentence_guess import Check, Piece

_BOUNDARY = re.compile(r"[,;:.!?]$")
_SENTENCE_END = re.compile(r"[^.][.!?]$")  # "today." yes, "I..." no
# Words that begin a new clause; a long run without punctuation may be cut
# just before one of them.
_JOINERS = {"and", "but", "so", "because", "which", "when", "if", "then", "or", "while",
            "although", "where", "since", "that's", "so,"}
PREV_LETTERS = 40  # how much of the last utterance a repeat may cover
REPEAT_TAIL = 12  # its last letters, looked for at the start of the next one
_NORM = re.compile(r"[^\w']+")


def _norm(word: str) -> str:
    return _NORM.sub("", word.lower())


class StreamCutter:
    def __init__(self, min_words: int = 4, lookahead: int = 2, long_words: int = 10):
        self.min_words = min_words
        self.lookahead = lookahead
        # Without punctuation, wait for this many words before cutting at a joiner.
        self.long_words = long_words
        self.sent: list[str] = []  # words of this utterance already handed out
        # The end of the last utterance (letters, all of it sent). The
        # recogniser may start the next one by repeating it: words it left
        # out of the commit ("יש שם המון פיצ'רים." went out twice), or the
        # committed words themselves, spelled anew ("אסנכרוני שתומך בהרבה
        # משתמשים" went out 4 times in her 10-minute recording).
        self.prev = ""
        # The last piece, cut at a sentence end the recogniser may take back
        # (sentence_guess.py): (its Check, the words sent before it).
        self.pending: tuple[Check, list[str]] | None = None
        self._guessed_end = False  # set by _find_cut

    def partial(self, text: str) -> list[str]:
        """Pieces of the growing utterance that are ready to translate."""
        words = text.split()
        self._skip_repeat(words)
        if self.pending and not self._settle_guess(words):
            return []  # shorter than the guessed piece: can't tell yet
        # Re-find where the sent part ends in this version of the text: the
        # recogniser rewrites ("wanna" -> "want to", "ה backend" ->
        # "ה-backend"); counting words then skipped one ("ב-Java" was lost)
        # or stopped cutting until the commit (45 words held, measured).
        end = self._find_sent_end(words)
        if end is None:
            return []
        self.sent = words[:end]
        pieces = []
        while True:
            cut = self._find_cut(words)
            if cut is None:
                return pieces
            check = Check() if self._guessed_end else None
            if check:
                self.pending = (check, self.sent)
            pieces.append(Piece(" ".join(words[len(self.sent):cut]), check))
            self.sent = words[:cut]

    def commit(self, text: str) -> str:
        """The final text of the utterance: return what was not sent yet."""
        words = text.split()
        if self.pending:
            sent = _letters(self.sent)
            if sent.startswith(_letters(words)):
                self.pending[0].decide(True)  # closed before it: see `prev`
                self.pending = None
            else:
                self._settle_guess(words)
        self._skip_repeat(words)
        sent, committed = _letters(self.sent), _letters(words)
        if committed and sent.startswith(committed):
            # everything committed was sent already, and maybe more
            self.prev, self.sent = sent[-PREV_LETTERS:], []
            return ""
        end = self._find_sent_end(words)
        rest = words[end if end is not None else min(len(self.sent), len(words)):]
        self.prev, self.sent = committed[-PREV_LETTERS:], []  # all of it is sent now
        return " ".join(rest)

    def _skip_repeat(self, words: list[str]) -> None:
        """At the start of an utterance, mark as sent what repeats the last one.

        The last letters of the previous utterance are looked for near the
        start of this one; up to there it is the repeat, even if a word in
        it is spelled differently. Once the text has gone past where they
        could be, it is a new utterance after all.
        """
        if self.sent or not self.prev:
            return
        text, tail = _letters(words), self.prev[-REPEAT_TAIL:]
        found = text.find(tail, 0, len(self.prev) + len(tail)) if len(tail) >= 6 else -1
        if found >= 0:
            self.sent = words[:_word_reaching(_ends(words), found + len(tail), len(words))]
            self.prev = ""
        elif len(text) > len(self.prev) + len(tail):
            self.prev = ""

    def _settle_guess(self, words: list[str]) -> bool:
        """Decide the pending guessed piece against a newer text.

        Stands if the newer text still holds all its letters and still ends
        the sentence there. Taken back if the words changed, or if the "."
        is gone and the sentence went on: "אני חושבת מהר יותר." then "...מהר
        יותר ממה שאני מדברת" went out as two halves, and the translator made
        up an ending for the first (seen in her recording). Then the sent
        part goes back to before it, so the whole sentence is cut again.
        False while the newer text is shorter and agrees so far.
        """
        check, before = self.pending
        sent, text = _letters(self.sent), _letters(words)
        if sent.startswith(text):
            return len(text) == len(sent)  # nothing new yet: decide later
        stands = text.startswith(sent)
        if stands:
            last = _word_reaching(_ends(words), len(sent), len(words)) - 1
            stands = bool(_SENTENCE_END.search(words[last]))
        if not stands:
            self.sent = before
        check.decide(stands)
        self.pending = None
        return True

    # ---- internals -------------------------------------------------------
    def _find_cut(self, words: list[str]) -> int | None:
        """Index after the last word of the first ready clause, or None.

        The first, not the longest: each clause goes to the translator (and
        the voice) as early as possible; partial() loops for the next one.
        """
        self._guessed_end = False
        start = len(self.sent)
        last_stable = len(words) - self.lookahead  # words at or after this may still change
        for end in range(start + self.min_words, last_stable + 1):
            if _BOUNDARY.search(words[end - 1]):
                return end
            if end - start >= self.long_words and end < len(words) and self._is_joiner(words[end]):
                return end
        # A sentence that ends the live text: they usually pause after it, so
        # waiting for the next word cost a whole pause (measured ~0.8 s).
        # Punctuation there means the word is complete; a later "." -> ","
        # doesn't change the translation.
        if len(words) - start >= self.min_words and _SENTENCE_END.search(words[-1]):
            self._guessed_end = True  # but it may be a guess: sentence_guess.py
            return len(words)
        return None

    def _is_joiner(self, word: str) -> bool:
        """Does this word open a new clause? (HebrewCutter has its own list.)"""
        return _norm(word) in _JOINERS

    def _find_sent_end(self, words: list[str]) -> int | None:
        """Index after the words already sent, inside a newer version of the text.

        Compared letter by letter, ignoring spaces, hyphens and punctuation,
        so a word split or joined differently ("ה backend" / "ה-backend")
        still lines up. If the sent part itself was rewritten, the last few
        letters sent are looked for near where they were.
        """
        if not self.sent:
            return 0
        sent = _letters(self.sent)
        text, ends = _letters(words), _ends(words)
        if text.startswith(sent):
            return _word_reaching(ends, len(sent), len(words))
        # The last words sent may be the ones rewritten ("והדטבייס לא עמד
        # בהיקף." -> "והדאטה בייס לא עמד בעומס"): anchor on the words before
        # them, then skip as many words as were rewritten. Without this,
        # nothing more was cut until she stopped talking (50 words, measured).
        for rewritten in range(0, 4):
            anchor = _letters(self.sent[:len(self.sent) - rewritten])
            pos = _find_tail(text, anchor)
            if pos is not None:
                end = _word_reaching(ends, pos, len(words)) + rewritten
                return min(end, len(words))
        return None


def _find_tail(text: str, sent: str) -> int | None:
    """Where the last letters of `sent` end inside `text`, near where they were."""
    for size in (12, 6):  # a rewritten word may be inside the longer tail
        tail = sent[-size:]
        if len(tail) < 4:
            return None
        found = text.find(tail, max(0, len(sent) - size - 15), len(sent) + 15)
        if found >= 0:
            return found + len(tail)
    return None


def _word_reaching(ends: list[int], pos: int, count: int) -> int:
    """Index after the first word whose letters reach `pos` (a word only
    partly sent counts as sent: it was translated already)."""
    return next((i + 1 for i, e in enumerate(ends) if e >= pos), count)


def _letters(words: list[str]) -> str:
    return "".join(_norm(w) for w in words)


def _ends(words: list[str]) -> list[int]:
    """Running count of letters after each word (positions in _letters)."""
    ends, total = [], 0
    for w in words:
        total += len(_norm(w))
        ends.append(total)
    return ends
