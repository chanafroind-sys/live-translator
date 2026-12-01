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

_BOUNDARY = re.compile(r"[,;:.!?]$")
# Words that begin a new clause; a long run without punctuation may be cut
# just before one of them.
_JOINERS = {"and", "but", "so", "because", "which", "when", "if", "then", "or", "while",
            "although", "where", "since", "that's", "so,"}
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

    def partial(self, text: str) -> list[str]:
        """Pieces of the growing utterance that are ready to translate."""
        words = text.split()
        if not self._still_agrees(words):
            return []  # the recogniser rewrote what we sent; the commit will settle it
        pieces = []
        while True:
            cut = self._find_cut(words)
            if cut is None:
                return pieces
            pieces.append(" ".join(words[len(self.sent):cut]))
            self.sent = words[:cut]

    def commit(self, text: str) -> str:
        """The final text of the utterance: return what was not sent yet."""
        words = text.split()
        rest = words[self._aligned_end(words):]
        self.sent = []
        return " ".join(rest)

    # ---- internals -------------------------------------------------------
    def _still_agrees(self, words: list[str]) -> bool:
        n = len(self.sent)
        return len(words) >= n and all(_norm(a) == _norm(b) for a, b in zip(words[:n], self.sent))

    def _find_cut(self, words: list[str]) -> int | None:
        """Index after the last word of the first ready clause, or None.

        The first, not the longest: each clause goes to the translator (and
        the voice) as early as possible; partial() loops for the next one.
        """
        start = len(self.sent)
        last_stable = len(words) - self.lookahead  # words at or after this may still change
        for end in range(start + self.min_words, last_stable + 1):
            if _BOUNDARY.search(words[end - 1]):
                return end
            if end - start >= self.long_words and end < len(words) and _norm(words[end]) in _JOINERS:
                return end
        return None

    def _aligned_end(self, words: list[str]) -> int:
        """Where the sent words end inside the committed text.

        The commit may differ slightly from the partials (a word merged or
        re-spelled), so match on the last sent words instead of counting.
        """
        n = len(self.sent)
        if n == 0:
            return 0
        tail = [_norm(w) for w in self.sent[-3:]]
        norm = [_norm(w) for w in words]
        best, best_gap = None, None
        for i in range(len(norm) - len(tail) + 1):
            if norm[i:i + len(tail)] == tail:
                gap = abs(i + len(tail) - n)
                if best_gap is None or gap < best_gap:
                    best, best_gap = i + len(tail), gap
        if best is not None and best_gap <= 3:
            return best
        return min(n, len(words))
