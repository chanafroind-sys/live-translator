"""A piece cut at a sentence end the recogniser may still take back.

The cutter (stream_cut.py) sends a piece as soon as the live text ends with
"." or "?", without waiting for the next word: that saved a whole pause per
sentence. But on fast speech the recogniser guesses the end of what it heard
("אז קודם עשו את זה.") and half a second later rewrites it ("אז קודם
הוספנו קאש"): in her fast recording 3 of 9 pieces were such guesses, and
the voice would have said them to the interviewer.

So such a piece carries a Check. Translation starts at once (it takes
~0.65 s anyway); the cutter decides the Check on the next partial (~0.3 s
later): the words stayed -> it stands; they changed -> it is taken back and
the corrected words are cut again. The voice waits for the decision only
before speaking, so a piece that stands costs no extra time.

Entry points: Piece(text, check) - a str, so callers that ignore checks keep
working; Check.wait(timeout) -> True if the piece stands (also when no newer
partial came: she paused, so the sentence end was real).
"""
from __future__ import annotations

import threading
import time


class Check:
    def __init__(self):
        self._decided = threading.Event()
        self.stands = True
        self.decided_at: float | None = None  # the voice can't start before this

    def decide(self, stands: bool) -> None:
        self.stands = stands
        self.decided_at = time.time()
        self._decided.set()

    @property
    def decided(self) -> bool:
        return self._decided.is_set()

    def wait(self, timeout: float) -> bool:
        self._decided.wait(timeout)
        return self.stands


class Piece(str):
    """A piece of text to translate; `check` is set when it may be taken back."""

    check: Check | None = None

    def __new__(cls, text: str, check: Check | None = None):
        piece = super().__new__(cls, text)
        piece.check = check
        return piece
