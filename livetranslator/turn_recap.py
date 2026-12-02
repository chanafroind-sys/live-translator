"""Their whole turn, read clearly afterwards: live English captions while
they talk, then one accurate Hebrew translation of everything they said.

The live Hebrew voice (incoming_stream.py) translates clause by clause, so
it is fast but sometimes loses the meaning. This runs next to it:

    recognizer partials -> TurnRecap.heard()  -> on_caption(english so far)
    recognizer commits  -> TurnRecap.commit()
    no new words for `pause_sec` -> the turn is over
        -> one Claude request with the whole turn, the previous turns and
           their world (their_world.py: who they are, words of their field)
        -> on_turn(english, hebrew, seconds after their last word)

End of turn = every word is final (the recognizer committed it) and no new
word came for `pause_sec` (settings.turn_end_sec). A thinking pause shorter
than that stays inside the turn.

Entry points: TurnRecap(translator, on_caption, on_turn, pause_sec);
.heard(text) / .commit(text) from the recognizer thread; .close().
TurnTracker is the timing logic alone (no threads), for tests;
translate_turn() the translation alone (the lab, tools/lab/engine.py).
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque

from .their_world import their_world

# Only what the recognizer said, nothing about the clause translations: the
# point is a second, independent reading of the whole turn.
SYSTEM = """You translate what an interviewer said in a job interview into \
Hebrew, for the candidate, a woman, to read right after he finishes talking. \
The English comes from live speech recognition, so it can have misheard \
words and missing punctuation; use the earlier turns as context to fix \
obvious recognition errors.

Translate the whole turn accurately and completely: every question, \
point, condition, name and number, in the order he said them. Do not \
shorten, summarize or add anything. Write clear, natural Hebrew; when he \
speaks to her, use feminine forms (e.g. "ספרי לי", "את"). Write English \
names and technical terms in Hebrew letters (e.g. קוברנטיס, דיפלוי), never \
in Latin letters: the display cannot mix directions.

Reply with the Hebrew translation only: no notes, quotes or alternatives."""

# Repeated at the end of each request, where a small fast model follows it
# best: with the rule in the system prompt alone, Haiku still left "Matrix",
# "backend" and "code reviews" in Latin letters (measured on 3 recordings).
REMINDER = ('\n\n(Hebrew letters only, also for names and terms: Matrix -> מטריקס, backend -> בק-אנד, '
            'code review -> קוד ריוויו, Slack -> סלאק. Feminine when speaking to her.)')
PREVIOUS_TURNS = 3
MAX_TOKENS = 4096  # a 2-minute turn is ~500 English words


class TurnTracker:
    """When did their turn end? Pure timing, fed by the recognizer."""

    def __init__(self, pause_sec: float, clock=time.monotonic):
        self.pause_sec, self.clock = pause_sec, clock
        self.final: list[str] = []  # committed parts of this turn
        self.live = ""  # words not committed yet
        self.last_word_at = 0.0

    def caption(self) -> str:
        return " ".join(self.final + [self.live]).strip()

    def heard(self, text: str) -> bool:
        """A partial result; True when it brought new words."""
        if not text or text == self.live:
            return False
        self.live = text
        self.last_word_at = self.clock()
        return True

    def commit(self, text: str) -> None:
        if not self.live:  # a commit with no partial before it is speech too
            self.last_word_at = self.clock()
        if text.strip():
            self.final.append(text.strip())
        self.live = ""

    def take_if_over(self) -> tuple[str, float] | None:
        """(whole turn, when its last word came) once the turn is over.

        Waits for the commit, so the text is final; a commit that never
        comes (connection dropped) still ends the turn after twice the pause.
        """
        if not (self.final or self.live):
            return None
        quiet = self.clock() - self.last_word_at
        if quiet < self.pause_sec or (self.live and quiet < 2 * self.pause_sec):
            return None
        return self.take(), self.last_word_at

    def take(self) -> str:
        """Everything heard in this turn, now (the recording ended); starts a new turn."""
        turn = self.caption()
        self.final, self.live = [], ""
        return turn


def build_prompt(turn: str, previous: list[str], world: str = "") -> str:
    context = "\n".join(f"- {t}" for t in previous)
    return ((f"About him and his company (context only, never add from it):\n{world}\n"
             "Speech recognition splits words of his field it doesn't know into common words "
             '(Kubernetes -> "Cuba or Nets"); translate the word he most likely said.\n\n' if world else "")
            + (f"His earlier turns (context only):\n{context}\n\n" if context else "")
            + f"His turn to translate:\n{turn}" + REMINDER)


class TurnRecap:
    def __init__(self, translator, on_caption, on_turn, pause_sec: float = 1.5, clock=time.monotonic):
        self.translator = translator
        self.on_caption, self.on_turn = on_caption, on_turn
        self.clock = clock
        self.tracker = TurnTracker(pause_sec, clock)
        self.previous: deque[str] = deque(maxlen=PREVIOUS_TURNS)
        self.lock = threading.Lock()
        self.turns: "queue.Queue[tuple[str, float] | None]" = queue.Queue()
        self.closed = threading.Event()
        threading.Thread(target=self._watch, daemon=True, name="turn-watch").start()
        threading.Thread(target=self._translate_loop, daemon=True, name="turn-translate").start()

    # ---- from the recognizer's reader thread -----------------------------
    def heard(self, text: str) -> None:
        with self.lock:
            changed = self.tracker.heard(text)
            caption = self.tracker.caption()
        if changed:
            self.on_caption(caption)

    def commit(self, text: str) -> None:
        with self.lock:
            self.tracker.commit(text)
            caption = self.tracker.caption()
        self.on_caption(caption)

    def close(self) -> None:
        self.closed.set()
        self.turns.put(None)

    # ---- end of turn -> one full translation ------------------------------
    def _watch(self) -> None:
        while not self.closed.wait(0.1):
            with self.lock:
                done = self.tracker.take_if_over()
            if done:
                self.turns.put(done)

    def _translate_loop(self) -> None:
        while True:
            item = self.turns.get()
            if item is None:
                return
            turn, last_word_at = item
            try:
                hebrew = self.translate(turn)
            except Exception as e:  # a missing recap must never stop the app
                print(f"[turn] translation failed: {e}", flush=True)
                continue
            self.previous.append(turn)
            if hebrew:
                self.on_turn(turn, hebrew, self.clock() - last_word_at)

    def translate(self, turn: str) -> str:
        return translate_turn(self.translator, turn, list(self.previous))


def translate_turn(translator, turn: str, previous: list[str]) -> str:
    """The whole turn in Hebrew: Claude with context, else a local translator."""
    ask = getattr(translator, "ask", None)
    if ask is None:  # local translator (no Claude key)
        return translator.translate(turn)
    hebrew = ask(SYSTEM, build_prompt(turn, previous, their_world()), MAX_TOKENS)
    local = getattr(translator, "fallback", None)
    return hebrew or (local.translate(turn) if local else "")
