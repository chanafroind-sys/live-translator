"""Ask again when the answer is slow; use whichever starts first.

Measured on her recording: most translations start in 0.5-0.8 s, but some
took 2-3 s for the same kind of sentence (Google answered those in 0.4 s).
The delay is in the service, not in the sentence, so a second identical
request usually answers at normal speed. Sending it only after `delay`
keeps the extra cost to the slow ones.

Entry point: first_to_answer(attempt, delay) -> iterator of pieces, where
attempt(i) returns an iterator for try number i (0 = first, 1 = backup).
The losing try keeps running in its own thread and its output is dropped.
"""
from __future__ import annotations

import queue
import threading

_DONE = object()


def first_to_answer(attempt, delay: float):
    events: "queue.Queue" = queue.Queue()

    def run(i: int) -> None:
        try:
            for piece in attempt(i):
                events.put((i, piece))
        except Exception as e:  # a failed try just doesn't win
            print(f"[hedge] try {i}: {e}", flush=True)
        events.put((i, _DONE))

    started, finished, winner = 1, 0, None
    threading.Thread(target=run, args=(0,), daemon=True, name="try-0").start()
    while True:
        try:
            i, piece = events.get(timeout=delay if started == 1 and winner is None else None)
        except queue.Empty:  # nothing yet: ask again in parallel
            started += 1
            threading.Thread(target=run, args=(1,), daemon=True, name="try-1").start()
            continue
        if piece is _DONE:
            finished += 1
            # The winner is done, or every try ended without an answer (a
            # filler, "-", answers nothing; so does a failed backup).
            if i == winner or (winner is None and finished == started):
                return
            continue
        if winner is None:
            winner = i
            if i == 1:
                print("[hedge] the second try answered first", flush=True)
        if i == winner:
            yield piece
