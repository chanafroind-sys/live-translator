"""Their English -> your Hebrew, clause by clause while they talk.

    capture -> StreamRecognizer (words as they are said, stream_asr.py)
            -> StreamCutter (complete clauses, stream_cut.py)
            -> translator (Claude, sees the previous lines and translations)
            -> subtitles + Hebrew narration

Used by app.Pipeline when streaming recognition is available; otherwise the
pipeline keeps its phrase-based path (pause -> Groq -> Claude).

Load: if clauses arrive faster than they are translated (a fast talker, a
slow network), the waiting ones are sent together as one request, so the
Hebrew never falls further and further behind.

Entry points: StreamingIncoming(...).push(frame); `.failed` tells the caller
to switch to the phrase-based path. `on_piece(english, hebrew, ready_at,
first_at)` reports each piece's timing (tools/measure_incoming.py).
"""
from __future__ import annotations

import queue
import threading
import time

from .stream_asr import StreamRecognizer, keyterms_from_vocabulary
from .stream_cut import StreamCutter


class StreamingIncoming:
    def __init__(self, settings, translator, on_line, on_partial=None, get_narrator=None,
                 get_explainer=None, on_piece=None, language: str = "en"):
        self.translator = translator
        self.on_line = on_line
        self.on_partial = on_partial or (lambda en, he: None)
        self.get_narrator = get_narrator or (lambda: None)
        self.get_explainer = get_explainer or (lambda: None)
        self.on_piece = on_piece or (lambda *a: None)
        self.cutter = StreamCutter(min_words=settings.stream_min_words)
        # (english, ready_at, whole utterance when this piece ends it, else None)
        self.merges = 0  # times translation fell behind (measured by the tool)
        self.pieces: "queue.Queue[tuple[str, float, str | None]]" = queue.Queue()
        self.asr = StreamRecognizer(language, self._partial, self._commit,
                                    silence_sec=settings.stream_silence_sec,
                                    keyterms=keyterms_from_vocabulary())
        threading.Thread(target=self._work_loop, daemon=True, name="incoming-translate").start()

    @property
    def failed(self) -> str | None:
        return self.asr.failed

    def push(self, frame) -> None:
        self.asr.push(frame)

    def close(self) -> None:
        self.asr.close()

    # ---- from the recognizer's reader thread -----------------------------
    def _partial(self, text: str) -> None:
        self.on_partial(text, "")
        for piece in self.cutter.partial(text):
            self.pieces.put((piece, time.time(), None))

    def _commit(self, text: str) -> None:
        self.on_partial("", "")
        self.pieces.put((self.cutter.commit(text), time.time(), text))

    # ---- translation -----------------------------------------------------
    def _take(self) -> tuple[str, float, str | None]:
        """Next piece, merged with any others already waiting (load)."""
        english, ready_at, utterance = self.pieces.get()
        merged = 1
        while True:
            try:
                more, _, more_utt = self.pieces.get_nowait()
            except queue.Empty:
                break
            english = f"{english} {more}".strip()
            utterance = more_utt or utterance
            merged += 1
        if merged > 1:
            self.merges += 1
            print(f"[incoming] behind: merged {merged} pieces", flush=True)
        return english, ready_at, utterance

    def _work_loop(self) -> None:
        while True:
            english, ready_at, utterance = self._take()
            if english:
                self._translate(english, ready_at)
            explainer = self.get_explainer()
            if utterance and explainer:  # after its last piece: never delays a translation
                explainer.submit(utterance)

    def _translate(self, english: str, ready_at: float) -> None:
        narrator = self.get_narrator()
        narrating = bool(narrator and narrator.on.is_set())
        parts, first_at = [], None
        for clause in self.translator.translate_stream(english):
            first_at = first_at or time.time()
            parts.append(clause)
            if narrating:
                narrator.say(clause)
        hebrew = " ".join(parts).strip()
        self.on_piece(english, hebrew, ready_at, first_at)
        if hebrew:  # "" = filler ("uh", "um"): no subtitle
            self.on_line(english, hebrew, (first_at or time.time()) - ready_at)
