"""Your Hebrew -> English while you talk: streaming recognition, cut by meaning.

The phrase path cuts your voice into pieces of audio and recognizes each one
alone. Short pieces lose their context: one-word pieces came back as
nonsense ("דמשאיה", "כדשהי פרגמלי"). Here your voice streams to ElevenLabs
Scribe v2 Realtime (stream_asr.py) like dictation: it hears everything you
said so far and keeps correcting the last words. A clause goes to
translation once the recognizer has written a comma or period after at
least `min_words` words and moved on past it (so it won't rewrite it), or,
in a long run without punctuation, just before a word that opens a new
clause ("אבל", "כי", "ו...").

The stream stays open across your pauses (commit only after a long one):
ending a segment at every comma made the next words lose their context
("60 אחוז" came back as "ש-ש-ש-ש אחוז").

Entry point: SpeechStream(settings, on_piece).push(frame) from speak.py's
segment loop; on_piece(hebrew, ready_at) feeds the translate+voice queue.
`failed` -> speak.py goes back to the phrase path (clause_cut.py).
"""
from __future__ import annotations

import time

from .stream_asr import StreamRecognizer, keyterms_from_vocabulary
from .stream_cut import StreamCutter, _BOUNDARY, _norm

# Words that open a new clause in spoken Hebrew.
HE_JOINERS = {"אבל", "כי", "אז", "לכן", "בגלל", "כאשר", "אם", "או", "אלא", "למרות", "כדי", "שבו", "שבה",
              "ואז", "וגם", "ולכן", "כלומר", "בעצם", "למשל", "כמו"}
# Prefixes that open a clause when glued to a verb or noun: "ובניתי", "כשעברנו".
_JOINER_PREFIXES = ("ו", "כש")


def is_he_joiner(word: str) -> bool:
    w = _norm(word)
    return w in HE_JOINERS or (len(w) >= 4 and w.startswith(_JOINER_PREFIXES))


class HebrewCutter(StreamCutter):
    """StreamCutter with Hebrew clause openers instead of English ones."""

    def _find_cut(self, words: list[str]) -> int | None:
        start = len(self.sent)
        last_stable = len(words) - self.lookahead
        for end in range(start + self.min_words, last_stable + 1):
            if _BOUNDARY.search(words[end - 1]):
                return end
            if end - start >= self.long_words and end < len(words) and is_he_joiner(words[end]):
                return end
        return None


class SpeechStream:
    def __init__(self, settings, on_piece):
        self.on_piece = on_piece
        self.cutter = HebrewCutter(min_words=settings.speak_stream_min_words,
                                   lookahead=settings.speak_stream_lookahead)
        self.asr = StreamRecognizer("he", self._partial, self._commit,
                                    silence_sec=settings.speak_stream_commit_sec,
                                    keyterms=keyterms_from_vocabulary())

    @property
    def failed(self) -> str | None:
        return self.asr.failed

    def push(self, frame) -> None:
        self.asr.push(frame)

    def close(self) -> None:
        self.asr.close()

    # ---- from the recognizer's reader thread -----------------------------
    def _partial(self, text: str) -> None:
        for piece in self.cutter.partial(text):
            self.on_piece(piece, time.time())

    def _commit(self, text: str) -> None:
        rest = self.cutter.commit(text)
        if rest:
            self.on_piece(rest, time.time())
