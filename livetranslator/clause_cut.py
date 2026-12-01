"""Cut your speech at every comma-sized pause, so the English starts sooner.

The plain PhraseSegmenter waits for 0.4 s of silence or a hard cap, so a long
sentence was translated only after it ended (~7-9 s after you started). This
segmenter also ends a phrase at a short dip in loudness (a comma, a breath)
once the phrase is about a second long. If you talk on without any dip, the
phrase is still cut at a cap, but at the quietest moment of its last second,
between words, and the rest starts the next phrase.

A comma pause is not silence: room noise and breath keep it above the
silence threshold, but it is ~50x quieter than your words. So a "dip" is
measured against your own speech level, learned as you talk.

Used by speak.py (live) and app.run_speak_file (--speak-file tests) through
make_speech_segmenter(); the subtitles direction keeps PhraseSegmenter.
"""
from __future__ import annotations

import numpy as np

from .audio import FRAME, SAMPLE_RATE, PhraseSegmenter

DIP_RATIO = 0.05  # a dip is quieter than 5% of your usual speech loudness
_LEVEL_GATE = 20  # frames this many times above the noise floor are words
_SPLIT_WINDOW = int(1.0 * SAMPLE_RATE / FRAME)  # where to look for a gap at the cap
# Whisper's favourite invention when a phrase starts mid-word.
_CUT_HALLUCINATIONS = {"תודה", "תודה רבה", "thank you", "thank you very much"}


def _rms(frame: np.ndarray) -> float:
    return float(np.sqrt(np.mean(frame * frame)))


class ClauseSegmenter(PhraseSegmenter):
    def __init__(self, threshold: float, silence_end_sec: float, max_phrase_sec: float,
                 clause_sec: float, pause_sec: float):
        super().__init__(threshold, silence_end_sec, max_phrase_sec, adaptive=True)
        # The cap is handled here (split between words), never by the base class.
        self.cap_frames, self.max_frames = self.max_frames, 1 << 30
        self.clause_frames = int(clause_sec * SAMPLE_RATE / FRAME)
        self.pause_frames = max(1, int(pause_sec * SAMPLE_RATE / FRAME))
        self.level = 0.0  # typical loudness of your words (RMS)
        self.dip_run = 0
        self._capped = False  # the phrase being flushed was cut at the cap
        self._next_mid = False
        # True when the phrase just returned began right after a cut at the
        # cap, so its first sound may be part of a word.
        self.starts_mid_speech = False

    def push(self, frame: np.ndarray) -> np.ndarray | None:
        phrase = super().push(frame)
        if not self.frames:
            return phrase
        rms = _rms(frame)
        if rms > _LEVEL_GATE * self.floor:
            self.level = rms if self.level == 0 else 0.97 * self.level + 0.03 * rms
        self.dip_run = self.dip_run + 1 if rms < DIP_RATIO * self.level else 0
        if len(self.frames) >= self.clause_frames and self.dip_run >= self.pause_frames:
            return self._flush()
        if len(self.frames) >= self.cap_frames:
            return self._split_at_quietest()
        return None

    def _split_at_quietest(self) -> np.ndarray | None:
        """End the phrase at the quietest frame of its last second."""
        n = len(self.frames)
        start = n - min(_SPLIT_WINDOW, n - 1)
        cut = start + int(np.argmin([_rms(f) for f in self.frames[start:]]))
        head, tail = self.frames[:cut], self.frames[cut:]
        self.frames, self._capped = head, True
        phrase = self._flush()
        self.frames = tail
        return phrase

    def _flush(self) -> np.ndarray | None:
        self.starts_mid_speech, self._next_mid, self._capped = self._next_mid, self._capped, False
        self.dip_run = 0
        return super()._flush()


def make_speech_segmenter(s) -> ClauseSegmenter:
    """The segmenter for your microphone, from the settings."""
    return ClauseSegmenter(s.mic_speech_threshold, s.silence_end_sec, s.speak_max_phrase_sec,
                           s.speak_clause_sec, s.speak_clause_pause_sec)


def is_cut_hallucination(text: str, starts_mid_speech: bool) -> bool:
    """A lone "thank you" heard in a phrase that starts right after a cap cut."""
    return starts_mid_speech and text.strip(" .!,").lower() in _CUT_HALLUCINATIONS
