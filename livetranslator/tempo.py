"""Speak faster without sounding higher: keeps the narration up with them.

Hebrew narration takes longer to say than the English it translates
(measured: ElevenLabs Hebrew ~11 characters a second), so with a fluent
speaker the voice fell 2-4.5 s behind and kept sliding. ElevenLabs' v4
Turbo ignores its own `speed` setting (measured: same length at 0.8 and
1.2), so the speed-up is done here, the way a human interpreter speeds up
when behind: up to MAX_RATE, only while there is a backlog.

WSOLA (overlap-add of short windows, each placed where it best continues
the previous one) changes the tempo and keeps the pitch and the voice.
Streamed: Stretcher.process(chunk) as audio arrives, flush() at the end.

Entry points: rate_for(backlog_sec), Stretcher(rate).
"""
from __future__ import annotations

import numpy as np

MAX_RATE = 1.3  # faster than this stops sounding natural
CALM_SEC = 0.8  # less backlog than this: normal speed
FULL_SEC = 4.0  # this much backlog or more: MAX_RATE


def rate_for(backlog_sec: float) -> float:
    """Playback speed for a clause that starts with this much waiting audio."""
    if backlog_sec <= CALM_SEC:
        return 1.0
    share = min(1.0, (backlog_sec - CALM_SEC) / (FULL_SEC - CALM_SEC))
    return round(1.0 + share * (MAX_RATE - 1.0), 2)


class Stretcher:
    """Streaming WSOLA time-stretch. rate > 1 = faster (shorter)."""

    def __init__(self, rate: float, sample_rate: int = 24000):
        self.rate = rate
        self.n = int(sample_rate * 0.04) // 2 * 2  # 40 ms windows
        self.hop = self.n // 2  # output hop: 50% overlap
        self.tol = self.hop // 2  # how far a window may move to fit
        self.win = np.hanning(self.n + 1)[:-1].astype(np.float32)  # sums to 1 at 50% overlap
        self.buf = np.zeros(0, np.float32)
        self.pos = 0.0  # where the next window would start without searching
        self.prev = None  # start of the last window used
        self.tail = np.zeros(self.hop, np.float32)  # second half of the last window

    def process(self, x: np.ndarray) -> np.ndarray:
        if self.rate == 1.0:
            return x
        self.buf = np.concatenate([self.buf, x.astype(np.float32)])
        out = []
        while int(self.pos) + self.tol + self.n + self.hop <= len(self.buf):
            out.append(self._step())
        self._trim()
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        if self.rate == 1.0:
            return np.zeros(0, np.float32)
        pad = np.zeros(self.n + self.hop + self.tol, np.float32)
        end = len(self.buf)
        self.buf = np.concatenate([self.buf, pad])
        out = []
        while int(self.pos) < end:
            out.append(self._step())
        out.append(self.tail)
        return np.concatenate(out)

    def _step(self) -> np.ndarray:
        start = int(self.pos)
        if self.prev is not None:
            natural = self.buf[self.prev + self.hop:self.prev + self.hop + self.n]
            lo = max(0, start - self.tol)
            region = self.buf[lo:start + self.tol + self.n]
            if len(natural) == self.n and len(region) >= self.n:
                start = lo + int(np.argmax(np.correlate(region, natural, mode="valid")))
        frame = self.buf[start:start + self.n] * self.win
        piece = self.tail + frame[:self.hop]
        self.tail = frame[self.hop:].copy()
        self.prev = start
        self.pos += self.hop * self.rate
        return piece

    def _trim(self) -> None:
        """Drop input that no future window can reach."""
        keep_from = max(0, min(self.prev if self.prev is not None else 0, int(self.pos) - self.tol))
        if keep_from > 0:
            self.buf = self.buf[keep_from:]
            self.pos -= keep_from
            if self.prev is not None:
                self.prev -= keep_from
