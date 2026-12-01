"""ElevenLabs cloud voice, streamed: natural speech that starts in ~0.2 s.

Measured on this laptop (time to first audio): Eleven v4 Turbo 0.20 s in
English, 0.19 s in Hebrew; the local natural voice (Kokoro) needs 2-4 s and
the fast local voice (Piper) 0.45 s. v4 Turbo also speaks Hebrew, so the same
service voices both directions.

Needs ELEVENLABS_API_KEY. On any failure (offline, blocked by a content
filter, credits used up) it falls back to the local voice for that phrase and
retries the cloud later, so the call never goes silent.

Entry point: ElevenVoice(...).speak(text) -> float32 chunks at 24 kHz,
the same interface as engines.Voice / KokoroVoice.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error

import numpy as np

RATE = 24000
CHUNK_BYTES = 4800  # 100 ms of 16-bit mono at 24 kHz


def pcm_chunks(read, chunk_bytes: int = CHUNK_BYTES):
    """Turn a byte stream of 16-bit PCM into float32 chunks.

    `read(n)` returns up to n bytes, b"" at the end. A chunk may end on half a
    sample; that byte is carried over to the next one.
    """
    carry = b""
    while True:
        data = read(chunk_bytes)
        if not data:
            break
        data = carry + data
        even = len(data) - len(data) % 2
        carry = data[even:]
        if even:
            yield np.frombuffer(data[:even], np.int16).astype(np.float32) / 32768


def resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * dst / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


class ElevenVoice:
    sample_rate = RATE

    def __init__(self, voice_id: str, model: str, language: str, make_fallback, timeout: float = 8.0):
        from . import net

        self.key = os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.key:
            raise RuntimeError("ELEVENLABS_API_KEY is not set")
        self.voice_id, self.model, self.language = voice_id, model, language
        self._make_fallback, self._fallback = make_fallback, None
        self.session = net.Session("api.elevenlabs.io", timeout)
        self.session.keep_warm("/v1/models", {"xi-api-key": self.key})  # free call, no credits
        self.retry_at = 0.0  # cloud paused until then after a failure

    def speak(self, text: str):
        if not text.strip():
            return
        if time.time() < self.retry_at:
            yield from self._local(text)
            return
        from . import net

        body = json.dumps({"text": text, "model_id": self.model, "language_code": self.language}).encode("utf-8")
        sent = False
        try:
            with self.session.lock:
                r = self.session.request(
                    f"/v1/text-to-speech/{self.voice_id}/stream?output_format=pcm_{RATE}", body,
                    {"xi-api-key": self.key, "content-type": "application/json"},
                )
                finished = False
                try:
                    for chunk in pcm_chunks(r.read):
                        sent = True
                        yield chunk
                    finished = True
                finally:
                    if not finished:  # caller stopped early: connection is half-read
                        self.session.conn.close()
                        self.session.conn = None
        except net.Blocked as e:
            net.report_blocked("ElevenLabs", e)
            self.retry_at = time.time() + 300
        except urllib.error.HTTPError as e:
            # 401 covers a bad key and used-up credits (quota_exceeded).
            print(f"[eleven] HTTP {e.code}: {e.msg[:160]}", flush=True)
            self.retry_at = time.time() + (300 if e.code in (401, 402, 403, 429) else 60)
        except Exception as e:  # offline, timeout
            print(f"[eleven] {e}", flush=True)
            self.retry_at = time.time() + 60
        if not sent and time.time() < self.retry_at:
            yield from self._local(text)

    def _local(self, text: str):
        """Local voice, resampled to this voice's rate so callers don't care."""
        if self._fallback is None:
            print("[eleven] using the local voice", flush=True)
            self._fallback = self._make_fallback()
        for chunk in self._fallback.speak(text):
            yield resample(chunk, self._fallback.sample_rate, RATE)
