"""Streaming speech recognition in the cloud (ElevenLabs Scribe v2 Realtime).

The phrase-based path (Groq) has to wait for the speaker to pause, then
uploads the whole phrase: Hebrew starts ~1.5-2 s after a pause, and a long
sentence without pauses is heard only at its end. Here audio flows over a
WebSocket while they speak and the words come back as they are said
(~150 ms), so stream_cut.py can send each clause to translation while the
speaker is still talking. It also has no 20-requests-a-minute quota, which
the phrase path kept hitting in calls (then the weak local model took over).

Needs ELEVENLABS_API_KEY with the "Speech to Text" permission (~$0.22 per
hour of audio; the plans include hours). Audio is sent only while something
is playing (plus a short tail), and only while this direction is on.

Entry point: StreamRecognizer(...).push(frame) from the capture thread;
results arrive on on_partial(text) / on_commit(text) from a reader thread.
`failed` is set (with a reason) when the service can't be used; the caller
then switches to the phrase-based path.
"""
from __future__ import annotations

import base64
import collections
import json
import os
import queue
import threading
import time

import numpy as np

URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
RATE = 16000
SEND_FRAMES = 3  # 30 ms frames per message: ~90 ms
SILENT_RMS = 1e-4  # below this nothing is really playing
TAIL_SEC = 1.5  # keep sending this long after the last sound (lets the commit happen)
PREROLL_FRAMES = 10  # ~300 ms sent before the first sound, so no word is clipped
# Server answers that won't fix themselves by reconnecting.
FATAL = {"auth_error", "quota_exceeded", "unaccepted_terms", "invalid_request", "input_error"}


def _query(language: str, silence_sec: float, keyterms: list[str], model: str) -> str:
    from urllib.parse import urlencode

    params = [("model_id", model), ("audio_format", "pcm_16000"),
              ("language_code", language), ("commit_strategy", "vad"),
              ("vad_silence_threshold_secs", f"{silence_sec:.2f}")]
    params += [("keyterms", t) for t in keyterms[:50]]
    return URL + "?" + urlencode(params)


def keyterms_from_vocabulary() -> list[str]:
    """Your terms (vocabulary.txt) in Latin letters: names, tech words."""
    from .vocabulary import _cache, _load

    _load()
    return [t for t in _cache["terms"] if t.isascii()]


class StreamRecognizer:
    def __init__(self, language: str, on_partial, on_commit, silence_sec: float = 0.3, keyterms=None,
                 model: str = "scribe_v2_realtime"):
        self.key = os.environ.get("ELEVENLABS_API_KEY", "")
        if not self.key:
            raise RuntimeError("ELEVENLABS_API_KEY is not set")
        self.url = _query(language, silence_sec, list(keyterms or []), model)
        self.on_partial, self.on_commit = on_partial, on_commit
        self.failed: str | None = None
        self.out: "queue.Queue[bytes | None]" = queue.Queue()
        self.preroll: collections.deque = collections.deque(maxlen=PREROLL_FRAMES)
        self.pending: list[np.ndarray] = []
        self.sound_until = 0.0  # keep sending until then
        self.ws = None
        self.errors = 0
        self.closed = threading.Event()
        threading.Thread(target=self._check_access, daemon=True, name="stream-asr-check").start()
        threading.Thread(target=self._send_loop, daemon=True, name="stream-asr").start()

    def _check_access(self) -> None:
        """At start, not at the first sentence: is the key allowed to stream?

        A single-use token costs nothing and needs the same permission.
        Only a clear "no" counts; being offline is handled when sending.
        """
        import urllib.error

        from . import net

        try:
            net.post("https://api.elevenlabs.io/v1/single-use-token/realtime_scribe", b"",
                     {"xi-api-key": self.key}, timeout=8)
        except urllib.error.HTTPError as e:
            if e.code in (401, 402, 403):
                detail = e.read().decode("utf-8", "replace")[:200]
                self.failed = f"HTTP {e.code}: {detail}"
                print(f"[stream-asr] not allowed: {detail}", flush=True)
        except Exception:
            pass

    # ---- called from the capture thread ----------------------------------
    def push(self, frame: np.ndarray) -> None:
        now = time.time()
        if float(np.sqrt(np.mean(frame * frame))) > SILENT_RMS:
            if now >= self.sound_until:  # sound starts: send what came just before it
                self.pending.extend(self.preroll)
                self.preroll.clear()
            self.sound_until = now + TAIL_SEC
        if now >= self.sound_until:
            self.preroll.append(frame)
            return
        self.pending.append(frame)
        if len(self.pending) >= SEND_FRAMES:
            pcm = (np.clip(np.concatenate(self.pending), -1, 1) * 32767).astype(np.int16).tobytes()
            self.pending = []
            self.out.put(pcm)

    def close(self) -> None:
        self.closed.set()
        self.out.put(None)

    # ---- connection --------------------------------------------------------
    def _connect(self):
        import websocket

        from .net import CTX

        ws = websocket.create_connection(self.url, header=[f"xi-api-key: {self.key}"],
                                         sslopt={"context": CTX}, timeout=10)
        threading.Thread(target=self._read_loop, args=(ws,), daemon=True, name="stream-asr-read").start()
        return ws

    def _send_loop(self) -> None:
        while not self.closed.is_set():
            pcm = self.out.get()
            if pcm is None or self.failed:
                continue
            msg = json.dumps({"message_type": "input_audio_chunk", "commit": False, "sample_rate": RATE,
                              "audio_base_64": base64.b64encode(pcm).decode()})
            try:
                if self.ws is None:
                    t0 = time.time()
                    self.ws = self._connect()
                    print(f"[stream-asr] connected in {time.time() - t0:.2f}s", flush=True)
                self.ws.send(msg)
                self.errors = 0
            except Exception as e:  # offline, dropped, blocked
                self._drop(f"{type(e).__name__}: {e}")

    def _drop(self, why: str) -> None:
        print(f"[stream-asr] {why}", flush=True)
        try:
            if self.ws:
                self.ws.close()
        except Exception:
            pass
        self.ws = None
        self.errors += 1
        if self.errors >= 3:
            self.failed = why
        else:
            time.sleep(0.5 * self.errors)

    def _read_loop(self, ws) -> None:
        while True:
            try:
                raw = ws.recv()
            except Exception:
                if self.ws is ws:  # idle timeout or network: reconnect on the next audio
                    self.ws = None
                return
            if not raw:
                continue
            try:
                m = json.loads(raw)
            except ValueError:
                continue
            kind = m.get("message_type", "")
            text = (m.get("text") or "").strip()
            if kind == "partial_transcript":
                if text:
                    self.on_partial(text)
            elif kind == "committed_transcript":
                if text:
                    self.on_commit(text)
            elif kind in FATAL:
                self.failed = f"{kind}: {m.get('error', '')}"
                print(f"[stream-asr] {self.failed}", flush=True)
                return
            elif "error" in m or kind.endswith("_exceeded") or kind == "rate_limited":
                print(f"[stream-asr] {kind}: {m.get('error', '')}", flush=True)
