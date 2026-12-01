"""Fast speech recognition in the cloud (Groq, Whisper large-v3).

Local Whisper `small` needs ~5 s for 3-4 s of Hebrew on this laptop, slower
than real time, so continuous speech piles up. Groq runs Whisper large-v3
(better Hebrew than `small`) in well under a second.

Needs GROQ_API_KEY (free account at console.groq.com). Falls back to the
local recognizer on any error or when offline. Audio is only sent for
phrases that contain speech, and only while that direction is switched on.
"""
from __future__ import annotations

import io
import json
import os
import time
import urllib.error
import urllib.request
import uuid
import wave

import numpy as np

URL = "https://api.groq.com/openai/v1/audio/transcriptions"


def _wav_bytes(audio: np.ndarray, rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    return buf.getvalue()


class GroqRecognizer:
    def __init__(self, language: str, model: str, make_fallback, timeout: float = 6.0, to_english: bool = False,
                 backup_model: str = ""):
        """to_english=True ("turbo"): Whisper hears Hebrew and returns English
        in the same call (Groq /translations), skipping the separate Claude
        translation; faster, somewhat less accurate."""
        self.key = os.environ.get("GROQ_API_KEY", "")
        if not self.key:
            raise RuntimeError("GROQ_API_KEY is not set")
        self.language, self.model, self.timeout = language, model, timeout
        self.backup_model = backup_model  # used when the main model's quota is full
        self.to_english = to_english
        self._make_fallback, self._fallback = make_fallback, None
        self.context = ""
        self.failures = 0
        self.retry_at = 0.0  # after repeated failures, when to try the cloud again
        from . import net

        self.session = net.Session("api.groq.com", timeout)  # kept alive between phrases
        self.session.keep_warm("/openai/v1/models", {"Authorization": f"Bearer {self.key}"})

    def _local(self, audio: np.ndarray) -> str:
        if self._fallback is None:  # loaded only if the cloud ever fails
            print("[asr] loading local model as fallback", flush=True)
            self._fallback = self._make_fallback()
        return self._fallback.transcribe(audio)

    def _send(self, audio: np.ndarray, model: str) -> dict:
        # verbose_json gives per-segment no_speech_prob, to drop what Whisper
        # "hears" in noise (its favourite in Hebrew: "תודה רבה.").
        fields = {"model": model, "response_format": "verbose_json", "temperature": "0"}
        if not self.to_english:  # the /translations endpoint only takes 'en'
            fields["language"] = self.language
        # Whisper's prompt steers spelling: tech words people mix into Hebrew,
        # plus the last thing said for names/context.
        from .vocabulary import asr_hint

        hint = asr_hint()
        if self.to_english:
            # Any Hebrew in the prompt makes Whisper transliterate ("Shalom
            # Lechulam...") instead of translating: English-only hints.
            hint = "".join(ch for ch in hint if not "֐" <= ch <= "׿")
        fields["prompt"] = (hint + self.context[-150:]) or " "
        path = "/openai/v1/audio/translations" if self.to_english else "/openai/v1/audio/transcriptions"
        boundary = uuid.uuid4().hex
        body = io.BytesIO()
        for k, v in fields.items():
            body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
                   f"Content-Type: audio/wav\r\n\r\n".encode())
        body.write(_wav_bytes(audio))
        body.write(f"\r\n--{boundary}--\r\n".encode())
        with self.session.lock:
            r = self.session.request(path, body.getvalue(), {
                "Authorization": f"Bearer {self.key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            })
            return json.loads(r.read().decode("utf-8"))

    def transcribe(self, audio: np.ndarray) -> str:
        if self.failures >= 3:
            if time.time() < self.retry_at:
                return self._local(audio)
            self.failures = 2  # one more cloud attempt
        self.retry_at = getattr(self, "retry_at", 0.0)
        peak = float(np.abs(audio).max()) if len(audio) else 0.0
        if 0 < peak < 0.5:
            audio = audio * (0.7 / peak)
        from . import net

        try:
            try:
                data = self._send(audio, self.model)
            except urllib.error.HTTPError as e:
                if e.code != 429 or not self.backup_model:
                    raise
                # Free tier: 20 requests a minute per model. Clause-by-clause
                # speech can pass that; the other model has its own quota.
                print(f"[asr] {self.model} busy, using {self.backup_model}", flush=True)
                data = self._send(audio, self.backup_model)
            kept = []
            for seg in data.get("segments") or []:
                # Whisper's stock phrases on noise need only a hint of doubt.
                stock = seg.get("text", "").strip(" .!") in ("תודה", "תודה רבה", "Thank you", "Thanks for watching")
                limit = 0.1 if stock else 0.5
                if seg.get("no_speech_prob", 0) > limit or seg.get("avg_logprob", 0) < -1.0:
                    print(f"[asr] dropped as non-speech: {seg.get('text', '').strip()!r} "
                          f"(no_speech {seg.get('no_speech_prob', 0):.2f}, logprob {seg.get('avg_logprob', 0):.2f})", flush=True)
                    continue
                kept.append(seg.get("text", "").strip())
            text = " ".join(kept).strip() if data.get("segments") is not None else data.get("text", "").strip()
        except net.Blocked as e:
            net.report_blocked("Groq", e)
            self.failures, self.retry_at = 3, time.time() + 300  # try the cloud again in 5 min
            return self._local(audio)
        except urllib.error.HTTPError as e:
            print(f"[asr] Groq HTTP {e.code}: {e.msg}", flush=True)
            self.failures += 1 if e.code in (400, 401, 403, 404) else 0
            return self._local(audio)
        except Exception as e:  # offline, timeout
            print(f"[asr] Groq: {e}", flush=True)
            self.failures += 1
            self.retry_at = time.time() + 60
            return self._local(audio)
        self.failures = 0
        from .engines import _HALLUCINATIONS

        if text.lower() in _HALLUCINATIONS:
            return ""
        # Whisper large "hears" a lone thank-you in short bursts of noise.
        if len(audio) < 1.2 * 16000 and text.strip(" .!") in ("תודה", "תודה רבה", "Thank you"):
            print(f"[asr] dropped likely noise: {text!r}", flush=True)
            return ""
        if text:
            self.context = text
        return text
