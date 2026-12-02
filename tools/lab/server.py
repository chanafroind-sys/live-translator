"""Translation comparison lab: read a text aloud, compare every option.

    .venv\\Scripts\\python tools\\lab\\server.py      then open http://127.0.0.1:8765

1. Pick a direction (you speak Hebrew -> English, or English -> Hebrew) and
   read the text shown. While you speak, the page shows what was heard and
   its translation live (the app's current option).
2. When you stop, the recording is saved (recordings/lab/, never committed)
   and played into every option of engine.py at once, in real time. Each
   option gets a card: what it heard, its translation, and how many seconds
   after the words were said the translation appeared (word times from one
   Groq request, as in tools/measure_incoming.py).
   English recordings (their English -> your Hebrew) get a "hear it" button
   per option: the Hebrew voice over the recording, as the app plays it
   (hear.py).
3. Mark the best translation with a star; votes and all results are saved
   next to the recording (<name>.json) for later analysis.

Local only (127.0.0.1). Pages: index.html. Events to the page: Server-Sent
Events on /events.
"""
from __future__ import annotations

import ctypes
import json
import os
import queue
import sys
import threading
import time
import wave
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")
OUT = ROOT / "recordings" / "lab"
PORT = 8765
KEYS = ("ANTHROPIC_API_KEY", "GROQ_API_KEY", "ELEVENLABS_API_KEY")


def load_user_keys() -> None:
    """Started from a shell that predates the keys: read them from Windows."""
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
        for name in KEYS:
            if not os.environ.get(name):
                try:
                    os.environ[name] = winreg.QueryValueEx(k, name)[0]
                except OSError:
                    pass


class Hub:
    """Broadcasts events to every open page."""

    def __init__(self):
        self.clients: list[queue.Queue] = []
        self.lock = threading.Lock()

    def emit(self, event: dict) -> None:
        with self.lock:
            for q in self.clients:
                q.put(event)

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q) -> None:
        with self.lock:
            self.clients.remove(q)


hub = Hub()


class Lab:
    """Recording, the live view while recording, and the comparison run."""

    def __init__(self):
        self.recording = threading.Event()
        self.busy = threading.Lock()  # one recording or comparison at a time
        self.frames: list[np.ndarray] = []
        self.direction = "he"
        self.script = ""  # title of the text she read, kept with the results

    # ---- recording -------------------------------------------------------
    def start(self, direction: str, script: str = "") -> str | None:
        if not self.busy.acquire(blocking=False):
            return "עוד רץ משהו, חכי שיסתיים"
        from engine import Run

        self.direction, self.script, self.frames = direction, script, []
        hub.emit({"type": "phase", "phase": "live"})
        try:
            self.live = Run(direction, lambda e: hub.emit({**e, "phase": "live"}), only={"now"})
        except Exception as e:
            self.busy.release()
            return f"לא הצלחתי להתחיל: {e}"
        self.recording.set()
        threading.Thread(target=self._record, daemon=True, name="lab-mic").start()
        return None

    def _record(self) -> None:
        import soundcard as sc

        from livetranslator.config import load_settings
        from livetranslator.speak import find_devices

        try:
            # soundcard is COM: it set COM up only in the thread that first
            # imported it, so the second recording failed (0x800401f0).
            ctypes.windll.ole32.CoInitializeEx(None, 0)
            mic, _, _ = find_devices(sc, load_settings().mic_device, "")
            hub.emit({"type": "status", "text": f"מקליטה מ: {mic.name}"})
            with mic.recorder(samplerate=16000, channels=1, blocksize=480) as rec:
                while self.recording.is_set():
                    frame = np.asarray(rec.record(numframes=480), np.float32).reshape(-1)
                    self.frames.append(frame)
                    self.live.push(frame)
        except Exception as e:
            hub.emit({"type": "status", "text": f"שגיאת מיקרופון: {e}"})
            if not self.recording.is_set():
                return  # she already pressed stop: _after_recording frees the lab
            self.recording.clear()
            # stop() does nothing once recording is cleared: free the lab
            # here, or every later recording says "still running".
            self.busy.release()
            hub.emit({"type": "done", "name": ""})

    def stop(self) -> None:
        if not self.recording.is_set():
            return
        self.recording.clear()
        time.sleep(0.2)
        audio = np.concatenate(self.frames) if self.frames else np.zeros(0, np.float32)
        threading.Thread(target=self._after_recording, args=(audio,), daemon=True).start()

    def _after_recording(self, audio: np.ndarray) -> None:
        try:
            self.live.finish(wait_sec=4)
            if len(audio) < 16000:
                hub.emit({"type": "status", "text": "ההקלטה קצרה מדי"})
                hub.emit({"type": "done", "name": ""})  # re-enables the record button
                return
            OUT.mkdir(parents=True, exist_ok=True)
            name = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{self.direction}"
            with wave.open(str(OUT / f"{name}.wav"), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
            self._compare(name, audio)
        finally:
            self.busy.release()

    # ---- comparison --------------------------------------------------------
    def compare_file(self, name: str) -> str | None:
        if not self.busy.acquire(blocking=False):
            return "עוד רץ משהו, חכי שיסתיים"

        def run():
            try:
                from tools.measure_incoming import load_16k

                self.direction = "en" if name.endswith("-en") else "he"
                old = OUT / f"{name}.json"
                self.script = json.loads(old.read_text(encoding="utf-8")).get("script", "") if old.exists() else ""
                self._compare(name, load_16k(str(OUT / f"{name}.wav")))
            finally:
                self.busy.release()

        threading.Thread(target=run, daemon=True).start()
        return None

    def _compare(self, name: str, audio: np.ndarray) -> None:
        from engine import Run, options_for

        from tools.measure_incoming import play, word_times

        lang = "he" if self.direction == "he" else "en"
        hub.emit({"type": "phase", "phase": "compare", "name": name,
                  "options": [{"id": o[0], "name": o[3], "desc": o[4]} for o in options_for(self.direction)]})
        hub.emit({"type": "status", "text": "מודדת מתי נאמרה כל מילה..."})
        try:
            ref = word_times(audio, lang)
        except Exception as e:
            ref = None
            hub.emit({"type": "status", "text": f"בלי מדידת זמנים ({e})"})
        emit = lambda e: hub.emit({**e, "phase": "compare"})  # noqa: E731
        run = Run(self.direction, emit, ref_words=ref)
        time.sleep(1.5)  # streams connect, access checks
        run.check_failures()
        hub.emit({"type": "status", "text": f"משמיעה את ההקלטה לכל האפשרויות ({len(audio) / 16000:.0f} שניות)..."})
        play(audio, run.push)
        hub.emit({"type": "status", "text": "מחכה לתרגומים האחרונים..."})
        summaries = run.finish(wait_sec=30)  # a whole 2-minute turn takes ~9 s to translate
        run.check_failures()
        results = {"name": name, "direction": self.direction, "script": self.script, "summaries": summaries,
                   "pieces": {o.id: o.results for o in run.options}, "votes": []}
        (OUT / f"{name}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        hub.emit({"type": "status", "text": "סיימתי. סמני ⭐ ליד התרגום הכי טוב"})
        hub.emit({"type": "done", "name": name})

    def vote(self, name: str, option: str) -> None:
        path = OUT / f"{name}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        data["votes"].append({"option": option, "at": datetime.now().isoformat(timespec="seconds")})
        path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")

    def recordings(self) -> list[str]:
        return sorted((p.stem for p in OUT.glob("*.wav")), reverse=True) if OUT.exists() else []


lab = Lab()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console for real messages
        pass

    def _json(self, data, status=200):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            body = (HERE / "index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            from scripts import SCRIPTS

            self._json({"scripts": SCRIPTS, "recordings": lab.recordings(), "recording": lab.recording.is_set()})
        elif self.path == "/events":
            self._events()
        elif self.path.startswith("/api/hear?"):
            self._hear()
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        data = json.loads(self.rfile.read(length) or b"{}")
        if self.path == "/api/record":
            error = lab.start("en" if data.get("direction") == "en" else "he", str(data.get("script", "")))
            self._json({"error": error})
        elif self.path == "/api/stop":
            lab.stop()
            self._json({})
        elif self.path == "/api/compare":
            self._json({"error": lab.compare_file(data["name"])})
        elif self.path == "/api/vote":
            lab.vote(data["name"], data["option"])
            self._json({})
        else:
            self.send_error(404)

    def _hear(self):
        """One option of an English recording as you would hear it (hear.py)."""
        from urllib.parse import parse_qs, urlparse

        from hear import hear_file

        q = parse_qs(urlparse(self.path).query)
        name, option = q.get("name", [""])[0], q.get("option", [""])[0]
        if not name.replace("-", "").isalnum() or not option.isalnum():
            self.send_error(400)
            return
        try:
            body = hear_file(OUT, name, option).read_bytes()
        except Exception as e:
            print(f"[lab] hear {name}/{option}: {e}", flush=True)
            self.send_error(500, str(e)[:100].encode("ascii", "replace").decode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        q = hub.subscribe()
        try:
            while True:
                try:
                    event = q.get(timeout=15)
                    payload = f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
                except queue.Empty:
                    payload = ": keep-alive\n\n"
                self.wfile.write(payload.encode("utf-8"))
                self.wfile.flush()
        except (ConnectionError, OSError):
            pass
        finally:
            hub.unsubscribe(q)


def main() -> None:
    load_user_keys()
    print(f"lab: http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()


if __name__ == "__main__":
    main()
