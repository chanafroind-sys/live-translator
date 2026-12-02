"""Hear what you would hear: their English recording with the Hebrew voice
over it, the way the app plays it, for each way of cutting the translation.

    .venv\\Scripts\\python tools\\hear_incoming.py           your latest English lab recording
    .venv\\Scripts\\python tools\\hear_incoming.py samples\\english_interview_test.wav

The recording is played into the app's real path in real time (ElevenLabs
streaming recognition, Claude) and three ways of narrating it are compared
on the same words:
  clauses     the app today: each clause translated and spoken at once
  utterances  wait for a short pause (the recognizer's commit, ~0.5 s), then
              translate and speak everything since the last pause
  turn        wait until they finish (turn_recap.py) and speak the whole turn
For each, a WAV is written to recordings/hear/: the English at the app's
duck volume (their voice soft, as in Zoom) and the Hebrew voice placed when
the app would play it: never two at once, and faster (tempo.py, up to x1.3)
when it falls behind, exactly as narrate.py does.

Entry points: render(english, pieces, voice) -> (audio, rows), used by the
lab to make a "hear it" file for any option; collect(audio, settings);
start_and_rate(...) is the scheduling rule alone (tests).
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from livetranslator.narrate import HEBREW_CHARS_PER_SEC  # noqa: E402
from livetranslator.tempo import Stretcher, rate_for  # noqa: E402

OUT = ROOT / "recordings" / "hear"
VOICE_START = 0.2  # ElevenLabs Hebrew: first audio ~0.2 s after the text (measured)
NORMAL_WAIT = 0.3  # narrate.py: waiting less than this is not "behind"
FORMS = ("clauses", "utterances", "turn")


def start_and_rate(ready: float, prev_end: float, waiting_chars: int) -> tuple[float, float]:
    """When a piece starts playing and how fast, as narrate.py decides it.

    ready: when its Hebrew text appeared; prev_end: when the voice before it
    ends; waiting_chars: Hebrew already translated but not spoken yet.
    """
    start = max(ready + VOICE_START, prev_end)
    behind = max(0.0, start - ready - NORMAL_WAIT) + waiting_chars / HEBREW_CHARS_PER_SEC
    return start, rate_for(behind)


def render(english: np.ndarray, pieces: list[tuple[str, float]], voice, duck: float = 0.25,
           volume: float = 1.0) -> tuple[np.ndarray, list[dict]]:
    """English (16 kHz, from t=0) + Hebrew pieces (text, seconds when ready).

    Returns the mix at the voice's rate and one row per piece: when it was
    ready, started and ended, and its speed.
    """
    rate = voice.sample_rate
    pieces = sorted(pieces, key=lambda p: p[1])
    voiced, rows, prev_end = [], [], 0.0
    for i, (text, ready) in enumerate(pieces):
        start = max(ready + VOICE_START, prev_end)
        waiting = sum(len(t) for t, r in pieces[i + 1:] if r <= start)
        start, speed = start_and_rate(ready, prev_end, waiting)
        stretcher = Stretcher(speed, rate)
        pcm = np.concatenate([stretcher.process(c) for c in voice.speak(text)] + [stretcher.flush()])
        prev_end = start + len(pcm) / rate
        voiced.append((start, pcm))
        rows.append({"text": text, "ready": round(ready, 2), "start": round(start, 2),
                     "end": round(prev_end, 2), "speed": speed})
    eng = np.interp(np.arange(0, len(english), 16000 / rate), np.arange(len(english)), english)
    length = max([len(eng)] + [int(s * rate) + len(p) for s, p in voiced])
    mix = np.zeros(length, np.float32)
    mix[:len(eng)] += eng * duck
    for start, pcm in voiced:
        at = int(start * rate)
        mix[at:at + len(pcm)] += pcm * volume
    return np.clip(mix, -1, 1), rows


def collect(audio: np.ndarray, settings) -> dict:
    """Play the recording into the app's path; Hebrew pieces per form, with times."""
    from livetranslator.engines import make_translator
    from livetranslator.incoming_stream import StreamingIncoming
    from livetranslator.turn_recap import TurnRecap
    from measure_incoming import play

    found = {form: [] for form in FORMS}
    found["turn_en"] = []
    t0 = {}

    def at():
        return time.time() - t0["start"]

    def new_translator():  # one per form: each keeps its own context
        return make_translator(settings, "en", "he", settings.translation_model_dir)

    utter_tr = new_translator()

    def utterance(text):
        threading.Thread(target=lambda: found["utterances"].append((utter_tr.translate(text), at())),
                         daemon=True).start()

    recap = TurnRecap(new_translator(), lambda en: None,
                      lambda en, he, lag: (found["turn"].append((he, at())), found["turn_en"].append(en)),
                      settings.turn_end_sec)

    def on_partial(en, he):
        recap.heard(en)

    def on_commit(text):
        recap.commit(text)
        utterance(text)

    inc = StreamingIncoming(settings, new_translator(), on_line=lambda *a: None, on_partial=on_partial,
                            on_commit=on_commit,
                            on_piece=lambda en, he, ready, first: he and found["clauses"].append(
                                (he, (first or time.time()) - t0["start"])))
    time.sleep(1.5)  # access check
    if inc.failed:
        raise SystemExit(f"streaming recognition unavailable: {inc.failed}")
    t0["start"] = time.time()
    play(audio, inc.push)
    time.sleep(settings.turn_end_sec + 6)  # let the last turn be translated
    inc.close()
    recap.close()
    return found


def last_voiced_sec(audio: np.ndarray, level: float = 0.01) -> float:
    """When the speaker's last word ends (30 ms frames above `level`)."""
    frames = audio[: len(audio) // 480 * 480].reshape(-1, 480)
    voiced = np.nonzero(np.sqrt(np.mean(frames ** 2, axis=1)) > level)[0]
    return (voiced[-1] + 1) * 0.03 if len(voiced) else 0.0


def save(path: Path, pcm: np.ndarray, rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((pcm * 32767).astype(np.int16).tobytes())


def latest_lab_recording() -> str:
    """The newest English recording made in the lab (tools/lab/server.py)."""
    found = sorted((ROOT / "recordings" / "lab").glob("*-en.wav"), key=lambda f: f.stat().st_mtime)
    if not found:
        raise SystemExit("no English lab recording yet: record one in the lab, or give a WAV file")
    return str(found[-1])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    from measure_incoming import load_16k

    from livetranslator.config import MODELS_DIR, load_settings
    from livetranslator.engines import make_hebrew_voice

    ap = argparse.ArgumentParser(description="Hear their English with the Hebrew voice, per form")
    ap.add_argument("wav", nargs="?", help="an English recording (default: your latest English lab recording)")
    args = ap.parse_args()
    args.wav = args.wav or latest_lab_recording()
    print(f"recording: {args.wav}", flush=True)
    load_keys()
    settings = load_settings()
    audio = load_16k(args.wav)
    voice = make_hebrew_voice(settings, MODELS_DIR)
    print(f"playing {len(audio) / 16000:.0f} s into the app's path...", flush=True)
    found = collect(audio, settings)
    print("\nEN (whole turn):", " | ".join(found["turn_en"]))
    for form in FORMS:
        mix, rows = render(audio, found[form], voice, settings.duck_volume, settings.narration_volume)
        path = OUT / f"{Path(args.wav).stem}-{form}.wav"
        save(path, mix, voice.sample_rate)
        speech_end = last_voiced_sec(audio)
        print(f"\n=== {form}: {path}  (voice ends {rows[-1]['end'] - speech_end:+.1f} s after they stop)"
              if rows else f"\n=== {form}: nothing translated")
        for r in rows:
            fast = f" x{r['speed']}" if r["speed"] > 1 else ""
            print(f"  {r['start']:5.1f}-{r['end']:5.1f}s{fast}  {r['text']}")


def load_keys() -> None:
    """Started from a shell that predates the keys: read them from Windows."""
    import os
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
        for name in ("ANTHROPIC_API_KEY", "ELEVENLABS_API_KEY", "GROQ_API_KEY"):
            if not os.environ.get(name):
                try:
                    os.environ[name] = winreg.QueryValueEx(k, name)[0]
                except OSError:
                    pass


if __name__ == "__main__":
    main()
