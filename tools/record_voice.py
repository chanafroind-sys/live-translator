"""Record your real microphone to a WAV file, for measuring recognition.

Picks the same microphone the speaking direction uses (never a virtual
cable), counts down, records, and saves 16 kHz mono. Recordings go to
recordings/ (git-ignored: your voice never goes to GitHub).

    .venv\\Scripts\\python tools\\record_voice.py            (75 seconds)
    .venv\\Scripts\\python tools\\record_voice.py 90 my_reading.wav

Then: .venv\\Scripts\\python tools\\measure_speak.py recordings\\<file>.wav tools\\reading_test.he.txt
"""
import sys
import time
import warnings
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
RATE = 16000


def main(seconds: int, name: str) -> None:
    import soundcard as sc

    from livetranslator.config import load_settings
    from livetranslator.speak import find_devices

    warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning)
    mic, _, _ = find_devices(sc, load_settings().mic_device, "")
    print(f"Microphone: {mic.name}")
    for n in (3, 2, 1):
        print(f"Starting in {n}...", flush=True)
        time.sleep(1)
    print(f"RECORDING for {seconds} s - read the text now.", flush=True)
    with mic.recorder(samplerate=RATE, channels=1) as rec:
        audio = np.concatenate([rec.record(numframes=RATE).reshape(-1) for _ in range(seconds)])
    out = ROOT / "recordings" / name
    out.parent.mkdir(exist_ok=True)
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    print(f"Done. Saved {out} (peak level {np.abs(audio).max():.3f})")


if __name__ == "__main__":
    secs = int(sys.argv[1]) if len(sys.argv) > 1 else 75
    main(secs, sys.argv[2] if len(sys.argv) > 2 else time.strftime("reading_%Y%m%d_%H%M%S.wav"))
