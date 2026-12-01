"""How well is your Hebrew recognized? Word error rate on a recording with known text.

Plays a recording of you reading a known text (tools/reading_test.he.txt,
recorded with tools/record_voice.py) through the speaking direction's
recognizers, in real time, and compares what they heard with the text:

  stream: ElevenLabs realtime, as the app uses it (speak_stream.py)
  phrase: the fallback path, audio cut into phrases -> Groq (clause_cut.py)

Prints the word error rate (WER: wrong + missing + extra words, divided by
the words in the text) and every word that was heard wrong.

    .venv\\Scripts\\python tools\\measure_speak.py recordings\\reading.wav tools\\reading_test.he.txt
    .venv\\Scripts\\python tools\\measure_speak.py <wav> <txt> --mode phrase
"""
from __future__ import annotations

import argparse
import difflib
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

_NOT_WORD = re.compile(r"[^\w\s]|_")
_NIQQUD = re.compile(r"[֑-ׇ]")


def words(text: str) -> list[str]:
    """Comparable words: no punctuation or niqqud, hyphens split, lower case."""
    return _NOT_WORD.sub(" ", _NIQQUD.sub("", text.lower())).split()


def wer(reference: str, heard: str) -> tuple[float, list[str]]:
    """(word error rate, the differences as 'said -> heard' lines)."""
    ref, hyp = words(reference), words(heard)
    errors, diffs = 0, []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False).get_opcodes():
        if op == "equal":
            continue
        errors += max(i2 - i1, j2 - j1)
        diffs.append(f"{' '.join(ref[i1:i2]) or '-'}  ->  {' '.join(hyp[j1:j2]) or '-'}")
    return errors / max(1, len(ref)), diffs


def _realtime_frames(audio, frame: int):
    """Yield frames at the pace of a live microphone."""
    t0 = time.time()
    for n, i in enumerate(range(0, len(audio) - frame, frame)):
        yield audio[i:i + frame]
        delay = t0 + (n + 1) * frame / 16000 - time.time()
        if delay > 0:
            time.sleep(delay)


def run_stream(audio, s) -> str:
    from livetranslator.audio import FRAME
    from livetranslator.speak_stream import SpeechStream

    pieces = []
    stream = SpeechStream(s, lambda he, t: pieces.append(he))
    time.sleep(1.5)  # the permission check
    if stream.failed:
        sys.exit(f"streaming unavailable: {stream.failed}")
    for frame in _realtime_frames(audio, FRAME):
        stream.push(frame)
    time.sleep(3)  # last words and the final commit
    stream.close()
    return " ".join(pieces)


def run_phrase(audio, s) -> str:
    from livetranslator.audio import FRAME
    from livetranslator.clause_cut import is_cut_hallucination, make_speech_segmenter
    from livetranslator.engines import make_recognizer

    rec = make_recognizer(s, s.speak_whisper_model, "he")
    seg, heard = make_speech_segmenter(s), []
    for i in range(0, len(audio) - FRAME, FRAME):  # recognition time doesn't change what is heard
        phrase = seg.push(audio[i:i + FRAME])
        if phrase is not None:
            text = rec.transcribe(phrase)
            if text and not is_cut_hallucination(text, seg.starts_mid_speech):
                heard.append(text)
    return " ".join(heard)


def main() -> None:
    import numpy as np

    from livetranslator.app import _read_wav
    from livetranslator.config import load_settings

    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("text")
    ap.add_argument("--mode", choices=("stream", "phrase"), default="stream")
    a = ap.parse_args()
    s = load_settings()
    reference = Path(a.text).read_text(encoding="utf-8")
    audio = _read_wav(a.wav)
    audio = np.concatenate([np.random.normal(0, 0.0003, 16000).astype(np.float32), audio])  # lead-in
    heard = run_stream(audio, s) if a.mode == "stream" else run_phrase(audio, s)
    rate, diffs = wer(reference, heard)
    print(f"\nHeard ({a.mode}):\n{heard}\n")
    print(f"Word error rate: {rate:.1%} of {len(words(reference))} words")
    for d in diffs:
        print("  " + d)


if __name__ == "__main__":
    main()
