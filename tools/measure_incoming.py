"""Measure the incoming direction (their English -> your Hebrew) on a recording.

Plays a WAV file into the pipeline in real time (no speakers, no Zoom) and
reports, for every piece that was translated:
  - how it was cut (words per piece, short fragments),
  - delay from the moment its last word was SPOKEN to the first Hebrew text,
    split into recognition (until the piece was ready) and translation,
  - load: requests per minute, pieces merged because translation fell
    behind, and how far the Hebrew voice would fall behind the speaker.

When each word was spoken comes from one Groq request with word timestamps.

    .venv\\Scripts\\python tools\\measure_incoming.py samples\\english_interview_test.wav
    .venv\\Scripts\\python tools\\measure_incoming.py samples\\english_interview_test.wav --mode phrase

--mode stream (default): ElevenLabs realtime + clause cutting (incoming_stream.py)
--mode phrase: the pause-based path (PhraseSegmenter -> Groq -> Claude)
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import queue
import re
import statistics
import sys
import threading
import time
import uuid
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

VOICE_START = 0.2  # ElevenLabs Hebrew: first audio ~0.2 s after the text (app log)


def load_16k(path: str) -> np.ndarray:
    with wave.open(path) as w:
        rate, ch = w.getframerate(), w.getnchannels()
        a = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    if ch > 1:
        a = a.reshape(-1, ch).mean(axis=1)
    if rate != 16000:
        a = np.interp(np.linspace(0, len(a) - 1, int(len(a) * 16000 / rate)), np.arange(len(a)), a)
    return a.astype(np.float32)


def word_times(audio: np.ndarray, language: str = "en") -> list[tuple[str, float]]:
    """(word, end second) for every spoken word, from Groq word timestamps."""
    from livetranslator import net
    from livetranslator.cloud_asr import _wav_bytes

    key = os.environ["GROQ_API_KEY"]
    boundary = uuid.uuid4().hex
    body = io.BytesIO()
    fields = {"model": "whisper-large-v3-turbo", "response_format": "verbose_json", "language": language,
              "timestamp_granularities[]": "word"}
    for k, v in fields.items():
        body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    body.write(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n'
               f"Content-Type: audio/wav\r\n\r\n".encode() + _wav_bytes(audio) + f"\r\n--{boundary}--\r\n".encode())
    data = json.loads(net.post("https://api.groq.com/openai/v1/audio/transcriptions", body.getvalue(),
                               {"Authorization": f"Bearer {key}",
                                "Content-Type": f"multipart/form-data; boundary={boundary}"}, timeout=30))
    return [(w["word"], float(w["end"])) for w in data.get("words", [])]


def _norm(w: str) -> str:
    return re.sub(r"[^\w']", "", w.lower())


class Aligner:
    """Finds when the last word of each piece was spoken (pieces come in order).

    The piece's words are matched as a sequence against the reference words
    ahead, and the position only moves to the last word that really matched.
    Counting words instead ran ahead on free speech: the two recognisers
    disagree on fillers ("אה"), repeats and word splits, and after 8 minutes
    the delays came out 12 s negative (measured). A common word ("שאני")
    also matched a later repeat; `heard_by` rules that out, since a piece
    holds only words already spoken when the recogniser handed it over.
    """

    SLACK_SEC = 0.5  # the two recognisers' clocks differ a little

    def __init__(self, ref):
        self.ref = [(_norm(w), end) for w, end in ref]
        self.pos = 0

    def spoken_ends(self, piece: str, heard_by: float | None = None) -> list[float]:
        """End times of the piece's words (empty if it can't be placed).

        heard_by: seconds into the audio when the piece was cut, if known.
        """
        words = [_norm(w) for w in piece.split() if _norm(w)]
        if not words:
            return []
        window = self.ref[self.pos:self.pos + 2 * len(words) + 15]
        if heard_by is not None:
            window = [r for r in window if r[1] <= heard_by + self.SLACK_SEC]
        blocks = difflib.SequenceMatcher(None, words, [w for w, _ in window], autojunk=False).get_matching_blocks()
        matched = [b for b in blocks if b.size]
        # one stray common word ("את", "the") far ahead is not a match
        if not matched or (sum(b.size for b in matched) < 2 and len(words) > 2):
            return []
        last = matched[-1].b + matched[-1].size  # index after the last matched word
        self.pos += last
        return [end for _, end in window[:last]]


def run_stream(settings, translator, audio, record) -> int:
    from livetranslator.incoming_stream import StreamingIncoming

    inc = StreamingIncoming(settings, translator, on_line=lambda *a: None, on_piece=record)
    time.sleep(1.5)  # access check
    if inc.failed:
        raise SystemExit(f"streaming unavailable: {inc.failed}")
    return play(audio, inc.push), inc


def run_phrase(settings, translator, audio, record) -> int:
    from livetranslator.audio import PhraseSegmenter
    from livetranslator.engines import make_recognizer

    rec = make_recognizer(settings, settings.whisper_model, "en")
    seg = PhraseSegmenter(settings.speech_threshold, settings.silence_end_sec, settings.max_phrase_sec, adaptive=True)
    phrases: "queue.Queue" = queue.Queue()

    def work():
        while True:
            phrase, ready = phrases.get()
            english = rec.transcribe(phrase)
            ready = time.time()  # recognised: the piece is ready to translate
            if not english:
                continue
            parts, first = [], None
            for c in translator.translate_stream(english):
                first = first or time.time()
                parts.append(c)
            record(english, " ".join(parts), ready, first)

    threading.Thread(target=work, daemon=True).start()

    def push(frame):
        p = seg.push(frame)
        if p is not None:
            phrases.put((p, time.time()))

    return play(audio, push), None


def play(audio: np.ndarray, push) -> float:
    """Feed 30 ms frames at real-time pace (plus 3 s of silence); returns start time."""
    audio = np.concatenate([audio, np.zeros(16000 * 3, np.float32)])
    start = time.time()
    for i in range(0, len(audio) - 480 + 1, 480):
        push(audio[i:i + 480])
        time.sleep(max(0.0, start + (i + 480) / 16000 - time.time()))
    return start


def report(rows, start, ref_aligner, duration, merged_log) -> None:
    from livetranslator.narrate import HEBREW_CHARS_PER_SEC
    from livetranslator.tempo import rate_for

    print(f"\n{'words':>5} {'asr':>5} {'tr':>5} {'total':>6}  english -> hebrew")
    totals, sizes, per_word = [], [], []
    voice_free, backlog = 0.0, []
    for english, hebrew, ready, first in rows:
        ends = ref_aligner.spoken_ends(english, heard_by=ready - start)
        spoken = start + ends[-1] if ends else None
        if first:
            per_word += [first - (start + e) for e in ends]
        n = len(english.split())
        sizes.append(n)
        asr = ready - spoken if spoken else float("nan")
        tr = (first - ready) if first else float("nan")
        total = (first - spoken) if (first and spoken) else float("nan")
        if total == total:
            totals.append(total)
        if first and hebrew:  # one voice: a piece waits until the previous one is said
            begin = max(first + VOICE_START, voice_free)
            behind = begin - (first + VOICE_START)
            backlog.append(behind)
            speed = rate_for(behind)  # narrate.py speeds up the same way (tempo.py)
            voice_free = begin + len(hebrew) / HEBREW_CHARS_PER_SEC / speed
        print(f"{n:>5} {asr:5.2f} {tr:5.2f} {total:6.2f}  {english}  ->  {hebrew}")
    if not totals:
        print("no pieces measured")
        return
    q = statistics.quantiles(totals, n=10) if len(totals) >= 2 else totals * 9
    print(f"\npieces: {len(rows)} in {duration:.0f}s of speech = {len(rows) / duration * 60:.0f} translation requests/min"
          f"{f', merged when behind: {merged_log}' if merged_log else ''}")
    print(f"words per piece: avg {statistics.mean(sizes):.1f}, under 4 words: {sum(s < 4 for s in sizes)}")
    print(f"piece's last word -> first Hebrew text: median {statistics.median(totals):.2f}s, p90 {q[-1]:.2f}s, max {max(totals):.2f}s")
    if per_word:
        print(f"average word: said -> its Hebrew text {statistics.mean(per_word):.2f}s "
              f"(worst {max(per_word):.2f}s); this is how far behind the Hebrew feels")
    print(f"spoken -> Hebrew voice starts (~+{VOICE_START}s): median {statistics.median(totals) + VOICE_START:.2f}s")
    if backlog:
        print(f"voice backlog (waiting for the previous Hebrew to finish): max {max(backlog):.1f}s, "
              f"median {statistics.median(backlog):.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("wav")
    ap.add_argument("--mode", choices=("stream", "phrase"), default="stream")
    args = ap.parse_args()

    from livetranslator.config import load_settings
    from livetranslator.engines import make_translator

    settings = load_settings()
    audio = load_16k(args.wav)
    ref = word_times(audio)
    print(f"reference: {len(ref)} words in {len(audio) / 16000:.1f}s")
    translator = make_translator(settings, "en", "he", settings.translation_model_dir)
    time.sleep(1.0)  # kept-alive connection opens

    rows = []

    def record(english, hebrew, ready, first):
        rows.append((english, hebrew, ready, first))

    run = run_stream if args.mode == "stream" else run_phrase
    start, inc = run(settings, translator, audio, record)
    time.sleep(6)  # last translations
    report(rows, start, Aligner(ref), len(audio) / 16000, inc.merges if inc else 0)


if __name__ == "__main__":
    main()
