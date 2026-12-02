"""Grade the English -> Hebrew options of one lab recording against what
was really said: which sentences came out right, which wrong, and how late.

    .venv\\Scripts\\python tools\\grade_incoming.py nasa-cyber-en

Needs, in recordings/lab/: <name>.json (a lab comparison, tools/lab) and
<name>.ref.txt (what was really said, e.g. an official transcript; lines
"Speaker: text", "#" lines are comments).

Per option (clause by clause, up to a pause, whole turn, Google):
  meaning  a judge model marks every sentence of the reference correct /
           partial / wrong / missing and names what went wrong; the score
           is counted here in code (correct 1, partial 0.5, out of all
           sentences), never given by the model, so it stays consistent
  gender   sentences where the speaker's or listener's gender came out wrong
  latin    English words left in Latin letters (they break the subtitle line)
  delay    seconds from a word being said to its Hebrew appearing (the lab's
           own measurement)
  voice    how long after they stop the Hebrew voice would finish (estimated
           from the narration schedule, narrate.py / tools/hear_incoming.py)
Plus recognition: the share of the words said that the recognizer heard right.

The judge is Claude Sonnet 5.5, not the Haiku that translates: a judge must
be stronger than what it grades. One request per option, offline.

Writes <name>.grades.json next to the recording. Entry points: main();
units(), score(), latin_words(), voice_end() are the counting alone (tests).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]

from livetranslator.narrate import HEBREW_CHARS_PER_SEC  # noqa: E402

LAB = ROOT / "recordings" / "lab"
JUDGE_MODEL = "claude-sonnet-5-5"
POINTS = {"correct": 1.0, "partial": 0.5, "wrong": 0.0, "missing": 0.0}
MIN_WORDS = 3  # "Yeah.", "Okay." say nothing to grade
NAMES = {"now": "פסוקית-פסוקית", "utter": "עד הפסקה קצרה", "turn": "תור שלם", "google": "גוגל"}
_SENTENCE_END = re.compile(r"(?:(?<=[.?!][\"”])|(?<=[.?!]))\s+(?=[\"“A-Z])")  # a closing quote stays
_LATIN = re.compile(r"[A-Za-z][A-Za-z'-]+")
_FILLERS = {"um", "uh", "mm", "hmm", "mhm", "mmhmm", "mm-hmm"}

JUDGE_SYSTEM = """You check a live interpreter's English -> Hebrew \
translation for a Hebrew speaker who must understand every word of a job \
interview. You get the English sentences that were really said (numbered, \
with the speaker) and the Hebrew the interpreter produced, in the order it \
appeared (pieces separated by " | ").

For every numbered sentence decide:
- correct: a Hebrew reader understands exactly what was meant (dropping \
filler words like "um", "you know", "like" is fine; style is not graded)
- partial: the gist is right but a detail is lost or changed
- wrong: the meaning came out different, or it would mislead her
- missing: not translated at all
Quote the Hebrew that translates it (empty if missing). In "problem" say \
in simple Hebrew, in one short line, what went wrong (empty if correct). \
Set gender_error when the Hebrew gets a gender wrong: a man speaking about \
himself in feminine forms, or "you" addressed to the wrong gender (the \
listener of this recording is a man unless the sentences say otherwise).
List under "additions" anything the Hebrew says that nobody said."""

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["sentences", "additions"],
    "properties": {
        "sentences": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["n", "verdict", "hebrew", "problem", "gender_error"],
            "properties": {
                "n": {"type": "integer"},
                "verdict": {"type": "string", "enum": list(POINTS)},
                "hebrew": {"type": "string"},
                "problem": {"type": "string"},
                "gender_error": {"type": "boolean"},
            }}},
        "additions": {"type": "array", "items": {"type": "string"}},
    },
}


def units(reference: str) -> list[tuple[str, str]]:
    """(speaker, sentence) for every sentence worth grading."""
    found = []
    for line in reference.splitlines():
        if not line.strip() or line.lstrip().startswith("#") or ":" not in line:
            continue
        speaker, text = (part.strip() for part in line.split(":", 1))
        for sentence in _SENTENCE_END.split(text):
            if len(sentence.split()) >= MIN_WORDS:
                found.append((speaker, sentence.strip()))
    return found


def score(verdicts: list[dict], count: int) -> float:
    """Percent of sentences understood; a sentence the judge skipped counts as missing."""
    by_n = {v["n"]: v["verdict"] for v in verdicts}
    return round(100 * sum(POINTS.get(by_n.get(n, "missing"), 0) for n in range(1, count + 1)) / max(1, count), 1)


def latin_words(hebrew: str) -> list[str]:
    return _LATIN.findall(hebrew)


def voice_end(pieces: list[tuple[str, float]], speech_end: float) -> float:
    """Seconds after they stop until the Hebrew voice would finish (narrate.py's schedule)."""
    from tools.hear_incoming import start_and_rate

    prev_end = 0.0
    pieces = sorted(pieces, key=lambda p: p[1])
    for i, (text, ready) in enumerate(pieces):
        waiting = sum(len(t) for t, r in pieces[i + 1:] if r <= max(ready, prev_end))
        start, speed = start_and_rate(ready, prev_end, waiting)
        prev_end = start + len(text) / HEBREW_CHARS_PER_SEC / speed
    return round(prev_end - speech_end, 1)


def recognition(reference: str, heard: str) -> tuple[float, list[str]]:
    """(share of the words said that were heard right, the ones heard wrong or lost).

    Extra words are not errors: official transcripts are edited (they drop
    "you know", repetitions, false starts), so the recognizer hearing those
    is right, not wrong. Measured: counting them made 96% look like 65%.
    """
    import difflib

    from measure_speak import words

    said = words(" ".join(text for _speaker, text in (
        line.split(":", 1) for line in reference.splitlines() if ":" in line and not line.startswith("#"))))
    got = [w for w in words(heard) if w not in _FILLERS]
    right, diffs = 0, []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=said, b=got, autojunk=False).get_opcodes():
        if op == "equal":
            right += i2 - i1
        elif op in ("replace", "delete"):
            diffs.append(f"{' '.join(said[i1:i2])}  ->  {' '.join(got[j1:j2]) or '-'}")
    return right / max(1, len(said)), diffs


def judge(sentences: list[tuple[str, str]], hebrew_pieces: list[str]) -> dict:
    from livetranslator import net

    numbered = "\n".join(f"{n}. [{speaker}] {text}" for n, (speaker, text) in enumerate(sentences, 1))
    prompt = f"English that was really said:\n{numbered}\n\nThe interpreter's Hebrew:\n{' | '.join(hebrew_pieces)}"
    body = {
        "model": JUDGE_MODEL, "max_tokens": 16000,
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        "fallbacks": "default",
        "system": JUDGE_SYSTEM,
        "messages": [{"role": "user", "content": prompt}],
    }
    headers = {"content-type": "application/json", "x-api-key": _key(), "anthropic-version": "2026-10-21",
               "anthropic-beta": "server-side-fallback-2026-07-01"}
    reply = json.loads(net.post("https://api.anthropic.com/v1/messages", json.dumps(body).encode("utf-8"),
                                headers, timeout=300))
    if reply.get("stop_reason") in ("refusal", "max_tokens"):
        raise RuntimeError(f"judge stopped: {reply.get('stop_reason')}")
    text = "".join(b.get("text", "") for b in reply["content"] if b.get("type") == "text")
    return json.loads(text)


def _key() -> str:
    import os

    from tools.hear_incoming import load_keys

    load_keys()
    return os.environ["ANTHROPIC_API_KEY"]


def grade(name: str) -> dict:
    from tools.hear_incoming import last_voiced_sec
    from measure_incoming import load_16k

    results = json.loads((LAB / f"{name}.json").read_text(encoding="utf-8"))
    reference = (LAB / f"{name}.ref.txt").read_text(encoding="utf-8")
    sentences = units(reference)
    speech_end = last_voiced_sec(load_16k(str(LAB / f"{name}.wav")))
    summaries = {s["option"]: s for s in results["summaries"]}
    out = {"name": name, "sentences": [t for _s, t in sentences], "options": {}}
    heard = " ".join(r["source"] for r in results["pieces"].get("now", []))
    out["recognition_heard"], out["recognition_diffs"] = recognition(reference, heard)
    for option, rows in results["pieces"].items():
        rows = [r for r in rows if r.get("target") and not r["target"].startswith("[")]
        verdicts = judge(sentences, [r["target"] for r in rows]) if rows else {"sentences": [], "additions": []}
        hebrew = " ".join(r["target"] for r in rows)
        out["options"][option] = {
            "score": score(verdicts["sentences"], len(sentences)),
            "counts": {v: sum(1 for s in verdicts["sentences"] if s["verdict"] == v) for v in POINTS},
            "gender_errors": sum(1 for s in verdicts["sentences"] if s["gender_error"]),
            "latin": latin_words(hebrew),
            "delay": summaries.get(option, {}).get("avg_word"),
            "voice_end": voice_end([(r["target"], r["at"]) for r in rows], speech_end) if rows else None,
            "verdicts": verdicts["sentences"], "additions": verdicts["additions"],
        }
    return out


def report(g: dict) -> None:
    print(f"\nזיהוי הדיבור: {100 * g['recognition_heard']:.0f}% מהמילים שנאמרו נשמעו נכון")
    for diff in g["recognition_diffs"]:
        print(f"  נאמר: {diff}")
    print(f"\n{'צורה':<16}{'הבנה':>7}{'נכון':>6}{'חלקי':>6}{'שגוי':>6}{'חסר':>5}{'מין':>5}{'אנגלית':>8}"
          f"{'עיכוב':>8}{'קול נגמר':>10}")
    for option, o in g["options"].items():
        c = o["counts"]
        delay = f"{o['delay']:.1f}" if o["delay"] is not None else "-"
        voice = f"+{o['voice_end']:.0f}" if o["voice_end"] is not None else "-"
        print(f"{NAMES.get(option, option):<16}{o['score']:>6.0f}%{c['correct']:>6}{c['partial']:>6}{c['wrong']:>6}"
              f"{c['missing']:>5}{o['gender_errors']:>5}{len(o['latin']):>8}{delay:>8}{voice:>10}")
    for option, o in g["options"].items():
        bad = [v for v in o["verdicts"] if v["verdict"] != "correct" or v["gender_error"]]
        print(f"\n=== {NAMES.get(option, option)}: {len(bad)} משפטים עם בעיה")
        for v in bad:
            print(f"  {v['n']:>2}. [{v['verdict']}] {g['sentences'][v['n'] - 1]}\n      {v['hebrew']}\n      ← {v['problem']}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Grade the English -> Hebrew options of a lab recording")
    ap.add_argument("name", help="recording name in recordings/lab, e.g. nasa-cyber-en")
    g = grade(ap.parse_args().name)
    (LAB / f"{g['name']}.grades.json").write_text(json.dumps(g, ensure_ascii=False, indent=1), encoding="utf-8")
    report(g)


if __name__ == "__main__":
    main()
