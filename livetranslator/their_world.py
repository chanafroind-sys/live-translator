"""Their world: who you are talking to, so their English is heard and
translated right. The other side of background.py (your world).

their_world.txt (next to start.bat) holds a few lines about the other side:
the company, the role, the job description, the words of their field. In
a test, "Kubernetes" from the interviewer was heard as "Cuba or Nets" and
translated "לקובה או לנטס": the recognizer had never been told the word.

Used twice:
  their_terms()  English words and phrases from the file, sent to the
                 streaming recognizer as keyterms (incoming_stream.py),
                 read when the app starts
  their_world()  the text, as context for translating what they say
                 (re-read when the file changes)

Entry points: their_world(), their_terms().
"""
from __future__ import annotations

import re

from .config import ROOT

FILE = ROOT / "their_world.txt"
EXAMPLE = ROOT / "their_world.example.txt"
MAX_CHARS = 2000  # sent with every request: keep it short and cheap
MAX_TERMS = 30  # the recognizer takes 50 keyterms; leave room for yours
# A term: one to three English words ("Kubernetes", "false positive", "CI/CD"),
# alone between commas or after a colon. A whole English sentence is context,
# not a term.
_TERM = re.compile(r"[A-Za-z][A-Za-z0-9+#/-]*(?: [A-Za-z][A-Za-z0-9+#/-]*){0,2}")

_cache: dict = {"mtime": None, "text": ""}


def their_world() -> str:
    if not FILE.exists() and EXAMPLE.exists():
        FILE.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    mtime = FILE.stat().st_mtime if FILE.exists() else None
    if mtime != _cache["mtime"]:
        lines = FILE.read_text(encoding="utf-8-sig").splitlines() if FILE.exists() else []
        text = "\n".join(line.rstrip() for line in lines if line.strip() and not line.lstrip().startswith("#"))
        _cache.update(mtime=mtime, text=text[:MAX_CHARS])
    return _cache["text"]


def their_terms() -> list[str]:
    """English words and phrases in the file, each once, in order."""
    seen, terms = set(), []
    for chunk in re.split(r"[,:;\n]", their_world()):
        term = chunk.strip().rstrip(".")
        if len(term) > 1 and _TERM.fullmatch(term) and term.lower() not in seen:
            seen.add(term.lower())
            terms.append(term)
    return terms[:MAX_TERMS]
