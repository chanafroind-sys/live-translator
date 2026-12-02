"""Who you are and what you talk about, so the translator gets your words right.

my_world.txt (next to start.bat) holds a few lines about you: your work,
projects, the words of your field. It is not a script of what you will say;
it lets the translator recognise a misheard word from your world (in her
8-minute recording "הציון" was heard as "הציוד" and "eval" as "Haval", and
the translation came out "the equipment").

Entry point: background() -> the text, or "" when there is none. Used by
claude_translate.py for the phrases YOU speak. The file is re-read when it
changes; no restart needed.
"""
from __future__ import annotations

from .config import ROOT

FILE = ROOT / "my_world.txt"
EXAMPLE = ROOT / "my_world.example.txt"
MAX_CHARS = 2000  # sent with every phrase: keep it short and cheap

_cache: dict = {"mtime": None, "text": ""}


def background() -> str:
    if not FILE.exists() and EXAMPLE.exists():
        FILE.write_text(EXAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    mtime = FILE.stat().st_mtime if FILE.exists() else None
    if mtime != _cache["mtime"]:
        lines = FILE.read_text(encoding="utf-8-sig").splitlines() if FILE.exists() else []
        text = "\n".join(line.rstrip() for line in lines if line.strip() and not line.lstrip().startswith("#"))
        _cache.update(mtime=mtime, text=text[:MAX_CHARS])
    return _cache["text"]
