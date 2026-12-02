"""The lab's "hear it" button: one option's translation, the way you would hear it.

For an English recording (their English -> your Hebrew), an option's
results (Hebrew pieces and when each appeared, saved in <name>.json by
server.py) are voiced with the app's Hebrew voice and placed over the
recording the way narrate.py plays them: the English soft underneath, never
two Hebrew pieces at once, faster (up to x1.3) when the voice falls behind
(tools/hear_incoming.py, render()).

Files are made on the first click and kept in recordings/lab/hear/ (a
separate folder, so they don't show up as recordings).

Entry point: hear_file(out_dir, name, option) -> path of the WAV.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

_voice: dict = {}
_lock = threading.Lock()  # one rendering at a time: they share the voice


def _hebrew_voice():
    if "he" not in _voice:
        from livetranslator.config import MODELS_DIR, load_settings
        from livetranslator.engines import make_hebrew_voice

        _voice["he"] = make_hebrew_voice(load_settings(), MODELS_DIR)
    return _voice["he"]


def pieces_of(results: dict, option: str) -> list[tuple[str, float]]:
    """(Hebrew, seconds into the recording when it appeared) for one option."""
    return [(row["target"], row["at"]) for row in results["pieces"].get(option, [])
            if row.get("target") and not row["target"].startswith("[")]  # "[שגיאה: ...]"


def hear_file(out_dir: Path, name: str, option: str) -> Path:
    from tools.hear_incoming import render, save

    from livetranslator.config import load_settings
    from tools.measure_incoming import load_16k

    path = out_dir / "hear" / f"{name}-{option}.wav"
    data = out_dir / f"{name}.json"
    if path.exists() and path.stat().st_mtime >= data.stat().st_mtime:  # compared again: make it again
        return path
    results = json.loads(data.read_text(encoding="utf-8"))
    if results.get("direction") != "en":
        raise ValueError("only for English recordings (their English -> your Hebrew)")
    settings = load_settings()
    with _lock:
        voice = _hebrew_voice()
        mix, _rows = render(load_16k(str(out_dir / f"{name}.wav")), pieces_of(results, option), voice,
                            settings.duck_volume, settings.narration_volume)
        save(path, mix, voice.sample_rate)
    return path
