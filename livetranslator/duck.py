"""Other apps quieter while narrating: their English soft, our Hebrew loud.

While narration is on, every other app (Zoom, Chrome, ...) plays at
`duck_volume` of its own level, through Windows' per-app mixer. Apps that
start playing only later (joining the call after narration was switched on,
a new browser tab) are caught by a check every couple of seconds; apps
already lowered are left alone, so a manual mixer tweak is never undone.

Originals are written to disk BEFORE anything is lowered, so a crash or a
forced close can never leave Zoom/Chrome quiet: the next start (or
restore_saved_volumes()) puts them back.

The level can change live (the bubble's slider): set_level() wakes the
watcher, which re-applies it to every lowered app at once.

Entry points: Ducker.duck() / restore() / set_level(), restore_saved_volumes().
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from .config import ROOT

SAVED = ROOT / "ducked_volumes.json"
WATCH_EVERY_SEC = 2.0


def _all_sessions():
    from pycaw.pycaw import AudioUtilities

    return AudioUtilities.GetAllSessions()


def restore_saved_volumes(saved_path: Path = SAVED, sessions=_all_sessions) -> None:
    """Put back volumes a crashed / force-closed run left lowered."""
    if not saved_path.exists():
        return
    try:
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        for s in sessions():
            if s.Process and s.Process.name() in saved:
                s.SimpleAudioVolume.SetMasterVolume(float(saved[s.Process.name()]), None)
        saved_path.unlink()
        print("[duck] restored app volumes from last run", flush=True)
    except Exception as e:
        print(f"[duck] could not restore saved volumes: {e}", flush=True)


class Ducker:
    def __init__(self, settings, sessions=_all_sessions, saved_path: Path = SAVED, watch: bool = True):
        self.s = settings
        self._all = sessions
        self.saved_path = saved_path
        self.active = False
        # Session instance id -> (app name, its volume before we lowered it).
        # Per session, not per process: one process can own several.
        self.originals: dict[str, tuple[str, float]] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._new_level = False
        if watch:
            threading.Thread(target=self._watch, daemon=True, name="duck-watch").start()

    def duck(self) -> None:
        with self._lock:
            self.active = True
            self._lower_new()

    def restore(self) -> None:
        with self._lock:
            self.active = False
            if not self.originals:
                return
            try:
                for s in self._others():
                    if s.InstanceIdentifier in self.originals:
                        s.SimpleAudioVolume.SetMasterVolume(self.originals[s.InstanceIdentifier][1], None)
            except Exception as e:
                print(f"[duck] could not restore volumes: {e}", flush=True)
                return  # keep the file so the next start retries
            self.originals = {}
            self.saved_path.unlink(missing_ok=True)

    def set_level(self, level: float) -> None:
        """New share of their own volume; applied by the watcher thread, so
        a slider dragged on the UI thread never waits on Windows' mixer."""
        self.s.duck_volume = max(0.0, min(1.0, level))
        self._new_level = True
        self._wake.set()

    def _others(self):
        me = os.getpid()
        return [s for s in self._all() if s.Process and s.Process.pid != me]

    def _lower_new(self) -> None:
        """Lower every session not lowered yet; the caller holds the lock."""
        try:
            fresh = [s for s in self._others() if s.InstanceIdentifier not in self.originals]
            if not fresh:
                return
            for s in fresh:
                self.originals[s.InstanceIdentifier] = (s.Process.name(), s.SimpleAudioVolume.GetMasterVolume())
            names = {name: vol for name, vol in self.originals.values()}
            self.saved_path.write_text(json.dumps(names), encoding="utf-8")
            for s in fresh:
                s.SimpleAudioVolume.SetMasterVolume(self.originals[s.InstanceIdentifier][1] * self.s.duck_volume, None)
        except Exception as e:
            print(f"[duck] could not lower other apps: {e}", flush=True)

    def _apply_level(self) -> None:
        """Re-lower every lowered app to the current level; caller holds the lock."""
        try:
            for s in self._others():
                if s.InstanceIdentifier in self.originals:
                    s.SimpleAudioVolume.SetMasterVolume(self.originals[s.InstanceIdentifier][1] * self.s.duck_volume, None)
        except Exception as e:
            print(f"[duck] could not change the level: {e}", flush=True)

    def _watch(self) -> None:
        try:
            import comtypes

            comtypes.CoInitialize()  # pycaw is COM: every thread needs it
        except Exception:
            pass
        while True:
            self._wake.wait(WATCH_EVERY_SEC)
            self._wake.clear()
            with self._lock:
                if self.active:
                    if self._new_level:
                        self._new_level = False
                        self._apply_level()
                    self._lower_new()
