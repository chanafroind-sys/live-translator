"""Tests that other apps stay soft while narrating, even ones that start later.

    .venv\\Scripts\\python -m unittest discover tests
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from livetranslator.duck import Ducker, restore_saved_volumes


class FakeVolume:
    def __init__(self, level):
        self.level = level

    def GetMasterVolume(self):
        return self.level

    def SetMasterVolume(self, level, _ctx):
        self.level = level


def session(name, level=1.0, pid=1234, sid=None):
    proc = SimpleNamespace(pid=pid, name=lambda: name)
    return SimpleNamespace(InstanceIdentifier=sid or name, Process=proc, SimpleAudioVolume=FakeVolume(level))


class DuckTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.saved = Path(self.dir.name) / "ducked.json"
        self.sessions = []
        self.ducker = Ducker(SimpleNamespace(duck_volume=0.3), lambda: self.sessions, self.saved, watch=False)

    def tearDown(self):
        self.dir.cleanup()

    def test_lowers_others_and_restores(self):
        zoom = session("Zoom.exe", 0.8)
        self.sessions = [zoom]
        self.ducker.duck()
        self.assertAlmostEqual(zoom.SimpleAudioVolume.level, 0.24)
        self.assertEqual(json.loads(self.saved.read_text()), {"Zoom.exe": 0.8})
        self.ducker.restore()
        self.assertAlmostEqual(zoom.SimpleAudioVolume.level, 0.8)
        self.assertFalse(self.saved.exists())

    def test_app_that_starts_later_is_lowered_too(self):
        zoom = session("Zoom.exe")
        self.sessions = [zoom]
        self.ducker.duck()
        chrome = session("chrome.exe")  # joined the call after narration was on
        self.sessions.append(chrome)
        with self.ducker._lock:
            self.ducker._lower_new()
        self.assertAlmostEqual(chrome.SimpleAudioVolume.level, 0.3)
        self.assertAlmostEqual(zoom.SimpleAudioVolume.level, 0.3)  # not lowered twice

    def test_manual_tweak_while_ducked_is_kept(self):
        zoom = session("Zoom.exe")
        self.sessions = [zoom]
        self.ducker.duck()
        zoom.SimpleAudioVolume.level = 0.1  # she turned it down further
        with self.ducker._lock:
            self.ducker._lower_new()
        self.assertAlmostEqual(zoom.SimpleAudioVolume.level, 0.1)

    def test_our_own_voice_is_never_lowered(self):
        me = session("python.exe", pid=os.getpid())
        self.sessions = [me]
        self.ducker.duck()
        self.assertAlmostEqual(me.SimpleAudioVolume.level, 1.0)

    def test_new_level_reapplies_to_lowered_apps(self):
        zoom = session("Zoom.exe", 0.8)
        self.sessions = [zoom]
        self.ducker.duck()
        self.ducker.set_level(0.5)  # the bubble's slider
        with self.ducker._lock:
            self.ducker._apply_level()
        self.assertAlmostEqual(zoom.SimpleAudioVolume.level, 0.4)
        self.ducker.restore()
        self.assertAlmostEqual(zoom.SimpleAudioVolume.level, 0.8)

    def test_crash_leftovers_are_restored_at_start(self):
        self.saved.write_text(json.dumps({"Zoom.exe": 0.9}))
        zoom = session("Zoom.exe", 0.27)
        restore_saved_volumes(self.saved, lambda: [zoom])
        self.assertAlmostEqual(zoom.SimpleAudioVolume.level, 0.9)
        self.assertFalse(self.saved.exists())


if __name__ == "__main__":
    unittest.main()
