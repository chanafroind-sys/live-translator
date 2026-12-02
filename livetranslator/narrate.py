"""Hebrew narration of the subtitles: hear the translation, original quieter.

While narration is on, every other app (Zoom, Chrome, ...) is lowered to
`duck_volume` (duck.py), even apps that start playing later, and our Hebrew
voice plays at full volume. Volumes are restored when narration is switched
off or the app exits.

The subtitles listen to "what the PC plays", which now includes our own
Hebrew voice; `busy()` lets the pipeline ignore audio while we speak.
"""
from __future__ import annotations

import queue
import threading
import time
import warnings

import numpy as np

from .duck import Ducker, restore_saved_volumes
from .tempo import Stretcher, rate_for

HEBREW_CHARS_PER_SEC = 11.3  # ElevenLabs Hebrew, measured


class Narrator:
    def __init__(self, settings, models_dir):
        self.s = settings
        self.models_dir = models_dir
        # (priority, order, queued_at, text): translations (0) always before
        # term explanations (1), so an explanation never delays a translation.
        self.texts: "queue.PriorityQueue[tuple]" = queue.PriorityQueue()
        self._order = 0
        self.on = threading.Event()
        self.quiet_until = 0.0
        self.speaking = False  # from taking a text until its audio has played
        self.voice = None
        # Voiced audio waiting to be played: ("start", queued_at) / pcm / ("end",).
        # The next clause is voiced while the current one plays (no gap), and
        # how late a clause starts sets how fast it plays (tempo.py).
        self.audio: "queue.Queue" = queue.Queue()
        restore_saved_volumes()  # left over from a crash / forced close
        self.ducker = Ducker(settings)
        threading.Thread(target=self._voice_loop, daemon=True, name="narrate-voice").start()
        threading.Thread(target=self._loop, daemon=True, name="narrate").start()
        # Loading the Hebrew voice (with its niqqud model) takes ~8 s: do it
        # now, in the background, so the first narration isn't late.
        threading.Thread(target=self._load_voice, daemon=True, name="narrate-load").start()

    def _load_voice(self) -> None:
        try:
            from .eleven_tts import ElevenVoice
            from .engines import make_hebrew_voice

            t0 = time.time()
            voice = make_hebrew_voice(self.s, self.models_dir)
            if not isinstance(voice, ElevenVoice):
                list(voice.speak("שלום"))  # warm up the local model (the cloud needs none)
            self.voice = voice
            print(f"[narrate] Hebrew voice ready in {time.time() - t0:.1f}s", flush=True)
        except Exception as e:
            print(f"[narrate] Hebrew voice unavailable: {e}", flush=True)

    # ---- control --------------------------------------------------------
    def set(self, on: bool) -> None:
        if on:
            self.on.set()
            self.ducker.duck()
        else:
            self.on.clear()
            while not self.texts.empty():
                self.texts.get_nowait()
            self._drop_audio()
            self.ducker.restore()

    def toggle(self) -> bool:
        self.set(not self.on.is_set())
        return self.on.is_set()

    def say(self, hebrew: str, explanation: bool = False) -> None:
        if self.on.is_set() and hebrew:
            self._order += 1
            self.texts.put((1 if explanation else 0, self._order, time.time(), hebrew))

    def busy(self) -> bool:
        """True while we are (about to be) speaking, plus a short tail."""
        return (self.speaking or not self.texts.empty() or not self.audio.empty()
                or time.time() < self.quiet_until)

    def close(self) -> None:
        self.ducker.restore()

    # ---- speaking -------------------------------------------------------
    def _drop_audio(self) -> None:
        while not self.audio.empty():
            self.audio.get_nowait()

    def _backlog_sec(self, queued_at: float) -> float:
        """How far behind a clause starts: how long its translation has waited
        (beyond the normal ~0.3 s to voice it), plus translations not voiced yet."""
        texts = sum(len(t[3]) for t in list(self.texts.queue) if t[0] == 0)
        return max(0.0, time.time() - queued_at - 0.3) + texts / HEBREW_CHARS_PER_SEC

    def _voice_loop(self) -> None:
        """Texts -> audio, running ahead of the player."""
        while self.voice is None:  # loading in the background
            time.sleep(0.1)
        while True:
            priority, _, queued_at, text = self.texts.get()
            if not self.on.is_set():
                continue
            if priority and time.time() - queued_at > 8:
                continue  # explanation went stale while they kept talking
            self.speaking = True
            self.audio.put(("start", queued_at))
            t0, first = time.time(), True
            try:
                for pcm in self.voice.speak(text):
                    if not self.on.is_set():
                        break
                    if first:
                        print(f"[narrate] voiced in {time.time() - t0:.1f}s: {text}", flush=True)
                        first = False
                    self.audio.put(pcm)
            finally:
                self.audio.put(("end",))

    def _loop(self) -> None:
        """One output stream kept open for the app's whole life.

        Windows applies the "exclude this app" capture rule to a stream only
        after it starts, so a fresh stream per sentence leaked its first
        moments back into the subtitles ("שלום" -> "Hello" -> "שלום"...).
        A single long-lived stream (silence when idle) never leaks.
        """
        import soundcard as sc

        warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning)
        while self.voice is None:  # loading in the background
            time.sleep(0.1)
        rate = self.voice.sample_rate
        block = rate // 20  # 50 ms
        silence = np.zeros(block, np.float32)
        stretcher = Stretcher(1.0, rate)
        while True:
            try:
                with sc.default_speaker().player(samplerate=rate, channels=1, blocksize=block) as player:
                    while True:
                        try:
                            item = self.audio.get(timeout=0.05)
                        except queue.Empty:
                            if self.texts.empty():
                                self.speaking = False
                            player.play(silence)
                            continue
                        if isinstance(item, tuple):
                            if item[0] == "start":  # tempo is set per clause
                                behind = self._backlog_sec(item[1])
                                speed = rate_for(behind)
                                if speed > 1.0:
                                    print(f"[narrate] behind {behind:.1f}s: x{speed}", flush=True)
                                stretcher = Stretcher(speed, rate)
                                continue
                            pcm = stretcher.flush()  # "end"
                        else:
                            pcm = stretcher.process(item)
                        if len(pcm) and self.on.is_set():
                            self.quiet_until = time.time() + len(pcm) / rate + 0.4
                            player.play(pcm * self.s.narration_volume)
            except Exception as e:  # device unplugged etc.: reopen
                print(f"[narrate] {e}", flush=True)
                time.sleep(1)
