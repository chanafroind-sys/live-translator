"""Speaking direction: your Hebrew (real mic) -> English voice (virtual mic).

    real microphone ──► MicCapture ──┬──► ClauseSegmenter ─► Whisper (he) ─► he→en ─► Piper voice ─┐
                                     │                                                             │
                                     └──► Mixer: your voice (quiet) + English voice (loud) ◄───────┘
                                                  │
                                                  ▼
                                    "CABLE Input"  ==  "CABLE Output" mic in Zoom/Meet/...

When translation is off the mixer passes your voice through unchanged, so the
virtual mic always works like a normal microphone.
"""
from __future__ import annotations

import queue
import threading
import time
import warnings

import numpy as np

from .audio import FRAME, SAMPLE_RATE
from .clause_cut import is_cut_hallucination, make_speech_segmenter

import re

_FILLER = re.compile(r"[\s.,!?…]*(א+ה+|א+מ+|ה+מ+|א+ה+מ+|אה+ם+|uh+|um+|hmm+)[\s.,!?…]*", re.IGNORECASE)
OUT_RATE = 48000
OUT_FRAME = FRAME * OUT_RATE // SAMPLE_RATE  # 1440 samples = 30 ms
_VIRTUAL = ("cable", "vb-audio", "voicemeeter", "virtual")


def _is_virtual(name: str) -> bool:
    return any(v in name.lower() for v in _VIRTUAL)


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or len(x) == 0:
        return x.astype(np.float32)
    n = int(round(len(x) * dst / src))
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x).astype(np.float32)


def find_devices(sc, mic_name: str, out_name: str):
    """Return (real microphone, output speaker, output_is_virtual)."""
    mics = sc.all_microphones()
    mic = None
    if mic_name.lower() == "loopback":  # testing: "hear" what the speakers play
        mic = sc.get_microphone(str(sc.default_speaker().name), include_loopback=True)
    elif mic_name:
        mic = next((m for m in mics if mic_name.lower() in m.name.lower()), None)
    if mic is None:
        default = sc.default_microphone()
        # If Windows' default mic is the virtual cable, never record from it:
        # that would feed our own output back in.
        mic = default if not _is_virtual(default.name) else next((m for m in mics if not _is_virtual(m.name)), None)
    if mic is None:
        raise RuntimeError("No real microphone found")

    speakers = sc.all_speakers()
    out = next((s for s in speakers if out_name and out_name.lower() in s.name.lower()), None)
    if out is not None:
        return mic, out, True
    return mic, sc.default_speaker(), False


MAX_BACKLOG_FRAMES = 3  # ~90 ms of your voice may wait for the output
# A guessed sentence end is settled by the next partial (~0.3 s); with no
# newer text by then she paused, so the end was real and the voice goes on.
GUESS_WAIT_SEC = 0.8


def catch_up(q: "queue.Queue[np.ndarray]", frame: np.ndarray) -> np.ndarray:
    """Keep the pass-through delay from growing.

    The mic and the virtual cable run on slightly different clocks, so over a
    long call frames pile up between them, and your plain voice was arriving
    later and later (up to 1.5 s, the old queue size). If more than
    MAX_BACKLOG_FRAMES are waiting, drop the oldest and play the newest.
    """
    while q.qsize() > MAX_BACKLOG_FRAMES:
        try:
            frame = q.get_nowait()
        except queue.Empty:
            break
    return frame


class _TurboFallback:
    """If Groq is unreachable in turbo mode: the normal two-step path, still
    returning English so the rest of turbo works unchanged."""

    def __init__(self, pipeline):
        self.p = pipeline

    def transcribe(self, audio):
        hebrew = self.p.recognizer.transcribe(audio)
        return self.p.translator.translate(hebrew) if hebrew else ""


class SpeakPipeline:
    def __init__(self, settings, models_dir, on_line, on_status, on_error):
        self.s = settings
        self.models_dir = models_dir
        self.on_line, self.on_status, self.on_error = on_line, on_status, on_error
        self.enabled = threading.Event()
        if settings.speak_on_at_start:
            self.enabled.set()
        self.stopping = threading.Event()
        self.ready = False
        self.output_is_virtual = False
        self.seg_frames: "queue.Queue[np.ndarray]" = queue.Queue()
        self.mix_frames: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=50)
        self.phrases: "queue.Queue[tuple[np.ndarray, float, bool]]" = queue.Queue(maxsize=4)
        self.texts: "queue.Queue[tuple[str, float]]" = queue.Queue()
        self.tts = np.zeros(0, np.float32)  # English audio waiting to be mixed in
        self.tts_lock = threading.Lock()

    # ---- control --------------------------------------------------------
    def toggle(self) -> bool:
        if self.enabled.is_set():
            self.enabled.clear()
            with self.tts_lock:  # stop any English still queued
                self.tts = np.zeros(0, np.float32)
            for q in (self.phrases, self.texts):  # and anything not yet spoken
                while not q.empty():
                    q.get_nowait()
        else:
            self.enabled.set()
        return self.enabled.is_set()

    turbo = False
    turbo_asr = None

    def toggle_turbo(self) -> bool | None:
        """Turbo: Whisper hears Hebrew and returns English in one call (no
        separate translation step), and a shorter end-of-phrase pause.
        While on it also uses the fast voice (Piper): the natural voice
        alone takes 2-4 s to start on this laptop. Measured end of phrase ->
        first English audio: 0.57 s turbo vs 1.52 s normal (both Piper),
        noticeably less accurate. None = needs Groq (not available)."""
        if not self.turbo and self.turbo_asr is None:
            try:
                from .cloud_asr import GroqRecognizer

                self.turbo_asr = GroqRecognizer("he", self.s.groq_model, make_fallback=lambda: _TurboFallback(self),
                                                to_english=True)
            except RuntimeError:
                return None
        self.turbo = not self.turbo
        if getattr(self, "voice", None) is not None:
            self._use_voice("piper" if self.turbo else self.s.tts_engine)
        print(f"[speak] turbo {'ON' if self.turbo else 'OFF'}", flush=True)
        return self.turbo

    def _use_voice(self, engine: str) -> None:
        """Switch the voice in use without changing the saved preference.
        With the cloud voice there is nothing to switch: it is already the
        fastest and most natural (local voices are only its fallback)."""
        from .eleven_tts import ElevenVoice

        if isinstance(getattr(self, "voice", None), ElevenVoice):
            return
        from copy import copy

        from .engines import make_voice

        voices = getattr(self, "voices", {})
        if engine not in voices:
            cfg = copy(self.s)
            cfg.tts_engine = engine
            voices[engine] = make_voice(cfg, self.models_dir)
            self.voices = voices
        self.voice = voices[engine]

    def toggle_polish(self) -> bool | None:
        """Switch 'polish my English' on/off. None = needs Claude (not available)."""
        tr = getattr(self, "translator", None)
        if tr is None or not hasattr(tr, "polish"):
            return None
        tr.polish = not tr.polish
        print(f"[speak] polish {'ON' if tr.polish else 'OFF'}", flush=True)
        return tr.polish

    def toggle_voice(self) -> str:
        """Switch the English voice: natural (Kokoro) <-> fast (Piper)."""
        from .config import save_setting

        new = "piper" if self.s.tts_engine == "kokoro" else "kokoro"
        self.s.tts_engine = new
        if not self.turbo:  # turbo keeps the fast voice until it's turned off
            self._use_voice(new)
        save_setting("tts_engine", new)
        print(f"[speak] voice -> {new}", flush=True)
        return new

    def start(self) -> None:
        threading.Thread(target=self._audio_loop, daemon=True, name="speak-audio").start()
        threading.Thread(target=self._boot_models, daemon=True, name="speak-boot").start()

    def stop(self) -> None:
        self.stopping.set()

    # ---- audio I/O: runs from the start so the virtual mic always works --
    def _audio_loop(self) -> None:
        try:
            import soundcard as sc

            warnings.filterwarnings("ignore", category=sc.SoundcardRuntimeWarning)
            mic, out, virtual = find_devices(sc, self.s.mic_device, self.s.speak_output_device)
            self.output_is_virtual = virtual
            self.on_status(mic.name, out.name, virtual)
            threading.Thread(target=self._mix_loop, args=(out,), daemon=True, name="speak-mix").start()
            with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=FRAME) as rec:
                while not self.stopping.is_set():
                    frame = np.asarray(rec.record(numframes=FRAME), dtype=np.float32).reshape(-1)
                    self.seg_frames.put(frame)
                    try:
                        self.mix_frames.put_nowait(frame)
                    except queue.Full:
                        pass
        except Exception as e:
            self.on_error(f"שגיאת מיקרופון: {e}")

    def _mix_loop(self, out) -> None:
        """Your voice is the clock: every 30 ms of mic audio produces 30 ms of output."""
        try:
            import soundcard as sc  # noqa: F401  (COM init for this thread)

            with out.player(samplerate=OUT_RATE, channels=1, blocksize=OUT_FRAME) as player:
                while not self.stopping.is_set():
                    try:
                        frame = self.mix_frames.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    frame = catch_up(self.mix_frames, frame)
                    on = self.enabled.is_set()
                    # In test mode (no virtual cable) the output is your own
                    # speakers, so don't echo your voice back at you.
                    gain = (self.s.original_voice_gain if on else 1.0) if self.output_is_virtual else 0.0
                    chunk = _resample(frame, SAMPLE_RATE, OUT_RATE)[:OUT_FRAME] * gain
                    if len(chunk) < OUT_FRAME:
                        chunk = np.pad(chunk, (0, OUT_FRAME - len(chunk)))
                    with self.tts_lock:
                        if len(self.tts):
                            take = self.tts[:OUT_FRAME]
                            self.tts = self.tts[OUT_FRAME:]
                            chunk[: len(take)] += take
                    player.play(np.clip(chunk, -1, 1))
        except Exception as e:
            self.on_error(f"שגיאת פלט שמע: {e}")

    # ---- recognition / translation / voice ------------------------------
    def _boot_models(self) -> None:
        from .app import cloud_credentials

        creds = cloud_credentials(self.s)
        if creds:
            self._boot_cloud(*creds)
            return
        try:
            from .engines import make_recognizer, make_translator, make_voice

            self.recognizer = make_recognizer(self.s, self.s.speak_whisper_model, "he")
            self.translator = make_translator(self.s, "he", "en", self.s.he_en_model_dir)
            if hasattr(self.translator, "polish"):
                self.translator.polish = self.s.polish_on_at_start
            self.voice = make_voice(self.s, self.models_dir)
            self.voices = {self.s.tts_engine: self.voice}
            if self.s.turbo_on_at_start:
                self.toggle_turbo()
        except Exception as e:
            self.on_error(f"שגיאה בטעינת מודלי דיבור: {e}")
            return
        self.ready = True
        threading.Thread(target=self._segment_loop, daemon=True, name="speak-seg").start()
        threading.Thread(target=self._work_loop, daemon=True, name="speak-work").start()
        threading.Thread(target=self._voice_loop, daemon=True, name="speak-voice").start()

    def _boot_cloud(self, key: str, region: str) -> None:
        """Azure: streaming he->en translation, then an Azure neural voice."""
        from .cloud import AzureStreamTranslator, AzureVoice

        finals: "queue.Queue[tuple[str, str, float]]" = queue.Queue()
        try:
            self.voice = AzureVoice(key, region, self.s.azure_voice)
            self.cloud = AzureStreamTranslator(
                key, region, "he", "en", self.s.mic_speech_threshold, int(self.s.silence_end_sec * 1000),
                on_partial=lambda he, en: None,
                on_final=lambda he, en, lag: finals.put((he, en, time.time())),
                on_error=self.on_error,
            )
        except Exception as e:
            self.on_error(f"שגיאת ענן: {e}")
            return

        def feed():
            while not self.stopping.is_set():
                try:
                    frame = self.seg_frames.get(timeout=0.2)
                except queue.Empty:
                    continue
                if self.enabled.is_set():  # nothing is sent while off
                    self.cloud.push(frame)
            self.cloud.close()

        def speak():
            while not self.stopping.is_set():
                try:
                    he, en, got_at = finals.get(timeout=0.2)
                except queue.Empty:
                    continue
                if not self.enabled.is_set() or not en:
                    continue
                try:
                    started = self._queue_voice(en)
                    self.on_line(he, en, (started or time.time()) - got_at)
                except Exception as e:
                    self.on_error(str(e))

        threading.Thread(target=feed, daemon=True, name="speak-cloud-feed").start()
        threading.Thread(target=speak, daemon=True, name="speak-cloud-voice").start()
        self.ready = True

    def _queue_voice(self, english: str) -> float | None:
        """Synthesize and queue for the mixer; returns when audio first queued."""
        first = None
        for pcm in self.voice.speak(english):
            if not self.enabled.is_set():
                break
            pcm = _resample(pcm, self.voice.sample_rate, OUT_RATE)
            with self.tts_lock:
                self.tts = np.concatenate([self.tts, pcm])
            first = first or time.time()
        return first

    stream = None
    stream_off = False  # unavailable (no key/permission, offline): phrase path

    def _stream(self):
        """The streaming recognizer, or None to use the phrase path (also in turbo)."""
        if self.turbo or self.stream_off or not self.s.speak_stream_asr:
            return None
        if self.stream is None:
            from .speak_stream import SpeechStream

            try:
                self.stream = SpeechStream(self.s, self._stream_piece)
                print("[speak] he: ElevenLabs realtime (clause by clause)", flush=True)
            except RuntimeError as e:  # no ElevenLabs key
                print(f"[speak] streaming unavailable ({e}): phrase path", flush=True)
                self.stream_off = True
                return None
        if self.stream.failed:
            print(f"[speak] streaming unavailable ({self.stream.failed}): phrase path", flush=True)
            self.stream.close()
            self.stream, self.stream_off = None, True
            return None
        return self.stream

    def _stream_piece(self, hebrew: str, ready_at: float) -> None:
        print(f"[speak] stream piece: {hebrew!r}", flush=True)
        if self.enabled.is_set() and not _FILLER.fullmatch(hebrew.strip()):
            self.texts.put((hebrew, ready_at, False))

    def _segment_loop(self) -> None:
        seg = make_speech_segmenter(self.s)
        while not self.stopping.is_set():
            try:
                frame = self.seg_frames.get(timeout=0.2)
            except queue.Empty:
                continue
            if not self.enabled.is_set():
                continue
            stream = self._stream()
            if stream:  # heard like dictation, cut by meaning (speak_stream.py)
                stream.push(frame)
                continue
            # Turbo ends a phrase after a shorter pause.
            pause = self.s.turbo_silence_sec if self.turbo else self.s.silence_end_sec
            seg.silence_frames = int(pause * SAMPLE_RATE / FRAME)
            phrase = seg.push(frame)
            if phrase is not None:
                item = (phrase, time.time(), seg.starts_mid_speech)
                try:
                    self.phrases.put_nowait(item)
                except queue.Full:
                    self.phrases.get_nowait()
                    self.phrases.put_nowait(item)

    def _work_loop(self) -> None:
        while not self.stopping.is_set():
            try:
                audio, ended_at, mid_word = self.phrases.get(timeout=0.2)
            except queue.Empty:
                continue
            if not self.enabled.is_set():
                continue
            from .app import merge_backlog

            audio, ended_at = merge_backlog(self.phrases, audio, ended_at)
            if np.abs(audio).max() < 0.01:  # a bump or breath, not speech (speech here peaks ~0.04+)
                continue
            t0 = time.time()
            if self.turbo and self.turbo_asr:
                english = self.turbo_asr.transcribe(audio)  # heard and translated in one call
                print(f"[speak] turbo in {time.time() - t0:.1f}s: {english!r}", flush=True)
                if english:
                    self.texts.put((english, ended_at, True))
                continue
            hebrew = self.recognizer.transcribe(audio)
            print(f"[speak] heard {len(audio) / SAMPLE_RATE:.1f}s (peak {np.abs(audio).max():.3f}), "
                  f"recognised in {time.time() - t0:.1f}s: {hebrew!r}", flush=True)
            if hebrew and _FILLER.fullmatch(hebrew.strip()):
                continue  # "אה", "אממ": nothing to say
            if is_cut_hallucination(hebrew, mid_word):
                continue  # Whisper's "תודה רבה" for half a word
            if hebrew:
                # Hand off: the next phrase is recognised while this one is
                # being translated and voiced.
                self.texts.put((hebrew, ended_at, False))

    def _voice_loop(self) -> None:
        while not self.stopping.is_set():
            try:
                text, ended_at, is_english = self.texts.get(timeout=0.2)
            except queue.Empty:
                continue
            if not self.enabled.is_set():
                continue
            t0 = time.time()
            hebrew = "" if is_english else text
            stream = getattr(self.translator, "translate_stream", None)
            if is_english:  # turbo: already English
                clauses = [text]
            else:
                clauses = stream(text) if stream else [self.translator.translate(text)]
            parts, first_audio = [], None
            check = getattr(text, "check", None)  # a guessed sentence end (sentence_guess.py)
            for clause in clauses:  # voice each clause as soon as Claude writes it
                if not clause or not self.enabled.is_set():
                    continue
                if check:  # decided by now, usually: translating took longer than the next partial
                    if not check.wait(GUESS_WAIT_SEC):
                        print(f"[speak] taken back before speaking: {text!r}", flush=True)
                        getattr(self.translator, "forget", lambda t: None)(text)
                        break
                    check = None
                if not parts:
                    print(f"[speak] first words after {time.time() - t0:.2f}s", flush=True)
                parts.append(clause)
                started = self._queue_voice(clause)
                first_audio = first_audio or started
            if parts:
                english = " ".join(parts)
                print(f"[speak] translated in {time.time() - t0:.1f}s: {english!r}", flush=True)
                self.on_line(hebrew, english, (first_audio or time.time()) - ended_at)
