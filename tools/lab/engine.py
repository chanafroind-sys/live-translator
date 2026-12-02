"""The options the lab compares, run side by side on the same audio.

An option = where the words come from (a "source") + who translates them.
Sources:
  stream_v3  ElevenLabs Scribe v3 live: words every 0.2-0.4 s (the app's default)
  stream_v2  ElevenLabs Scribe v2 realtime: words once a second (the previous model)
  phrase     wait for a pause, then Groq Whisper large-v3 (the oldest path)
Translators: Claude (the app's, with context and the Hebrew rules) or Google
Translate (reference only, the free public endpoint; not used by the app).

Several options share one source (stream_v3 feeds Claude and Google), so
they hear exactly the same words and differ only in translation.

Their English -> your Hebrew has its own options (EN_OPTIONS): the same
words cut three ways, to hear which form works best (tools/lab/hear.py
plays each the way the narration would):
  stream_v3         clause by clause (the app today)
  stream_v3:commit  everything since the last short pause (~0.5 s)
  stream_v3:turn    the whole turn once they stop (turn_recap.py), with context

Entry points: options_for(direction); Run(direction, emit, ref_words) with
.push(frame) for each 30 ms frame and .finish() at the end. emit(dict)
sends events to the page (server.py).
"""
from __future__ import annotations

import json
import queue
import threading
import time
import urllib.parse
import urllib.request

from livetranslator.audio import PhraseSegmenter
from livetranslator.config import load_settings
from livetranslator.engines import make_recognizer, make_translator
from livetranslator.speak import GUESS_WAIT_SEC
from livetranslator.speak_stream import HebrewCutter
from livetranslator.stream_asr import StreamRecognizer, keyterms_from_vocabulary
from livetranslator.stream_cut import StreamCutter
from livetranslator.their_world import their_terms
from livetranslator.turn_recap import TurnTracker

# (id, source, translator, name shown, what it is)
OPTIONS = [
    ("now", "stream_v3", "claude", "המצב הנוכחי", "זיהוי זורם חדש (מילה-מילה) + Claude"),
    ("google", "stream_v3", "google", "גוגל טרנסלייט", "אותו זיהוי בדיוק, תרגום של גוגל, להשוואה"),
    ("v2", "stream_v2", "claude", "זיהוי זורם ישן", "עדכון פעם בשנייה + Claude"),
    ("phrase", "phrase", "claude", "לפי הפסקות", "מחכה שתעצרי, ואז Groq + Claude (הדרך הכי ישנה)"),
]
# Their English -> your Hebrew: one recognizer, cut three ways.
EN_OPTIONS = [
    ("now", "stream_v3", "claude", "פסוקית-פסוקית (המצב הנוכחי)", "כל פסוקית מתורגמת ונאמרת מיד"),
    ("utter", "stream_v3:commit", "claude", "עד הפסקה קצרה",
     "מחכה להפסקה של חצי שנייה, ואז מתרגם את כל מה שנאמר מאז"),
    ("turn", "stream_v3:turn", "turn", "תור שלם", "מחכה שהוא יסיים (1.5 שניות שקט) ומתרגם הכל בבת אחת, עם הקשר"),
    ("google", "stream_v3", "google", "גוגל טרנסלייט", "פסוקית-פסוקית, תרגום של גוגל, להשוואה"),
]
MODELS = {"stream_v3": "scribe_v3_live", "stream_v2": "scribe_v2_realtime"}


def options_for(direction: str) -> list[tuple]:
    return EN_OPTIONS if direction == "en" else OPTIONS


class TurnTranslator:
    """A whole turn at once, with the earlier turns as context (turn_recap.py)."""

    def __init__(self, translator):
        self.translator, self.previous = translator, []

    def translate_stream(self, text):
        from livetranslator.turn_recap import PREVIOUS_TURNS, translate_turn

        hebrew = translate_turn(self.translator, text, self.previous[-PREVIOUS_TURNS:])
        self.previous.append(text)
        yield hebrew


class GoogleTranslator:
    """Google Translate's free public endpoint: a reference, not for the app."""

    def __init__(self, src: str, tgt: str):
        self.src, self.tgt = src, tgt

    def translate_stream(self, text: str):
        from livetranslator.net import CTX

        url = ("https://translate.googleapis.com/translate_a/single?client=gtx&dt=t"
               f"&sl={self.src}&tl={self.tgt}&q={urllib.parse.quote(text)}")
        data = json.loads(urllib.request.urlopen(url, context=CTX, timeout=8).read())
        yield "".join(part[0] for part in data[0])


class StreamSource:
    def __init__(self, settings, lang: str, model: str, on_partial, on_piece):
        self.on_partial, self.on_piece = on_partial, on_piece
        if lang == "he":
            self.cutter = HebrewCutter(min_words=settings.speak_stream_min_words,
                                       lookahead=settings.speak_stream_lookahead)
            silence = settings.speak_stream_commit_sec
        else:
            self.cutter = StreamCutter(min_words=settings.stream_min_words, lookahead=settings.stream_lookahead)
            silence = settings.stream_silence_sec
        keyterms = keyterms_from_vocabulary()
        if lang == "en":  # as in the app: their words first (their_world.py)
            keyterms = their_terms() + keyterms
        # Options fed longer stretches of the same words: "commit" gets each
        # stretch up to a short pause, "turn" each whole turn (EN_OPTIONS).
        self.views = {"commit": [], "turn": []}
        self.turns = TurnTracker(settings.turn_end_sec)
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.asr = StreamRecognizer(lang, self._partial, self._commit, silence_sec=silence, model=model,
                                    keyterms=keyterms)
        if lang == "en":
            threading.Thread(target=self._watch_turns, daemon=True, name="lab-turns").start()

    @property
    def failed(self):
        return self.asr.failed

    def push(self, frame):
        self.asr.push(frame)

    def close(self):
        self.asr.close()
        self.closed.set()
        with self.lock:  # the recording ended: whatever is left is the last turn
            rest = self.turns.take()
        self._send_turn(rest)

    def _partial(self, text):
        self.on_partial(text)
        with self.lock:
            self.turns.heard(text)
        for piece in self.cutter.partial(text):
            self.on_piece(piece, time.time())

    def _commit(self, text):
        self.on_partial("")
        with self.lock:
            self.turns.commit(text)
        if text.strip():
            for option in self.views["commit"]:
                option.add(text.strip(), time.time())
        rest = self.cutter.commit(text)
        if rest:
            self.on_piece(rest, time.time())

    def _watch_turns(self):
        while not self.closed.wait(0.1):
            with self.lock:
                done = self.turns.take_if_over()
            if done:
                self._send_turn(done[0])

    def _send_turn(self, text):
        if text:
            for option in self.views["turn"]:
                option.add(text, time.time())


class PhraseSource:
    """Pause-based: a phrase ends after a silence, then Groq recognizes it."""

    def __init__(self, settings, lang: str, on_partial, on_piece):
        self.on_piece = on_piece
        model = settings.speak_whisper_model if lang == "he" else settings.whisper_model
        self.recognizer = make_recognizer(settings, model, lang)
        max_sec = settings.speak_max_phrase_sec if lang == "he" else settings.max_phrase_sec
        self.seg = PhraseSegmenter(settings.mic_speech_threshold, settings.silence_end_sec, max_sec, adaptive=True)
        self.phrases: "queue.Queue" = queue.Queue()
        self.failed = None
        threading.Thread(target=self._work, daemon=True, name="lab-phrase").start()

    def push(self, frame):
        phrase = self.seg.push(frame)
        if phrase is not None:
            self.phrases.put(phrase)

    def close(self):
        self.phrases.put(None)

    def _work(self):
        while True:
            phrase = self.phrases.get()
            if phrase is None:
                return
            text = self.recognizer.transcribe(phrase)
            if text:
                self.on_piece(text, time.time())


class Option:
    """One source's pieces -> one translator -> events for the page."""

    def __init__(self, oid, translator, run):
        self.id, self.translator, self.run = oid, translator, run
        self.pieces: "queue.Queue" = queue.Queue()
        self.results = []  # dicts sent to the page, kept for the summary file
        self.word_delays = []  # per spoken word: seconds until its translation appeared
        self.taken_back = 0  # guessed sentence ends dropped before speaking (sentence_guess.py)
        self.idle = threading.Event()
        self.idle.set()
        threading.Thread(target=self._work, daemon=True, name=f"lab-{oid}").start()

    def add(self, text, ready_at):
        self.idle.clear()
        self.pieces.put((text, ready_at))

    def _work(self):
        while True:
            text, ready_at = self.pieces.get()
            first, parts = None, []
            try:
                for part in self.translator.translate_stream(text):
                    first = first or time.time()
                    parts.append(part)
            except Exception as e:  # one option failing must not stop the others
                parts = [f"[שגיאה: {e}]"]
            check = getattr(text, "check", None)
            if check:  # as in speak.py: the voice waits for the recogniser's verdict
                if not check.wait(GUESS_WAIT_SEC):
                    getattr(self.translator, "forget", lambda t: None)(text)
                    self.taken_back += 1
                    self.run.emit({"type": "taken_back", "option": self.id, "source": str(text)})
                    if self.pieces.empty():
                        self.idle.set()
                    continue
                first = max(first or time.time(), check.decided_at or 0)
            self.run.piece(self, text, " ".join(parts).strip(), ready_at, first or time.time())
            if self.pieces.empty():
                self.idle.set()


class Run:
    """All options of one direction on one stream of audio frames."""

    def __init__(self, direction: str, emit, ref_words=None, only=None):
        self.emit = emit
        self.start = None  # set by the first audio frame: times are relative to it
        self.src_lang, self.tgt_lang = ("he", "en") if direction == "he" else ("en", "he")
        self.aligners = {}
        settings = load_settings()
        chosen = [o for o in options_for(direction) if only is None or o[0] in only]
        self.options, self.sources = [], {}
        for oid, source, translator, _, _ in chosen:
            option = Option(oid, self._translator(settings, translator), self)
            self.options.append(option)
            if ref_words is not None:
                from tools.measure_incoming import Aligner

                self.aligners[oid] = Aligner(ref_words)
            source, _, view = source.partition(":")  # "stream_v3:turn": same words, whole turns
            if source not in self.sources:
                self.sources[source] = self._source(settings, source, [])
            if view:
                self.sources[source][0].views[view].append(option)
            else:
                self.sources[source][1].append(option)

    def _translator(self, settings, kind):
        if kind == "google":
            return GoogleTranslator(self.src_lang, self.tgt_lang)
        model_dir = settings.he_en_model_dir if self.src_lang == "he" else settings.translation_model_dir
        translator = make_translator(settings, self.src_lang, self.tgt_lang, model_dir)
        return TurnTranslator(translator) if kind == "turn" else translator

    def _source(self, settings, kind, listeners):
        def on_partial(text):
            for o in listeners:
                self.emit({"type": "partial", "option": o.id, "text": text})

        def on_piece(text, ready_at):
            for o in listeners:
                o.add(text, ready_at)

        if kind == "phrase":
            src = PhraseSource(settings, self.src_lang, on_partial, on_piece)
        else:
            src = StreamSource(settings, self.src_lang, MODELS[kind], on_partial, on_piece)
        return src, listeners

    def push(self, frame):
        if self.start is None:
            self.start = time.time()
        for src, _ in self.sources.values():
            src.push(frame)

    def check_failures(self):
        for src, listeners in self.sources.values():
            if src.failed:
                for o in listeners:
                    self.emit({"type": "error", "option": o.id, "text": str(src.failed)[:200]})

    def piece(self, option, source_text, target_text, ready_at, first_at):
        delay = None
        aligner = self.aligners.get(option.id)
        if aligner:
            ends = aligner.spoken_ends(source_text, heard_by=ready_at - self.start)
            if ends:
                delay = first_at - (self.start + ends[-1])
                option.word_delays += [first_at - (self.start + e) for e in ends]
        row = {"type": "piece", "option": option.id, "source": source_text, "target": target_text,
               "at": round(first_at - self.start, 2), "delay": None if delay is None else round(delay, 2),
               "translate_sec": round(first_at - ready_at, 2)}
        option.results.append(row)
        self.emit(row)

    def finish(self, wait_sec: float = 10.0) -> list[dict]:
        """Wait for the last translations; return each option's summary."""
        for src, _ in self.sources.values():
            src.close()
        deadline = time.time() + wait_sec
        for o in self.options:
            o.idle.wait(max(0.0, deadline - time.time()))
        summaries = []
        for o in self.options:
            delays = [r["delay"] for r in o.results if r["delay"] is not None]
            words = o.word_delays
            s = {"type": "summary", "option": o.id, "pieces": len(o.results), "taken_back": o.taken_back,
                 "avg_word": round(sum(words) / len(words), 2) if words else None,
                 "median_piece": round(sorted(delays)[len(delays) // 2], 2) if delays else None,
                 "text": " ".join(r["target"] for r in o.results)}
            summaries.append(s)
            self.emit(s)
        return summaries
