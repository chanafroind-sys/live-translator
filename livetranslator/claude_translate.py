"""Translation through Claude (needs internet + ANTHROPIC_API_KEY).

Claude sees the last few lines of the conversation, so it can repair speech
recognition mistakes ("זה דולק" -> "it's on", not "it's fucked") and keep
names and terms consistent. Any failure falls back to the local translator.

Speed (measured with Haiku 5.5, Hebrew phrase -> English):
  JSON-schema output, new connection          ~1.4 s
  plain text, thinking off, kept-alive conn.   ~0.8 s
and the reply is streamed, so the voice can start on the first clause.
Commentary can't reach the voice: generation stops at the first line break
(stop_sequences), and self-corrections always come after one.

Uses the HTTP API directly: Windows Smart App Control on this PC blocks an
unsigned DLL (`jiter`) inside the official `anthropic` Python SDK.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import threading
from collections import deque

from .hedge import first_to_answer

_NAMES = {"he": "Hebrew", "en": "English"}
# No first words after this long: ask again on another connection (hedge.py).
# Most translations start in 0.5-0.8 s (measured), so only slow ones repeat.
ASK_AGAIN_SEC = 0.8
MAX_SESSIONS = 4
_FILLER_MARK = "-"

SYSTEM = """You are a live simultaneous interpreter inside a video call.
You receive one phrase of {src} at a time. It comes from automatic speech \
recognition, so it can contain misheard words, missing punctuation, or a \
sentence cut in the middle.

{task} Use the earlier lines only as context to understand what was meant \
and to fix obvious recognition errors; translate only the new phrase. Keep \
names, numbers and technical terms exact. Speakers often mix English tech \
words into Hebrew, and the recognizer may spell them as Hebrew sound-alikes: \
"בקן"/"בקנד" = backend, "ריפקטור"/"דריף פקטור" = refactor, "רידיזיין" = \
redesign, "פרילנס" = freelance.

Your reply is spoken aloud to the other side the moment you write it. Reply \
with the translation only, on a single line: never a comment, a correction \
of yourself, an alternative, quotes, or a note about the input. If the \
phrase is an unfinished fragment, translate the fragment as is. Phrases are \
often cut mid-sentence: when the new phrase continues the last line, \
translate it so that it reads naturally right after your previous \
translation (same sentence, correct word order and agreement), without \
repeating what was already said. If it is \
only a filler sound (uh, um, אה, אממ) or unintelligible, reply with a single \
"-".{glossary}{target_rules}"""

TASK_TRANSLATE = """Translate it into natural, spoken {tgt}, the way a \
professional interpreter would say it out loud: short, clear, conversational."""

# "Polish" mode (its own hotkey): same meaning, better English.
TASK_POLISH = """Render it in fluent, natural, professional {tgt}, the way a \
skilled interpreter would phrase it for this speaker: correct grammar, a \
clear sentence structure and precise word choice, without false starts, \
repetitions or filler words. Keep exactly the speaker's meaning, facts, \
tone and first person. Never add information, claims, numbers, examples or \
opinions the speaker did not say, and do not make the speaker sound more \
experienced or certain than they sounded."""

# Hebrew subtitles: the listener is a woman, and the subtitle window can't
# mix right-to-left and left-to-right text in one line.
HE_TARGET_RULES = """

The Hebrew is read by {listener}. When the other side speaks to her, use \
{form} forms (e.g. {example}). Write English technical terms and names the way \
Israelis write them in Hebrew letters (e.g. דיפלוי, קוברנטיס, מיקרוסרוויסים, \
קוד ריוויו), never in Latin letters, because the subtitle line cannot mix \
directions.

The Hebrew is also read aloud to her while they keep talking, and Hebrew \
takes longer to say than English, so be as concise as a simultaneous \
interpreter: keep every piece of information, but drop filler and \
discourse words ("okay, so", "like", "you know", "I mean", "basically") \
and repetitions, and prefer the shorter natural phrasing."""

HALF_SENTENCE_REMINDER = ("\n\n(Translate only the words of the new phrase. If it is half a sentence, translate "
                          "just that half; never add, explain or complete anything.)")

_CLAUSE_END = re.compile(r"[,;:.!?]\s*$")
# Only an interpreter says these about its input.
_META = re.compile(
    r"\b(the (phrase|sentence|speaker|input|text) (is|says|means)|i think (you|this|it) mean|"
    r"note:|did you mean|recogni[sz]er|misheard|leaving it|unintelligible|inaudible|"
    # seen in her 8-minute recording, on garbled input:
    # 'Hmm, that's unclear. Possible reading: ...', '... no, translating: ...'
    # Not "could mean" or "unclear" alone: she says those ("if something is
    # unclear", "that could mean downtime").
    r"possible (reading|meaning|interpretation)|(that|this)(?:'s| is) unclear( here)?[.:]|"
    r"no, translating|here's the translation)",
    re.IGNORECASE,
)
# A speaker says these too ("let me explain", "I built a translation app"):
# commentary only when two come together ("Wait, let me correct that").
# Measured on 72 of her real phrases: one-word matches dropped 3 real sentences.
_META_WEAK = re.compile(r"\b(?:translation|translated|translate|let me|correct(?:ion)?|fragment|cut off)\b|\bwait,",
                        re.IGNORECASE)
# The speaker talked about translating: "translat..." in the output is hers.
_SAID_TRANSLATE = re.compile(r"תרג|translat", re.IGNORECASE)
_LATIN_WORD = re.compile(r"[A-Za-z][A-Za-z'-]*")
_HEBREW = re.compile(r"[֐-׿]")
_ASIDE = re.compile(r"[\n(\[]")


def split_aside(chunk: str) -> tuple[str, bool]:
    """(text before a line break / parenthesis / bracket, whether one was found)."""
    m = _ASIDE.search(chunk)
    return (chunk[: m.start()], True) if m else (chunk, False)


def _is_commentary(clause: str, source: str, target: str) -> bool:
    """Catch the interpreter talking *about* the phrase instead of translating.

    Seen live: "Outputs" -> 'Kubernetes-ו-NetExt? No, the phrase is: "Outputs"'.
    English target: meta phrases, or Hebrew letters (an English translation
    never has them; seen: 'Chani's sentence: "עודד משתפר" — here "עודד" is
    likely a misrecognition'). Hebrew target: English words that were not
    in what they said (names and terms they did say are fine).
    """
    if _META.search(clause):
        return True
    if target == "en" and _HEBREW.search(clause):
        return True
    weak = [m.group(0).lower() for m in _META_WEAK.finditer(clause)]
    if _SAID_TRANSLATE.search(source):
        weak = [w for w in weak if not w.startswith("translat")]
    if len(weak) >= 2:
        return True
    if target == "he":
        said = {w.lower() for w in _LATIN_WORD.findall(source)}
        extra = [w for w in _LATIN_WORD.findall(clause) if w.lower() not in said]
        return len(extra) >= 2
    return False


class ClaudeTranslator:
    def __init__(self, src: str, tgt: str, model: str, glossary: str, fallback, timeout: float = 8.0,
                 listener_gender: str = "female"):
        from . import net

        self.key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.model, self.fallback, self.timeout = model, fallback, timeout
        self.src, self.tgt = src, tgt
        extra = f"\n\nGlossary (always use these): {glossary}" if glossary.strip() else ""
        rules, self.reminder = "", ""
        if tgt == "he":
            female = listener_gender != "male"
            rules = HE_TARGET_RULES.format(
                listener="a woman" if female else "a man",
                form="feminine" if female else "masculine",
                example="ספרי לי, את" if female else "ספר לי, אתה",
            )
            # Repeated after each phrase, where a small fast model follows it
            # best; the address was still slipping ("קח את הזמן" to her).
            address = ('Speaking to her: feminine, e.g. "take your time" -> "קחי את הזמן".' if female
                       else 'Speaking to him: masculine, e.g. "take your time" -> "קח את הזמן".')
            self.reminder = ('\n\n(Hebrew letters only, also for names and terms. Example: "I worked on Java and '
                             'Hibernate at Matrix IT" -> "עבדתי על ג\'אווה והייברנייט במטריקס איי-טי". '
                             f"{address})")
        else:
            # Her voice: a half sentence got a made-up ending ("ממה שאני מדברת
            # ובאנגלית." -> "...which is why I'm speaking in Hebrew and this is
            # coming out in English"). Measured on her recording: with this
            # line it came out "Than what I'm speaking and in English".
            self.reminder = HALF_SENTENCE_REMINDER
        self.systems = {
            mode: SYSTEM.format(src=_NAMES[src], task=task.format(tgt=_NAMES[tgt]), glossary=extra, target_rules=rules)
            for mode, task in (("translate", TASK_TRANSLATE), ("polish", TASK_POLISH))
        }
        self.polish = False
        # [source, translation] of the last lines: with the translation in
        # view, a phrase that continues a cut sentence is translated as its
        # continuation instead of as a broken sentence of its own.
        self.history: deque[list[str]] = deque(maxlen=6)
        self.failures = 0
        self.retry_at = 0.0
        # Kept-alive connections of this direction (never shared with the
        # other one). Two, because a slow request is asked again on a second
        # connection (hedge.py); more open only if both are still busy.
        self.timeout = timeout
        self.sessions = [self._new_session() for _ in range(2)]
        self.sessions_lock = threading.Lock()

    def _new_session(self):
        from . import net

        session = net.Session("api.anthropic.com", self.timeout)
        session.keep_warm("/v1/models", {"x-api-key": self.key, "anthropic-version": "2026-10-21"})
        return session

    def _take_session(self):
        """A free kept-alive connection, already locked for this request."""
        with self.sessions_lock:
            for session in self.sessions:
                if session.lock.acquire(blocking=False):
                    return session
            if len(self.sessions) < MAX_SESSIONS:
                session = self._new_session()
                session.lock.acquire()
                self.sessions.append(session)
                return session
        session = self.sessions[0]
        session.lock.acquire()
        return session

    def translate(self, text: str) -> str:
        return " ".join(self.translate_stream(text)).strip()

    def translate_stream(self, text: str):
        """Yield the translation clause by clause as Claude writes it."""
        if not text:
            return
        context = "\n".join(f"{src}\n  = {tgt}" if tgt else src for src, tgt in self.history)
        line = [text, ""]
        self.history.append(line)
        attempt = lambda i: self._stream(text, context, fallback_ok=i == 0)  # noqa: E731
        for piece in first_to_answer(attempt, ASK_AGAIN_SEC):
            line[1] = f"{line[1]} {piece}".strip()
            yield piece

    def forget(self, text: str) -> None:
        """Drop the latest line if it is `text`: it was taken back before
        being spoken (sentence_guess.py), so it must not become context."""
        if self.history and self.history[-1][0] == text:
            self.history.pop()

    def _stream(self, text: str, context: str, fallback_ok: bool = True):
        """One request. The backup try (fallback_ok=False) never answers with
        the local translator: a fast local answer would beat a slow good one."""
        def fallback():
            return [self.fallback.translate(text)] if fallback_ok else []

        # After repeated errors (offline, blocked, bad key) stop waiting on
        # the network for a while, then try again.
        if self.failures >= 3:
            if time.time() < self.retry_at:
                yield from fallback()
                return
            self.failures = 2
        from . import net
        from .vocabulary import glossary
        from .background import background as speaker_background

        terms = glossary()
        about = speaker_background() if self.src == "he" else ""  # her own speech only
        prompt = (
            (f"About the speaker (never add anything from it to the translation):\n{about}\n"
             # Measured on her recording: the bare background fixed בקול->code
             # but Haiku still said "the equipment"; naming the pattern helps.
             "The recognizer often swaps similar-sounding Hebrew words (ציון/ציוד, בקוד/בקול, "
             "עדיין/עודד, שותלת/שוטרת, עבדתי/עבדת). When a word makes no sense here, translate the "
             "word she most likely said, given her world.\n\n" if about else "")
            + (f"Speaker's own terms (the recognizer may write them in Hebrew letters):\n{terms}\n\n" if terms else "")
            + (f"Earlier lines and how you translated them (context only):\n{context}\n\n" if context else "")
            + f"New phrase:\n{text}"
            + self.reminder
        )
        body = {
            "model": self.model,
            "max_tokens": 1024,
            "stream": True,
            "output_config": {"effort": "low"},
            "system": self.systems["polish" if self.polish else "translate"],
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"content-type": "application/json", "x-api-key": self.key, "anthropic-version": "2026-10-21"}
        if "haiku" in self.model:
            body["thinking"] = {"type": "disabled"}  # allowed on Haiku at low effort; fastest
        else:  # Opus/Sonnet: thinking can't be disabled; add the refusal fallback
            body["fallbacks"] = "default"
            headers["anthropic-beta"] = "server-side-fallback-2026-07-01"

        sent_any = False
        session = self._take_session()
        try:
            # _take_session() locked it for this request; released in finally
            r = session.request("/v1/messages", json.dumps(body).encode("utf-8"), headers)
            buf, refused = "", False
            for clause, done, refusal in _sse_clauses(r):
                refused = refused or refusal
                before, aside = split_aside(clause)
                if aside:
                    # Spoken translation never needs a second line or a
                    # parenthesis; what follows is the model's own note
                    # (seen live: "(the recognizer is cut off here...)").
                    # Stop reading here (the API rejects "\n" as a stop
                    # sequence) and drop the half-read connection.
                    buf += before
                    if buf.strip() or sent_any:
                        session.conn.close()
                        session.conn = None
                        break
                    continue  # leading blank line / aside: keep going
                buf += clause
                if done or (_CLAUSE_END.search(buf) and len(buf.split()) >= 3):
                    piece = buf.strip()
                    buf = ""
                    if piece and piece != _FILLER_MARK:
                        if _is_commentary(piece, text, self.tgt):
                            print(f"[claude] dropped commentary: {piece!r}", flush=True)
                            session.conn.close()
                            session.conn = None
                            buf = ""
                            break
                        sent_any = True
                        yield piece
            piece = buf.strip()
            if piece and piece != _FILLER_MARK:
                if _is_commentary(piece, text, self.tgt):
                    print(f"[claude] dropped commentary: {piece!r}", flush=True)
                else:
                    sent_any = True
                    yield piece
            self.failures = 0
            if refused and not sent_any:
                yield from fallback()
        except net.Blocked as e:
            net.report_blocked("Claude", e)
            self.failures, self.retry_at = 3, time.time() + 300
            if not sent_any:
                yield from fallback()
        except urllib.error.HTTPError as e:
            print(f"[claude] HTTP {e.code}: {e.msg}", flush=True)
            self.failures += 1 if e.code in (400, 401, 403, 404) else 0
            if not sent_any:
                yield from fallback()
        except Exception as e:  # offline, timeout
            print(f"[claude] {e}", flush=True)
            self.failures += 1
            self.retry_at = time.time() + 60
            if not sent_any:
                yield from fallback()
        finally:
            session.lock.release()

    def ask(self, system: str, prompt: str, max_tokens: int = 2048) -> str:
        """One whole answer on this direction's connections, returned at once.

        For text that is read, not spoken (turn_recap.py: a whole turn at
        once). Leaves the live translation's history alone. Returns "" on
        any failure; the caller decides on a fallback. Streamed even though
        it is returned whole: a long turn (~500 words) takes 8-30 s to
        write, and a plain request sent nothing back for longer than the
        connection's 8 s read timeout, so it failed (measured).
        """
        body = {
            "model": self.model,
            "max_tokens": max_tokens,
            "stream": True,
            "output_config": {"effort": "low"},
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        }
        headers = {"content-type": "application/json", "x-api-key": self.key, "anthropic-version": "2026-10-21"}
        if "haiku" in self.model:
            body["thinking"] = {"type": "disabled"}
        session = self._take_session()
        try:
            r = session.request("/v1/messages", json.dumps(body).encode("utf-8"), headers)
            return "".join(text for text, _done, _refused in _sse_clauses(r)).strip()
        except Exception as e:  # blocked, HTTP error, offline, timeout
            print(f"[claude] ask failed: {e}", flush=True)
            return ""
        finally:
            session.lock.release()


def _sse_clauses(response):
    """Yield (text_delta, done, refused) from an SSE Messages stream."""
    event = None
    while True:
        line = response.readline()
        if not line:
            yield "", True, False
            return
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("event:"):
            event = line[6:].strip()
        elif line.startswith("data:"):
            data = json.loads(line[5:])
            if event == "content_block_delta" and data.get("delta", {}).get("type") == "text_delta":
                yield data["delta"]["text"], False, False
            elif event == "message_delta":
                if data.get("delta", {}).get("stop_reason") == "refusal":
                    yield "", False, True
            elif event == "message_stop":
                yield "", True, False
                return
            elif event == "error":
                raise RuntimeError(data.get("error", {}).get("message", "stream error"))
