"""Settings. Defaults live here; override any of them in `config.json`."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
CONFIG_FILE = ROOT / "config.json"


@dataclass
class Settings:
    # "local" = everything on this PC (offline, free, slower).
    # "azure" = Azure AI Speech (internet, ~1-2 s delay, free tier 5 h/month).
    engine: str = "local"
    # Prefer environment variables AZURE_SPEECH_KEY / AZURE_SPEECH_REGION.
    # If you put them here, keep them in config.json only (git ignores it).
    azure_key: str = ""
    azure_region: str = ""
    # Very natural female voice; also try en-US-JennyNeural, en-US-AriaNeural.
    azure_voice: str = "en-US-AvaMultilingualNeural"

    # Translate with Claude when ANTHROPIC_API_KEY is set (internet). Much
    # better than the local model and fixes speech-recognition slips; falls
    # back to local automatically when offline.
    # Recognise your Hebrew in the cloud (Groq) when GROQ_API_KEY is set:
    # ~0.5 s instead of ~5 s, and better Hebrew. Falls back to local.
    cloud_asr: bool = True
    groq_model: str = "whisper-large-v3"
    # Its free quota is 20 requests a minute; past that, this model (own quota).
    groq_backup_model: str = "whisper-large-v3-turbo"
    claude_translation: bool = True
    # So Hebrew subtitles address you correctly ("ספרי לי" vs "ספר לי").
    my_gender: str = "female"
    # Offline translator: "nllb" (much better, 620 MB) or "argos" (130 MB).
    local_translator: str = "nllb"
    # Haiku: chosen by the user for speed on short live phrases.
    claude_model: str = "claude-haiku-5-5"
    # Names/terms to always translate the same way, e.g. "Deel = Deel; מוצר = product".
    glossary: str = ""

    # Speech recognition (faster-whisper). "base.en" is fast and light;
    # "small.en" is more accurate on accents/noise but ~5x slower.
    whisper_model: str = "base.en"
    cpu_threads: int = 4

    # English -> Hebrew translation model (Argos / CTranslate2 format).
    translation_model_dir: str = str(MODELS_DIR / "en_he" / "translate-en_he-1_5")

    # Segmenting speech: a phrase ends after this much silence...
    silence_end_sec: float = 0.4
    # ...or is cut at this length so subtitles never lag too far behind.
    max_phrase_sec: float = 6.0
    # Loudness (RMS, 0..1) above which audio counts as speech.
    speech_threshold: float = 0.006

    # Subtitle window
    font_size: int = 24
    show_original: bool = True
    window_opacity: float = 0.88
    history_lines: int = 2

    # Global on/off hotkey (needs the `keyboard` package).
    hotkey: str = "ctrl+alt+t"
    # Hebrew narration of what they say (Ctrl+Alt+H or the tray menu).
    narrate_on_at_start: bool = False
    narrate_hotkey: str = "ctrl+alt+h"
    # Short Hebrew explanations of hard terms they used, after the
    # translation (Ctrl+Alt+E). Tailored by about_me.txt. Needs Claude.
    explain_hotkey: str = "ctrl+alt+e"
    explain_on_at_start: bool = False
    hebrew_voice: str = "he_IL-saspeech-medium"
    # While narrating, other apps (Zoom, browser) play at this share of their volume.
    duck_volume: float = 0.25  # soft: still hear his voice and tone
    narration_volume: float = 1.0
    # Show / hide the subtitles window. While hidden, subtitles are paused
    # (nothing is transcribed) and the app lives as an icon by the clock.
    window_hotkey: str = "ctrl+alt+s"
    start_hidden: bool = True

    # Floating bubble with every switch (ui_bubble.py). Position is
    # remembered; -1 = default place on the right edge.
    bubble_visible: bool = True
    bubble_x: int = -1
    bubble_y: int = -1
    bubble_hotkey: str = "ctrl+alt+b"

    # ---- Their English -> your Hebrew, streamed (incoming_stream.py) ----
    # With ELEVENLABS_API_KEY (needs the "Speech to Text" permission) their
    # words arrive while they speak and each clause is translated at once,
    # instead of waiting for a pause. Off or unavailable: the phrase path.
    stream_asr: bool = True
    # scribe_v3_live sends the words every 0.2-0.4 s (scribe_v2_realtime: once
    # a second, measured), so a finished clause is known ~1 s sooner. Same price.
    # Both directions use it: your Hebrew too (first word 0.9 s vs 2.2 s).
    stream_model: str = "scribe_v3_live"
    # A clause goes to translation once it has this many words...
    stream_min_words: int = 4
    # ...once the recognizer has written this many words after it (it no
    # longer rewrites the clause). With v3's fast updates, 1 word ~0.3 s.
    stream_lookahead: int = 1
    # ...and the end of what they said is final after this much silence.
    # Not shorter: at 0.3 s it closed mid-sentence ("small changes, | good
    # tests") and the word on the boundary was lost. Sentences ending in
    # "." / "?" go out at once anyway, without waiting for this.
    stream_silence_sec: float = 0.5
    # Read it clearly afterwards (turn_recap.py): their English as live
    # captions, and once they stop talking for turn_end_sec, their whole
    # turn translated at once with context, shown under the live lines.
    turn_recap: bool = True
    turn_end_sec: float = 1.5

    # ---- Speaking direction: your Hebrew -> English voice --------------
    # Hebrew needs the "small" model; "base" garbles Hebrew.
    speak_whisper_model: str = "small"
    he_en_model_dir: str = str(MODELS_DIR / "he_en" / "translate-he_en-1_5")
    # English voice. "kokoro" sounds most natural; "piper" is lighter/faster.
    # Measured end to end through the cable with Groq + Haiku:
    # piper ~1.5 s after you stop talking, kokoro ~5 s (more natural).
    # Switch any time from the tray menu ("קול מהיר").
    tts_engine: str = "piper"
    # Cloud voice (ElevenLabs) for both directions when ELEVENLABS_API_KEY is
    # set: natural and ~0.2 s to first audio. The local voice above is the
    # automatic fallback. Voices: Sarah (EN, mature/confident), Matilda (HE).
    cloud_voice: bool = True
    eleven_model: str = "eleven_v4_turbo"
    eleven_voice_en: str = "EXAVITQu4vr4xnSDxMaL"
    eleven_voice_he: str = "XrExE9yKIg1WjnnlVkGX"
    # Kokoro female voices: af_heart (default), af_bella, af_sarah, af_nicole,
    # bf_emma (British). Samples: samples/voice_kokoro_*.wav
    kokoro_voice: str = "af_heart"
    kokoro_speed: float = 1.0
    # Piper voice name; files live in models/piper/.
    piper_voice: str = "en_US-hfc_female-medium"
    # Where the English voice goes. Install VB-CABLE and keep "CABLE Input";
    # then pick "CABLE Output" as the microphone in Zoom/Meet/etc.
    # If not found, falls back to your speakers (handy for testing).
    speak_output_device: str = "CABLE Input"
    # Your real microphone ("" = Windows default, skipping virtual cables).
    mic_device: str = ""
    # How loud your own Hebrew voice is under the translation (0 = silent).
    # When translation is off, your voice passes through at full volume.
    # 0 = while translating, they hear only the English (your Hebrew is muted).
    original_voice_gain: float = 0.0
    mic_speech_threshold: float = 0.012
    # Your speech is translated clause by clause (clause_cut.py): once a phrase
    # is this long, it ends at the next comma-sized pause. Real speech dips
    # ~0.15 s between words: 1.2 s / 0.15 s cut after every word or two and
    # Whisper misheard the fragments, so: half a sentence, a real pause.
    speak_clause_sec: float = 2.5
    speak_clause_pause_sec: float = 0.3
    # ...and is cut here even without a pause (subtitles use max_phrase_sec).
    speak_max_phrase_sec: float = 4.0
    # Better: stream your voice to ElevenLabs (speak_stream.py, needs the
    # "Speech to Text" permission) and cut by meaning: a clause goes to
    # translation after a comma once it has min_words words and the
    # recognizer wrote `lookahead` more after it. The stream ends a segment
    # only after a long pause (shorter cut context and broke words). Falls
    # back to the clause cut above when unavailable.
    speak_stream_asr: bool = True
    speak_stream_min_words: int = 4
    speak_stream_lookahead: int = 1
    speak_stream_commit_sec: float = 0.6
    speak_on_at_start: bool = False
    # While the app runs, make "CABLE Output" the Windows default mic so every
    # app gets it automatically; put your previous mic back on exit.
    auto_default_mic: bool = True
    speak_hotkey: str = "ctrl+alt+y"
    # "Polish" mode for your speech: same meaning, cleaner English (no
    # false starts, fillers, repetitions). Needs Claude. Ctrl+Alt+P.
    polish_hotkey: str = "ctrl+alt+p"
    polish_on_at_start: bool = False
    # "Turbo" for your speech: Whisper translates while it listens (one cloud
    # call, no Claude step) and a phrase ends after a shorter pause. Measured
    # ~0.8 s faster per phrase, noticeably less accurate. Needs Groq.
    turbo_hotkey: str = "ctrl+alt+f"
    turbo_on_at_start: bool = False
    turbo_silence_sec: float = 0.3


def load_settings() -> Settings:
    s = Settings()
    if CONFIG_FILE.exists():
        # utf-8-sig: Notepad/PowerShell often save JSON with a BOM.
        data = json.loads(CONFIG_FILE.read_text(encoding="utf-8-sig"))
        names = {f.name for f in fields(Settings)}
        for k, v in data.items():
            if k in names:
                setattr(s, k, v)
    return s


def write_example_config(path: Path) -> None:
    path.write_text(json.dumps(asdict(Settings()), indent=2, ensure_ascii=False), encoding="utf-8")


def save_setting(name: str, value) -> None:
    """Change one value in config.json, keeping everything else."""
    data = json.loads(CONFIG_FILE.read_text(encoding="utf-8-sig")) if CONFIG_FILE.exists() else {}
    data[name] = value
    CONFIG_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
