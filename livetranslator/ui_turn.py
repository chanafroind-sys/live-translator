"""The subtitle window's "read it clearly" panel (turn_recap.py feeds it).

Under the live Hebrew lines:
    their English, live, as they say it (last few lines only)
    "תרגום מלא: ..." the whole turn in Hebrew once they stopped talking

The Hebrew stays until the next one arrives; when they start a new turn it
turns grey, so it is clear it belongs to what they said before.

Entry point: TurnPanel(parent, settings, wrap); .caption(en) / .turn(en, he)
from ui.py's event loop; .clear(). Each returns nothing: ui.py refits the
window afterwards.
"""
from __future__ import annotations

import tkinter as tk

BG = "#111418"
MUTED = "#8A94A3"
CAPTION = "#C9D1DB"
FULL = "#9FE0B0"
CAPTION_CHARS = 260  # about three lines at the default size


def tail(text: str, limit: int = CAPTION_CHARS) -> str:
    """The end of a long text, cut at a word, with "…" in front."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[-limit:]
    space = cut.find(" ")
    return "…" + (cut[space + 1:] if 0 <= space < 40 else cut)


class TurnPanel:
    def __init__(self, parent, settings, wrap: int):
        self.s = settings
        self.frame = tk.Frame(parent, bg=BG)
        size = max(11, int(settings.font_size * 0.55))
        self.english = tk.Label(self.frame, text="", bg=BG, fg=CAPTION, font=("Segoe UI", size),
                                justify="left", anchor="w", wraplength=wrap)
        self.hebrew = tk.Label(self.frame, text="", bg=BG, fg=FULL, font=("Segoe UI", max(12, int(settings.font_size * 0.65))),
                               justify="right", anchor="e", wraplength=wrap)
        self.turn_shown = False  # the English on screen is the turn the Hebrew translates

    def caption(self, english: str) -> None:
        if not english:
            return
        if self.turn_shown:  # a new turn started: the Hebrew is about the last one
            self.hebrew.configure(fg=MUTED)
            self.turn_shown = False
        self._show(self.english, tail(english))

    def turn(self, english: str, hebrew: str) -> None:
        self._show(self.english, tail(english))
        # RLM marks: Tk draws left-to-right; they keep edge punctuation on the Hebrew side.
        self._show(self.hebrew, f"‏תרגום מלא: {hebrew}‏", fg=FULL)
        self.turn_shown = True

    def clear(self) -> None:
        for label in (self.english, self.hebrew):
            label.configure(text="")
            label.pack_forget()
        self.turn_shown = False

    def _show(self, label, text: str, fg: str | None = None) -> None:
        label.configure(text=text, **({"fg": fg} if fg else {}))
        if not label.winfo_manager():
            label.pack(fill="x", anchor="e" if label is self.hebrew else "w", pady=(2, 0))
            if label is self.english and self.hebrew.winfo_manager():  # English above the Hebrew
                self.english.pack_configure(before=self.hebrew)
