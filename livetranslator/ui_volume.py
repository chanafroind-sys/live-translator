"""Volume sliders for the bubble's panel: how loud the English is under the
Hebrew, and how loud the Hebrew itself is.

A slider is a small canvas: a rounded track, a coloured fill and a round
knob, with the label and the percentage above it. Dragging changes the
volume live (on_change); letting go saves it to config.json (on_commit), so
the disk is written once per drag, not on every pixel.

Entry points: Slider (one widget), volume_sliders(panel, ui, settings),
called by ui_bubble.Bubble._fill_panel().
"""
from __future__ import annotations

import tkinter as tk

STEP = 0.05
WIDTH, HEIGHT, PAD = 250, 22, 10
TRACK, FILL, KNOB = "#2A2F37", "#4A90E2", "#FFFFFF"
PANEL_BG, FG, MUTED = "#111418", "#F5F7FA", "#8A94A3"


def snap(fraction: float) -> float:
    """Clamp to 0..1 and round to the nearest 5%, so values stay tidy."""
    return round(round(max(0.0, min(1.0, fraction)) / STEP) * STEP, 2)


def x_to_value(x: float) -> float:
    return snap((x - PAD) / (WIDTH - 2 * PAD))


def percent(value: float) -> str:
    return f"{round(value * 100)}%"


class Slider(tk.Frame):
    def __init__(self, parent, label: str, value: float, on_change, on_commit):
        super().__init__(parent, bg=PANEL_BG)
        self.value = snap(value)
        self.on_change, self.on_commit = on_change, on_commit
        top = tk.Frame(self, bg=PANEL_BG)
        top.pack(fill="x")
        tk.Label(top, text=f"‏{label}‏", bg=PANEL_BG, fg=FG, font=("Segoe UI", 10)).pack(side="right")
        self.shown = tk.Label(top, text=percent(self.value), bg=PANEL_BG, fg=FILL, font=("Segoe UI", 10, "bold"))
        self.shown.pack(side="left")
        self.canvas = tk.Canvas(self, width=WIDTH, height=HEIGHT, bg=PANEL_BG, highlightthickness=0, cursor="hand2")
        self.canvas.pack(pady=(2, 0))
        mid = HEIGHT // 2
        self.canvas.create_line(PAD, mid, WIDTH - PAD, mid, fill=TRACK, width=6, capstyle="round")
        self.fill = self.canvas.create_line(PAD, mid, PAD, mid, fill=FILL, width=6, capstyle="round")
        self.knob = self.canvas.create_oval(0, 0, 0, 0, fill=KNOB, outline=FILL, width=2)
        self.canvas.bind("<ButtonPress-1>", self._move)
        self.canvas.bind("<B1-Motion>", self._move)
        self.canvas.bind("<ButtonRelease-1>", lambda _e: self.on_commit(self.value))
        self._draw()

    def _draw(self) -> None:
        x = PAD + self.value * (WIDTH - 2 * PAD)
        mid, r = HEIGHT // 2, 8
        self.canvas.coords(self.fill, PAD, mid, x, mid)
        self.canvas.coords(self.knob, x - r, mid - r, x + r, mid + r)
        self.shown.configure(text=percent(self.value))

    def _move(self, e) -> None:
        value = x_to_value(e.x)
        if value != self.value:
            self.value = value
            self._draw()
            self.on_change(value)


def volume_sliders(panel, ui, settings) -> None:
    """The two volume sliders, packed into the bubble's panel."""
    from .config import save_setting

    def english(v):
        narrator = getattr(ui, "narrator", None)
        if narrator:
            narrator.ducker.set_level(v)  # re-lowers Zoom/Chrome right away
        settings.duck_volume = v

    def hebrew(v):
        narrator = getattr(ui, "narrator", None)
        if narrator:
            narrator.s.narration_volume = v  # used for the next audio chunk
        settings.narration_volume = v

    box = tk.Frame(panel, bg=PANEL_BG)
    box.pack(fill="x", padx=10, pady=(8, 0))
    tk.Frame(box, bg="#2A2F37", height=1).pack(fill="x", pady=(0, 6))
    for label, value, change, name in (
        ("האנגלית ברקע (בזמן הקראה)", settings.duck_volume, english, "duck_volume"),
        ("התרגום בעברית", settings.narration_volume, hebrew, "narration_volume"),
    ):
        Slider(box, label, value, change, lambda v, n=name: save_setting(n, v)).pack(fill="x", pady=3)
