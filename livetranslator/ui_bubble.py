"""Floating bubble: one round button, always on top, with every switch.

Click the bubble to open a small panel listing each feature with its
current state ("פועל" / "כבוי"); click a row to switch it. Below the rows,
two volume sliders (ui_volume.py): the English under the Hebrew, and the
Hebrew itself. Drag the bubble
anywhere (any monitor); its position is remembered. "הסתר כפתור" hides it,
and the tray menu (or Ctrl+Alt+B) brings it back.

It sends the same events as the hotkeys and tray menu (SubtitleWindow.post),
so there is one source of truth for every switch.

Entry point: Bubble(ui, settings), created by app.run_live().
"""
from __future__ import annotations

import tkinter as tk

from .ui_volume import volume_sliders

SIZE = 54
KEY = "#010203"  # transparent colour around the circle
GREEN, BLUE, GREY = "#3DDC84", "#4A90E2", "#6B7280"
PANEL_BG, FG, MUTED = "#111418", "#F5F7FA", "#8A94A3"

# (event, Hebrew label, state key, hotkey setting)
ITEMS = [
    ("speak_toggle", "תרגום הדיבור שלי לאנגלית", "speak", "speak_hotkey"),
    ("turbo_toggle", "טורבו: מהיר יותר, פחות מדויק", "turbo", "turbo_hotkey"),
    ("polish_toggle", "ניסוח משופר", "polish", "polish_hotkey"),
    ("window_toggle", "כתוביות של מה שהם אומרים", "visible", "window_hotkey"),
    ("narrate_toggle", "הקראה בעברית", "narrate", "narrate_hotkey"),
    ("explain_toggle", "הסברים למונחים קשים", "explain", "explain_hotkey"),
    ("voice_toggle", "קול מהיר (פחות טבעי)", "fast_voice", None),
]


def bubble_color(state: dict) -> str:
    """Green = your speech is being translated; blue = something else is on."""
    if state.get("speak"):
        return GREEN
    if any(state.get(k) for k in ("visible", "narrate", "explain")):
        return BLUE
    return GREY


def rows(state: dict, settings) -> list[tuple[str, str, bool, str]]:
    """(event, label, is_on, hotkey text) for each panel row."""
    out = []
    for event, label, key, hk in ITEMS:
        hotkey = getattr(settings, hk, "") if hk else ""
        out.append((event, label, bool(state.get(key)), hotkey.replace("+", " + ").title() if hotkey else ""))
    return out


def place_on_screen(x: int, y: int, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Saved position, pulled back inside the screen (a monitor may have been
    unplugged or the resolution changed). No saved position: right edge."""
    if x < 0 or y < 0:
        return screen_w - SIZE - 24, int(screen_h * 0.62)
    return min(x, screen_w - SIZE - 4), min(y, screen_h - SIZE - 4)


def _rtl(text: str) -> str:
    return f"‏{text}‏"


class Bubble:
    def __init__(self, ui, settings):
        self.ui, self.s = ui, settings
        self.win = tk.Toplevel(ui.root)
        self.win.overrideredirect(True)
        self.win.attributes("-topmost", True)
        self.win.configure(bg=KEY)
        self.win.attributes("-transparentcolor", KEY)
        x, y = place_on_screen(settings.bubble_x, settings.bubble_y,
                               ui.root.winfo_vrootwidth() or ui.root.winfo_screenwidth(),
                               ui.root.winfo_vrootheight() or ui.root.winfo_screenheight())
        self.win.geometry(f"{SIZE}x{SIZE}+{x}+{y}")
        self.canvas = tk.Canvas(self.win, width=SIZE, height=SIZE, bg=KEY, highlightthickness=0, cursor="hand2")
        self.canvas.pack()
        self.circle = self.canvas.create_oval(3, 3, SIZE - 3, SIZE - 3, fill=GREY, outline="#FFFFFF", width=2)
        self.canvas.create_text(SIZE // 2, SIZE // 2, text="文A", fill="#FFFFFF", font=("Segoe UI", 13, "bold"))
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._drag)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.panel = None
        self.visible = settings.bubble_visible
        if not self.visible:
            self.win.withdraw()
        self._refresh()

    # ---- show / hide ----------------------------------------------------
    def toggle_visible(self) -> None:
        self.visible = not self.visible
        if self.visible:
            self.win.deiconify()
            self.win.attributes("-topmost", True)
        else:
            self._close_panel()
            self.win.withdraw()
        from .config import save_setting

        save_setting("bubble_visible", self.visible)

    # ---- click vs drag --------------------------------------------------
    def _press(self, e) -> None:
        self._start = (e.x_root, e.y_root)
        self._offset = (e.x_root - self.win.winfo_x(), e.y_root - self.win.winfo_y())
        self._moved = False

    def _drag(self, e) -> None:
        if abs(e.x_root - self._start[0]) + abs(e.y_root - self._start[1]) > 4:
            self._moved = True
            self._close_panel()
            self.win.geometry(f"+{e.x_root - self._offset[0]}+{e.y_root - self._offset[1]}")

    def _release(self, _e) -> None:
        if self._moved:
            from .config import save_setting

            save_setting("bubble_x", self.win.winfo_x())
            save_setting("bubble_y", self.win.winfo_y())
        elif self.panel:
            self._close_panel()
        else:
            self._open_panel()

    # ---- panel ----------------------------------------------------------
    def _open_panel(self) -> None:
        self.panel = tk.Toplevel(self.ui.root)
        self.panel.overrideredirect(True)
        self.panel.attributes("-topmost", True)
        self.panel.configure(bg=PANEL_BG, highlightbackground="#2A2F37", highlightthickness=1)
        self._fill_panel()
        self._place_panel()

    def _fill_panel(self) -> None:
        for child in self.panel.winfo_children():
            child.destroy()
        state = self.ui.state()
        for event, label, on, hotkey in rows(state, self.s):
            row = tk.Frame(self.panel, bg=PANEL_BG, cursor="hand2")
            row.pack(fill="x", padx=10, pady=3)
            pill = tk.Label(row, text=_rtl("פועל" if on else "כבוי"), width=5, bg=GREEN if on else "#374151",
                            fg="#0B0F14" if on else FG, font=("Segoe UI", 9, "bold"))
            pill.pack(side="left")
            name = tk.Label(row, text=_rtl(label), bg=PANEL_BG, fg=FG, font=("Segoe UI", 11), anchor="e")
            name.pack(side="right")
            keys = tk.Label(row, text=hotkey, bg=PANEL_BG, fg=MUTED, font=("Segoe UI", 8))
            keys.pack(side="right", padx=(0, 8))
            for w in (row, pill, name, keys):
                w.bind("<Button-1>", lambda _e, ev=event: self._click(ev))
        volume_sliders(self.panel, self.ui, self.s)
        bottom = tk.Frame(self.panel, bg=PANEL_BG)
        bottom.pack(fill="x", padx=10, pady=(6, 8))
        for text, cmd in ((_rtl("יציאה מהתוכנה"), lambda: self.ui.post("quit")),
                          (_rtl("הסתר כפתור"), self.toggle_visible),
                          (_rtl("סגור"), self._close_panel)):
            b = tk.Label(bottom, text=text, bg="#1F2937", fg=MUTED, font=("Segoe UI", 9), padx=8, pady=2, cursor="hand2")
            b.pack(side="right", padx=(6, 0))
            b.bind("<Button-1>", lambda _e, c=cmd: c())

    def _place_panel(self) -> None:
        self.panel.update_idletasks()
        w, h = self.panel.winfo_reqwidth(), self.panel.winfo_reqheight()
        bx, by = self.win.winfo_x(), self.win.winfo_y()
        sw, sh = self.ui.root.winfo_screenwidth(), self.ui.root.winfo_screenheight()
        x = bx - w - 8 if bx - w - 8 > 0 else bx + SIZE + 8  # beside the bubble, inside the screen
        y = min(max(0, by + SIZE - h), sh - h - 8)
        self.panel.geometry(f"+{max(0, min(x, sw - w))}+{y}")

    def _click(self, event: str) -> None:
        self.ui.post(event)
        # Switches apply on the UI thread's next poll; redraw shortly after.
        self.ui.root.after(250, lambda: self.panel and self._fill_panel())

    def _close_panel(self) -> None:
        if self.panel:
            self.panel.destroy()
            self.panel = None

    # ---- live state -----------------------------------------------------
    def _refresh(self) -> None:
        self.canvas.itemconfigure(self.circle, fill=bubble_color(self.ui.state()))
        self._ticks = getattr(self, "_ticks", 0) + 1
        if self.visible and self._ticks % 5 == 0:
            # Other "always on top" windows can cover the bubble; put it
            # back in front every ~2 s (seen live: the bubble "vanished").
            self.win.attributes("-topmost", True)
            self.win.lift()
            if self.panel:
                self.panel.lift()
        self.ui.root.after(400, self._refresh)
