"""Never leave the PC with a silent microphone.

While Live Translator runs, Windows' default mic is "CABLE Output", which
is silent when the app isn't feeding it. If the app ends abnormally (crash,
killed, PC shut down) it can't switch the mic back itself, so:

    python -m livetranslator.guard run      start the app; when it ends for
                                            ANY reason, restore mic + volumes,
                                            and restart it if it crashed
    python -m livetranslator.guard restore  just restore (e.g. at Windows
                                            sign-in), unless the app is running
"""
from __future__ import annotations

import subprocess
import sys

from .config import ROOT


def app_running() -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | "
         "? { $_.CommandLine -like '*-m livetranslator' -or $_.CommandLine -like '*-m livetranslator *' } | "
         "Measure-Object | % Count"],
        capture_output=True, text=True, creationflags=0x08000000,
    ).stdout.strip()
    return out not in ("", "0")


def restore() -> None:
    import soundcard as sc

    from .app import _set_default_mic
    from .narrate import restore_saved_volumes

    if "cable" in sc.default_microphone().name.lower():
        real = next((m.name for m in sc.all_microphones() if "cable" not in m.name.lower()), None)
        if real:
            _set_default_mic(real.split(" (")[0])
    restore_saved_volumes()


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "restore":
        if not app_running():
            restore()
        return
    run_with_restarts()


def run_with_restarts(max_restarts: int = 5, window_sec: float = 300) -> None:
    """Run the app; if it crashes (non-zero exit), clean up and start it again
    so the bubble and translation come back by themselves. A normal "Exit"
    (exit code 0) ends it for good. Gives up after max_restarts in window_sec,
    so a crash loop can't run forever."""
    import time

    crashes: list[float] = []
    while True:
        app = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "livetranslator"], cwd=ROOT)
        try:
            code = app.wait()
        finally:
            restore()
        if code == 0:
            return  # the user chose Exit
        now = time.time()
        crashes = [t for t in crashes if now - t < window_sec] + [now]
        if len(crashes) > max_restarts:
            return
        time.sleep(2)


if __name__ == "__main__":
    main()
