"""What differs between Linux, Windows and macOS, kept in one place."""
from __future__ import annotations

import ctypes
import logging
import sys
import threading
from contextlib import contextmanager

log = logging.getLogger(__name__)
SYSTEM = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")


def for_this_system(setting):
    """A setting may be one value, or one for each system: {linux = "DP-0", windows = 2}."""
    return setting.get(SYSTEM, "") if isinstance(setting, dict) else setting


def plain_output():
    """Let any character be printed: a Windows console may only know a few hundred."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


# ---- Monitors ---------------------------------------------------------------

def pick_monitor(monitors: list, wanted: str | int):
    """The monitor with this name or number (from 1), else the primary one."""
    def name(m):
        return str(m.name or "").lstrip("\\.").lower()  # Windows says \\.\DISPLAY1

    primary = next((m for m in monitors if m.is_primary), monitors[0])
    if wanted in ("", None):
        return primary
    if (found := next((m for m in monitors if name(m) == str(wanted).lstrip("\\.").lower()), None)) is not None:
        return found
    if str(wanted).isdigit() and 1 <= int(wanted) <= len(monitors):
        return monitors[int(wanted) - 1]
    log.warning("Monitor %s isn't connected; using the primary one. There's: %s.", wanted,
                ", ".join(f"{i} ({m.name})" for i, m in enumerate(monitors, 1)))
    return primary


def window_size(size, monitor, scale: float = 1.0) -> tuple[int, int]:
    """The size asked for, scaled as the monitor is and shrunk if it doesn't fit."""
    w, h = size[0] * scale, size[1] * scale
    shrink = min(1.0, 0.9 * monitor.width / w, 0.9 * monitor.height / h)
    return int(w * shrink), int(h * shrink)


def monitor_scale(monitor) -> float:
    """Windows sizes are in raw pixels, so a window has to grow with the display's
    scaling. macOS does that itself, and on Linux sizes are left as they are."""
    if SYSTEM != "windows":
        return 1.0
    import pyglet
    screens = pyglet.display.get_display().get_screens()
    return next((s.get_scale() for s in screens if (s.x, s.y) == (monitor.x, monitor.y)), 1.0)


# ---- Time limits --------------------------------------------------------------

@contextmanager
def time_limit(seconds: float):
    """Raise TimeoutError in a calculation that takes too long.

    Unix has an alarm signal for this, but Windows doesn't. Raising the error
    from a second thread works everywhere, and in any thread.
    """
    caller = ctypes.c_ulong(threading.get_ident())
    interrupt = ctypes.pythonapi.PyThreadState_SetAsyncExc
    lock, over, rung = threading.Lock(), False, False

    def ring():
        nonlocal rung
        with lock:
            if not over:
                rung = True
                interrupt(caller, ctypes.py_object(TimeoutError))

    timer = threading.Timer(seconds, ring)
    timer.daemon = True
    timer.start()
    try:
        yield
    finally:
        try:
            with lock:
                over = True
            if rung:
                interrupt(caller, None)  # finished just as time ran out: take it back
        except TimeoutError:
            pass  # it arrived first; it only ever comes once
        timer.cancel()
