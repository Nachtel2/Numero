"""Things that differ between Linux, Windows and macOS. The parts of other systems
that can be imitated here are."""
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace as Thing

import pytest

from mathaide import system
from mathaide.__main__ import load_settings
from mathaide.stage import StageWindow
from mathaide.voice.audio import find_device

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
from build_playground import ROOT, build  # noqa: E402


def monitor(name, x=0, width=1920, height=1080, primary=False):
    return Thing(name=name, x=x, y=0, width=width, height=height, is_primary=primary)


LINUX = [monitor("DP-0", primary=True), monitor("DP-2", 1920)]
WINDOWS = [monitor(r"\\.\DISPLAY2", 1920), monitor(r"\\.\DISPLAY1", primary=True)]
MAC = [monitor("Built-in Retina Display", width=1440, height=900, primary=True), monitor("DELL U2720Q", 1440)]


@pytest.mark.parametrize("monitors, wanted, found", [
    (LINUX, "DP-0", 0), (LINUX, "DP-2", 1), (LINUX, 2, 1), (LINUX, "", 0), (LINUX, "HDMI-0", 0), (LINUX, 7, 0),
    (WINDOWS, r"\\.\DISPLAY2", 0), (WINDOWS, "display2", 0), (WINDOWS, "", 1), (WINDOWS, "DP-0", 1), (MAC, "dell u2720q", 1), (MAC, "2", 1), ([monitor(None)], "DP-0", 0),
])
def test_picking_a_monitor(monitors, wanted, found):
    assert system.pick_monitor(monitors, wanted) is monitors[found]


def test_window_fits_the_monitor():
    assert system.window_size((1600, 900), LINUX[0]) == (1600, 900)
    w, h = system.window_size((1600, 900), MAC[0])
    assert w <= 1296 and h <= 810 and w / h == pytest.approx(16 / 9, abs=0.01)
    assert system.window_size((1600, 900), monitor("4K", width=3840, height=2160), 2.0) == (3200, 1800)


def test_one_setting_or_one_for_each_system(monkeypatch):
    for name, value in (("linux", "DP-0"), ("windows", ""), ("macos", "")):
        monkeypatch.setattr(system, "SYSTEM", name)
        assert system.for_this_system(load_settings()["monitor"]) == value
        assert system.for_this_system("DP-2") == "DP-2"


@pytest.mark.parametrize("pixels", [1, 2], ids=["ordinary screen", "Retina screen"])
def test_mouse_position_and_movement(pixels):
    """On Retina, the mouse is in pixels but its movement in points, half as many."""
    seen = []
    window = StageWindow.__new__(StageWindow)
    window.__dict__.update(mouse_at=None, _width=1600, _height=900, _window=Thing(get_size=lambda: (1600 * pixels, 900 * pixels)), _has_undrawn_event=False,
                           scene=Thing(on_mouse_press=lambda p, *_: seen.append(p), on_mouse_drag=lambda p, d, *_: seen.append((p, d))))
    for name in ("on_mouse_press", "on_mouse_drag"):  # what moderngl_window itself does with them needs a real window
        assert hasattr(StageWindow, name)
    window._handle_modifiers = window._handle_mouse_button_state_change = lambda *_: None
    window._mouse_press_event_func = window._mouse_drag_event_func = lambda *_: None
    window.on_mouse_press(800 * pixels, 450 * pixels, 1, 0)
    assert seen[0] == pytest.approx([0, 0, 0])
    window.on_mouse_drag(900 * pixels, 450 * pixels, 100, 0, 1, 0)
    (point, moved) = seen[1]
    assert point == pytest.approx([100 * 14.2222 / 1600, 0, 0], abs=1e-3) and moved == pytest.approx(point)


def test_choosing_a_microphone():
    def device(name, hostapi, inputs=1):
        return {"name": name, "hostapi": hostapi, "max_input_channels": inputs}
    windows = [device("Speakers (USB Audio)", 0, 0), device("Microphone (USB Audio)", 2), device("Microphone (USB Audio)", 0), device("Line In", 0)]
    assert find_device("", windows) is None and find_device(None, windows) is None
    assert find_device("usb audio", windows, usual=0) == 2 and find_device("usb audio", windows, usual=2) == 1
    with pytest.raises(RuntimeError, match="no microphone"):
        find_device("headset", windows)


# ---- Time limits ------------------------------------------------------------

def forever():
    while True:
        sum(range(100))


def test_slow_work_is_stopped():
    began = time.perf_counter()
    with pytest.raises(TimeoutError):
        with system.time_limit(0.1):
            forever()
    assert time.perf_counter() - began < 1


def test_quick_work_is_left_alone():
    with system.time_limit(0.05):
        pass
    time.sleep(0.12)


def test_time_limit_works_in_another_thread():
    stopped = []

    def work():
        try:
            with system.time_limit(0.05):
                forever()
        except TimeoutError:
            stopped.append(True)
    thread = threading.Thread(target=work)
    thread.start()
    thread.join(3)
    assert stopped


def test_finishing_as_time_runs_out_leaves_nothing_behind():
    """Whichever wins the race, the error must not turn up later."""
    for i in range(300):
        end = time.perf_counter() + 0.002
        try:
            with system.time_limit(0.002):
                while time.perf_counter() < end + (i % 7 - 3) * 1e-5:
                    pass
        except TimeoutError:
            pass
        for _ in range(200):
            pass


# ---- Playground builds --------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="runs the file as Linux and macOS do")
def test_builds_run_from_wherever_the_project_is(tmp_path):
    project = tmp_path / "a folder with spaces"
    (project / "playground").mkdir(parents=True)
    (project / ".venv").symlink_to(ROOT / ".venv")
    built = build("test", project / "playground")
    said = subprocess.run([str(built), "--help"], capture_output=True, text=True, cwd="/", timeout=60)
    assert "teaching maths" in said.stdout, said.stderr
    said = subprocess.run([sys.executable, str(built), "--help"], capture_output=True, text=True, timeout=60)  # as the .cmd does
    assert "teaching maths" in said.stdout, said.stderr
    windows = (project / "playground" / "test.cmd").read_bytes()
    assert windows == b'@"%~dp0..\\.venv\\Scripts\\python.exe" "%~dp0test" %*\r\n@if errorlevel 1 pause\r\n'
    shutil.rmtree(project / "playground")


def test_code_uses_nothing_only_some_systems_have():
    """Modules and calls missing on Windows, and text files read in whatever encoding it prefers."""
    import re
    for file in [*(ROOT / "mathaide").rglob("*.py"), *(ROOT / "tools").glob("*.py")]:
        code = file.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(?:import|from) (?:signal|fcntl|termios|resource|pwd|grp|pty|curses|readline)\b", code, re.M), file
        assert not re.search(r"os\.(?:fork|uname|getuid|setsid|killpg)\b|(?:read_text|write_text)\((?![^\n]*encoding)", code), file
