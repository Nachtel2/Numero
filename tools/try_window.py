"""Open a real window for a few seconds, work it with a pretend mouse, and check the result.

    python tools/try_window.py

The tests draw off-screen; this covers the window itself, on whichever system it's run.
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mathaide.__main__ import load_settings  # noqa: E402
from mathaide.manim import FRAME_SHAPE as FRAME  # noqa: E402
from mathaide.stage import Stage, StageWindow  # noqa: E402
from mathaide.system import for_this_system  # noqa: E402

settings = load_settings()
window = StageWindow(for_this_system(settings["monitor"]), settings["window_size"])
stage = Stage(window=window)
window.scene = stage
stage.virtual_animation_start_time, stage.real_animation_start_time = 0, time.time()
stage.setup()


def show(request, frames=90):
    if request:
        stage.submit(request)
    for _ in range(frames):
        stage.update_frame(1 / 60)
    assert not stage.message, stage.message


def drag(point, dx, dy):
    """Drag from a point on the flat screen by some pixels, as pyglet reports it."""
    send, (wide, high) = window._window.dispatch_event, window._window.get_size()
    x, y = int((point[0] / FRAME[0] + 0.5) * wide), int((point[1] / FRAME[1] + 0.5) * high)
    send("on_mouse_press", x, y, 1, 0)
    for _ in range(10):
        x, y = x + dx // 10, y + dy // 10
        send("on_mouse_drag", x, y, dx // 10, dy // 10, 1, 0)
        show("", 1)
    send("on_mouse_release", x, y, 1, 0)
    show("", 60)


show("bar graph")
print("monitor", window.monitor.name, "window", window.size, "mouse area", window._window.get_size(), "drawing area", window.ctx.viewport, stage.camera.ctx.info["GL_RENDERER"])
drag(stage.visual.tops.spots[2], 0, -100)
print("third bar: 9 ->", stage.visual.numbers[2])
assert stage.visual.numbers[2] < 9
show("plot x^2")
plane, before = stage.visual.plane, stage.visual.plane.x0
drag((-3, 1), 100, 0)
moved, wanted = before - plane.x0, 100 * FRAME[0] / window._window.get_size()[0] / plane.x_scale
print("moved the graph by", round(moved, 3), "expected", round(wanted, 3))
assert np.isclose(moved, wanted, rtol=0.02)
window.destroy()
print("the window works")
