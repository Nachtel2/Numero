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


def lit(a, b) -> int:
    """How bright a point of the window is, from 0 to 765."""
    camera = stage.camera
    data = np.frombuffer(camera.get_raw_fbo_data(), np.uint8).reshape(*reversed(camera.draw_fbo.viewport[2:]), -1)
    high, wide = data.shape[:2]
    return int(data[int((b / FRAME[1] + 0.5) * high), int((a / FRAME[0] + 0.5) * wide), :3].astype(int).sum())


# The marker and eraser, by keyboard and mouse.
stage.on_key_press(ord("d"), 64 if sys.platform == "darwin" else 2)
drag((-3, 1), 200, 0)
assert len(stage.visual.ink.lines) == 1, "the marker didn't draw"
stage.on_key_press(ord("e"), 64 if sys.platform == "darwin" else 2)
drag((-2.2, 1.6), 0, -200)
assert len(stage.visual.ink.lines) != 1, "the eraser didn't rub"
stage.use_tool("pointer")
print("the marker and eraser work")

# One of each way of drawing: manim's shaders, surfaces and boolean shapes.
show("mandelbrot set")
plane = stage.visual.plane
inside, outside = lit(*plane.to_screen(-1.0, 0.1)[0]), lit(*plane.to_screen(-1.0, 0.45)[0])
print("fractal: brightness", inside, "in the set,", outside, "just outside")
assert inside < 30 < outside
for request in ("newton's fractal", "klein bottle", "helix", "3d vector field", "vector field", "contour map", "f(z) = z^2"):
    began = time.perf_counter()
    show(request)
    print(request, "took", round(1000 * (time.perf_counter() - began) / 90, 1), "ms a frame")
show("saddle")
middle = lit(*stage.visual.plane.to_screen(np.zeros(3)))
print("surface: brightness", middle)
assert middle > 150
show("venn diagram")
before = stage.visual.chosen()
drag(stage.visual.plane.to_screen(-2.0, 0)[0], 0, 0)
assert stage.visual.chosen() != before, "clicking the set did nothing"
show("right triangle")
link = stage.visual.linked.links[0]
drag((link.left + (link.place.value - link.low) / (link.high - link.low) * (link.right - link.left), link.row), -60, 0)
print("angle A: 90 ->", round(link.variable.get(), 1))
assert 40 < link.variable.get() < 85
window.destroy()
print("the window works")
