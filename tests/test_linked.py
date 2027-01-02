"""The small sliders for numbers on the screen that follow from others."""
import json

import numpy as np
import pytest

from mathaide import style
from mathaide.menu import COLUMNS
from mathaide.stage import Stage

EXTRA = ("right triangle", "rhombus", "hexagon", "ellipse", "cube", "box", "cone", "pyramid", "torus", "a 2x3 matrix", "3x3 matrix", "multiply two 3x3 matrices",
         "triangle inside a circle", "three circles", "complex number 3+2i", "newton's fractal", "paraboloid; tangent plane", "bar graph of 1, 2, 3, 4, 5, 6, 7, 8, 9, 10")


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def run(stage, frames=30):
    for _ in range(frames):
        stage.update_mobjects(1 / 30)


def ask(stage, *requests):
    stage.clear()
    stage.setup()
    for request in requests:
        stage.submit(request)
        run(stage)
        assert not stage.message, f"{request}: {stage.message}"
    return stage.visual


def link(visual, label):
    return next(k for k in visual.linked.shown if k.variable.label == label)


def pull(stage, label, value):
    """Drag a slider with the mouse, as someone would."""
    found = link(stage.visual, label)
    spot = lambda v: np.array([found.left + (v - found.low) / (found.high - found.low) * (found.right - found.left), found.row, 0.0])
    stage.on_mouse_press(spot(found.variable.get()), 1, 0)
    assert stage.dragging is stage.visual.linked, label
    for v in np.linspace(found.variable.get(), value, 6):
        stage.on_mouse_drag(spot(v), np.zeros(3), 1, 0)
        run(stage, 2)
    stage.on_mouse_release(spot(value), 1, 0)
    run(stage)


def reads(visual) -> dict[str, float]:
    return {k.variable.label: k.variable.get() for k in visual.linked.links}


def test_every_angle_of_a_right_triangle(stage):
    visual = ask(stage, "right triangle")
    assert [c.label for c in visual.controls] == ["base $b$", "height $h$", "top corner across"]
    assert {"angle $A$", "angle $B$", "angle $C$", "side $a$", "side $b$", "side $c$", "area", "perimeter"} == {k.variable.label for k in visual.linked.shown}
    for label, wanted in (("angle $A$", 60), ("angle $B$", 70), ("angle $C$", 100)):
        pull(stage, label, wanted)
        now = reads(visual)
        assert now[label] == pytest.approx(wanted, abs=0.6)
        assert sum(now[f"angle ${s}$"] for s in "ABC") == pytest.approx(180)
        d = visual.sizes()  # the ordinary sliders and the drawing moved with it
        assert visual.shape.corner(d, label[-2].lower()) == pytest.approx(wanted, abs=0.6)
    pull(stage, "area", 9)
    assert visual.shape.area(visual.sizes()) == pytest.approx(9, abs=0.2)
    assert reads(visual)["angle $C$"] == pytest.approx(100, abs=0.6)


def test_impossible_values_stop_at_the_edge(stage):
    visual = ask(stage, "right triangle")
    pull(stage, "side $a$", 0.1)  # sides 3 and 4 need more than 1
    assert 1 < reads(visual)["side $a$"] < 1.3
    visual = ask(stage, "normal distribution")
    pull(stage, "left end", 3.5)
    assert 0.9 < visual.low <= visual.high == 1


def test_undo_and_saving(stage):
    visual = ask(stage, "right triangle")
    pull(stage, "angle $A$", 50)
    after = stage.unpacked(json.loads(json.dumps(stage.packed())))[0][0].visual
    assert reads(after)["angle $A$"] == pytest.approx(reads(visual)["angle $A$"])
    stage.submit("undo")
    run(stage)
    assert reads(visual)["angle $A$"] == pytest.approx(90)
    visual = ask(stage, "show me 2d vectors")
    before = visual.tips[0].target
    pull(stage, "$u_x$", -2)
    assert visual.tips[0].target[0] == pytest.approx(-2, abs=0.2)
    stage.submit("undo")
    run(stage)
    assert np.allclose(visual.tips[0].target, before)


def test_a_moved_inequality(stage):
    visual = ask(stage, "-1 < x <= 3")
    pull(stage, "number 2", 1)
    assert visual.stretches[0][1] == pytest.approx(1, abs=0.15)
    wanted = visual.stretches
    after = stage.unpacked(json.loads(json.dumps(stage.packed())))[0][0].visual
    assert np.allclose(np.array(after.stretches, float), np.array(wanted, float))
    pull(stage, "number 2", -5)  # the ends can't pass each other
    assert -1 < visual.stretches[0][1] < 0
    stage.submit("undo")
    run(stage)
    assert visual.stretches == wanted


def test_vectors_and_matrices(stage):
    for request in ("show me 2d vectors", "show me 3d vectors"):
        visual = ask(stage, request)
        size = np.linalg.norm(visual.tips[1].target)
        for wanted in (90, 180, 30):  # through a straight line and back
            pull(stage, "angle between", wanted)
            assert visual.angle() == pytest.approx(wanted, abs=0.6)
        assert np.linalg.norm(visual.tips[1].target) == pytest.approx(size)
    visual = ask(stage, "matrix [[2,1],[1,2]]")
    pull(stage, "$a_{12}$", -3)
    assert visual.matrix(0, target=True)[0, 1] == pytest.approx(-3, abs=0.2)
    pull(stage, "$(Av)_x$", 2)
    assert (visual.total() @ visual.vector.target)[0] == pytest.approx(2, abs=0.2)


@pytest.mark.parametrize("request_", [*(e for column in COLUMNS for _, entries in column for _, e in entries), *EXTRA])
def test_everywhere(stage, request_):
    """Each can be dragged end to end, and nothing in the side panel lands on anything else."""
    visual = ask(stage, *request_.split("; "))
    linked = visual.linked
    assert len(linked.shown) == len(linked.links), "no room for some"
    lowest = min((c.row - 0.23 for c in visual.controls if not getattr(c, "hidden", False)), default=9)
    for k in linked.shown:
        assert style.SIDE[0] <= k.left < k.right <= style.SIDE[1] + 1e-9 and k.row + 0.25 < lowest + 0.12
    if len(visual.notes.get_points()):
        bottom, top = visual.notes.get_points()[:, 1].min(), visual.notes.get_points()[:, 1].max()
        assert bottom > -3.97
        assert all(k.row - 0.08 > top for k in linked.shown)
    for i in range(len(linked.shown)):
        for share in (1.0, 0.0, 0.6):
            k = linked.shown[i]
            assert linked.grab((k.left + share * (k.right - k.left), k.row))
            held = linked.held
            linked.drag((k.left + share * (k.right - k.left), k.row))
            run(stage, 1)
            assert linked.held is held
            assert np.isfinite(held.variable.get())
            linked.release()
    run(stage, 3)
