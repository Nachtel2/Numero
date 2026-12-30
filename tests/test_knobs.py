"""Changing the calculus visuals and the view in everyday words."""
import numpy as np
import pytest

from mathaide.stage import Stage

AREA = "riemann sum of x^2 from 0 to 3 with 8 rectangles"
TANGENT = "tangent of x^2 at 1"
TAYLOR = "taylor of cos x degree 4"
FOURIER = "fourier series of a square wave with 5 terms"
LIMIT = "limit of sin(x)/x at 0"


@pytest.fixture(scope="module")
def stage():
    stage = Stage(camera_config=dict(resolution=(320, 180)))
    stage.debug = False
    return stage


def say(stage, *requests):
    stage.clear()
    stage.setup()
    for request in requests:
        stage.submit(request)
        stage.update_mobjects(1 / 60)
    return stage.visual


CASES = {
    (AREA, "count"): [
        ("double the number of rectangles", 16), ("add 4 more rectangles", 12), ("make it 50 rectangles", 50), ("halve the rectangles", 4),
        ("as many rectangles as possible", 100), ("ten times as many rectangles", 80), ("remove two rectangles", 6), ("let's try 25 rectangles", 25),
        ("what happens with only 3 rectangles", 3), ("add another rectangle", 9), ("add 500 rectangles", 100), ("now 30", 30),
        ("drop to 2 rectangles", 2), ("use 12 bars", 12)],
    (AREA, "start"): [
        ("start at 1 instead", 1), ("change the lower limit to -1", -1), ("move the left end right by 2", 2), ("extend the left side by one", -1),
        ("shift the whole interval right by 1", 1), ("go from 1 to 5", 1), ("double the rectangles and start at 1", 1)],
    (AREA, "end"): [
        ("move the right end to 5", 5), ("extend the right side by one", 4), ("shift the whole interval right by 1", 4), ("take the upper bound up to 6", 6),
        ("make the interval twice as wide", 6), ("end at 4", 4), ("set the start to 4 and the end to 6", 6), ("set the start to -1 and the end to 2", 2)],
    (TANGENT, "at"): [
        ("move the point to 2", 2), ("slide it left by half", .5), ("move a to negative one", -1), ("put the point at the origin", 0),
        ("drag the dot to 3", 3), ("slide the tangent line over to -2", -2), ("move the point right by one and a half", 2.5), ("move it right", 2),
        ("move the point 2 to the left", -1), ("move the point from 1 to 3", 3), ("put it at pi", np.pi), ("move the point a little to the right", 1.4)],
    (TANGENT, "h"): [
        ("set h to 0.5", .5), ("make the step size 1", 1), ("bring h down to 0.1", .1), ("set h to 1 and then halve it", .5), ("make h bigger", .5), ("set h to 1 and move the second point closer", .5)],
    (TAYLOR, "degree"): [
        ("increase the degree", 5), ("bump the degree up by 2", 6), ("double the degree", 8), ("lower the degree by one", 3), ("go up to degree 9", 9),
        ("add two more terms", 8), ("add another term", 6), ("remove a term", 2), ("use 5 terms", 8), ("raise the order to ten", 10),
        ("make the approximation better", 5), ("crank the degree up to 15", 15), ("what if the degree were 12", 12), ("make it more accurate", 5)],
    (TAYLOR, "centre"): [("move the center to 1", 1), ("recenter at 2", 2), ("shift the centre right by pi", np.pi), ("center it at pi/2", np.pi / 2)],
    (FOURIER, "terms"): [
        ("double the number of terms", 10), ("add 3 more circles", 8), ("use twenty harmonics", 20), ("use as many terms as possible", 50),
        ("only one term", 1), ("drop to 2 terms", 2), ("ten more terms", 15), ("add another term", 6), ("cut it down to 3 terms", 3)],
    (LIMIT, "epsilon"): [("set epsilon to 0.1", .1), ("double epsilon", 1), ("make the band thinner", .24)],
    (LIMIT, "gap"): [("shrink the distance to 0.2", .2), ("set the distance to 1", 1), ("bring x closer to 0", .76), ("get closer to 0", .76)],
}


@pytest.mark.parametrize("start, control, said, want", [(*k, *case) for k, cases in CASES.items() for case in cases])
def test_controls(stage, start, control, said, want):
    before = say(stage, start)
    kind, function = before.kind, before.f.expr
    visual = say(stage, start, said)
    assert not stage.message
    assert getattr(visual, control).target == pytest.approx(want, abs=0.02)
    assert visual.kind == kind and visual.f.expr == function


@pytest.mark.parametrize("start, more, less, control", [
    (AREA, "more rectangles", "fewer rectangles", "count"), (AREA, "make the rectangles thinner", "make the rectangles wider", "count"),
    (AREA, "extend the interval", "make the interval narrower", "end"), (FOURIER, "more terms", "fewer terms", "terms"),
    (TAYLOR, "more terms", "fewer terms", "degree"), (LIMIT, "move the points further apart", "move closer", "gap"),
    (LIMIT, "loosen the tolerance", "tighten the tolerance", "epsilon")])
def test_more_and_less(stage, start, more, less, control):
    now = getattr(say(stage, start), control).target
    assert getattr(say(stage, start, less), control).target < now < getattr(say(stage, start, more), control).target


def test_settings_that_are_not_numbers(stage):
    assert say(stage, AREA, "use left endpoints").rule.value == "left"
    assert say(stage, AREA, "use left endpoints", "switch to midpoints").rule.value == "mid"
    assert say(stage, AREA, "use the right side for the heights").rule.value == "right"
    assert say(stage, TAYLOR, "turn on the error").error.value is True
    assert say(stage, TAYLOR, "show the error", "hide the error").error.value is False
    assert say(stage, FOURIER, "stop spinning").spin.value is False
    assert say(stage, FOURIER, "pause", "start the circles again").spin.value is True
    both = say(stage, AREA, "double the rectangles and use left endpoints")
    assert (both.count.target, both.rule.value) == (16, "left")
    assert say(stage, LIMIT, "approach from the left").side == "left"
    assert say(stage, LIMIT, "approach from the left", "now from both sides").side is None
    assert say(stage, LIMIT, "move the point to 2").a == 2


def test_undo_reset_and_it(stage):
    visual = say(stage, AREA, "double the rectangles", "halve it", "double it", "double it")
    assert visual.count.target == 32
    assert say(stage, AREA, "double the rectangles", "start at 1", "undo").start.target == 0
    assert say(stage, AREA, "double the rectangles", "undo", "undo").count.target == 8 and "nothing to undo" in stage.message
    visual = say(stage, AREA, "double the rectangles", "start at 1", "reset")
    assert (visual.count.target, visual.start.target) == (8, 0)


def test_the_view(stage):
    def width(*said):
        plane = say(stage, "plot sin x", *said).plane
        return plane.x1 - plane.x0
    assert width("zoom in") < width("zoom in a little") < width() < width("zoom out") < width("zoom out a lot")
    assert width("zoom in", "zoom in", "reset the view") == pytest.approx(width())
    assert say(stage, "plot sin x", "move the view right by 3").plane.x0 == pytest.approx(-3)
    assert say(stage, "plot sin x", "pan left").plane.x0 < -6
    assert say(stage, "vectors (1,2) and (3,1)", "zoom out").kind == "vector" and not stage.message
    start = say(stage, "a 3x3 matrix").plane.theta.target
    assert say(stage, "a 3x3 matrix", "rotate the view 45 degrees").plane.theta.target == pytest.approx(start + 45)
    assert say(stage, "a 3x3 matrix", "look from above").plane.phi.target <= 1
    assert say(stage, "a 3x3 matrix", "zoom in").kind == "matrix" and not stage.message


@pytest.mark.parametrize("start, said, why", [
    (AREA, "start at 5", "left end"), (AREA, "make it 200 rectangles", "1 to 100"), (TANGENT, "set h to 10", "0 to 3"), (TANGENT, "make h smaller", "is 0"),
    (TAYLOR, "set the degree to 50", "0 to 20"), (TAYLOR, "double the degree and set the degree to 50", "0 to 20"), (FOURIER, "use 80 terms", "1 to 50")])
def test_impossible_changes_explain_and_leave_things_alone(stage, start, said, why):
    first = say(stage, start).snapshot()
    after = say(stage, start, said).snapshot()
    assert why in stage.message
    assert [c[1] for c in first[0]] == [c[1] for c in after[0]]


@pytest.mark.parametrize("start", [AREA, TANGENT, TAYLOR, FOURIER, LIMIT])
@pytest.mark.parametrize("said, kind", [
    ("show me a taylor series", "taylor"), ("taylor of sin x", "taylor"), ("a limit", "limit"), ("limit of 1/x as x goes to 0", "limit"),
    ("a riemann sum with 20 rectangles", "riemann"), ("plot x^2 + 2", "plot"), ("a 3x3 matrix", "matrix"), ("fourier series of a triangle wave", "fourier"),
    ("derivative of x^3 at 2", "tangent"), ("two vectors", "vector")])
def test_new_requests_still_work(stage, start, said, kind):
    assert say(stage, start, said).kind == kind and not stage.message


def test_changing_the_function(stage):
    assert str(say(stage, AREA, "change x^2 to sin x").f.expr) == "sin(x)"
    assert str(say(stage, AREA, "what about cos x").f.expr) == "cos(x)"


def test_undo_takes_back_only_the_last_thing(stage):
    visual = say(stage, TANGENT, "move the point to 2", "zoom in", "undo")
    assert visual.at.target == 2 and visual.plane.x1 - visual.plane.x0 == pytest.approx(12)
    assert say(stage, TANGENT, "move the point to 2", "zoom in", "undo", "undo").at.target == 1
    for start in ("a 3x3 matrix", "vectors (1,2) and (3,1)"):
        name = "v"
        first = say(stage, start).parts()[name].get().copy()
        view = say(stage, start, "double v").plane.remember()  # refitted to the longer arrow
        visual = say(stage, start, "double v", "zoom in", "undo")
        assert np.allclose(visual.plane.remember(), view)
        assert np.allclose(visual.parts()[name].get(), 2 * first)
        assert np.allclose(say(stage, start, "double v", "zoom in", "undo", "undo").parts()[name].get(), first)
