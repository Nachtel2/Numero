"""Drives the real stage off-screen: requests, typing and dragging."""
import threading

import numpy as np
import pytest

from mathaide import style
from mathaide.stage import KEY_ENTER, Stage
from mathaide.visuals import VISUALS


@pytest.fixture(scope="module")
def shared():
    return Stage(camera_config=dict(resolution=(320, 180)))


@pytest.fixture
def stage(shared):
    shared.clear()
    shared.debug = True
    shared.setup()
    return shared


def run(stage, *requests, frames=90):
    for request in requests:
        stage.submit(request)
        for _ in range(frames):
            stage.update_mobjects(1 / 60)
    stage.update_frame(force_draw=True)


def at(x, y):
    return np.array([x, y, 0.0])


@pytest.mark.parametrize("request_, kind", [
    ("taylor of e^x", "taylor"), ("taylor of ln x", "taylor"), ("taylor of sin(x)/x with error", "taylor"),
    ("tangent of tan x at 1", "tangent"), ("tangent of abs(x) at 0", "tangent"),
    ("riemann sum of 1/x from -1 to 1", "riemann"), ("area under e^x from 0 to 2", "riemann"),
    ("plot sqrt(x)", "plot"), ("plot 3", "plot"),
    ("fourier series of a square wave", "fourier"), ("fourier of e^x with 12 terms", "fourier"),
    ("limit of sin(x)/x as x approaches 0", "limit"), ("limit of 1/x as x goes to infinity", "limit"),
    ("limit of sin(1/x) at 0", "limit"), ("vector (3, 2)", "vector"), ("vectors (0,0) and (0,0)", "vector"),
    ("dot product of (1,2) and (2,1)", "vector"), ("matrix [[1,2],[2,4]]", "matrix"),
    ("multiply matrices [[1,2],[3,4]] and [[0,1],[1,0]]", "matrix"), ("eigenvectors of [[2,1],[1,2]]", "matrix"),
])
def test_draws(stage, request_, kind):
    run(stage, request_)
    assert stage.message == ""
    assert stage.visual.kind == kind


def test_follow_ups_adjust_the_same_visual(stage):
    run(stage, "taylor of sin x")
    first = stage.visual
    run(stage, "degree 9", "centre at 1", "show the error", "from -3 to 3")
    assert stage.visual is first
    assert (first.degree.value, first.centre.value, first.error.value) == (9, 1, True)
    assert (first.plane.x0, first.plane.x1) == (-3, 3)


def test_switching_visual_keeps_the_function(stage):
    run(stage, "taylor of cos x", "now show the tangent line")
    assert stage.visual.kind == "tangent" and str(stage.visual.f.expr) == "cos(x)"


def test_bad_request_leaves_the_visual_alone(stage):
    run(stage, "taylor of sin x")
    before = stage.visual
    run(stage, "taylor of blorp", "degree 50", "taylor of 1/x at 0")
    assert stage.visual is before
    assert "no Taylor series" in stage.message


def test_dragging_the_point_moves_the_centre(stage):
    run(stage, "taylor of sin x")
    visual = stage.visual
    start = at(*visual.handle.position)
    target = at(*visual.plane.to_screen(2, 0)[0])
    stage.on_mouse_press(start, 1, 0)
    stage.on_mouse_drag(target, target - start, 1, 0)
    stage.on_mouse_release(target, 1, 0)
    run(stage, frames=0)
    for _ in range(90):
        stage.update_mobjects(1 / 60)
    assert visual.centre.value == pytest.approx(2)


def test_dragging_a_slider_and_the_background(stage):
    run(stage, "taylor of sin x")
    visual = stage.visual
    end = at(style.SIDE[1], visual.degree.row)
    stage.on_mouse_press(end, 1, 0)
    stage.on_mouse_release(end, 1, 0)
    assert visual.degree.target == 20
    left = visual.plane.x0
    stage.on_mouse_press(at(-5, 2), 1, 0)
    stage.on_mouse_drag(at(-4, 2), at(1, 0), 1, 0)
    assert visual.plane.x0 < left


def test_typing_only_works_in_debug_mode(stage):
    for debug, kind in ((False, None), (True, "taylor")):
        stage.debug = debug
        for letter in "taylor of cos x":
            stage.on_text(letter)
        stage.on_key_press(KEY_ENTER, 0)
        stage.update_mobjects(1 / 60)
        assert (stage.visual.kind if stage.visual else None) == kind


def test_requests_can_come_from_another_thread(stage):
    t = threading.Thread(target=stage.submit, args=("plot x^2",))
    t.start()
    t.join()
    stage.update_mobjects(1 / 60)
    assert stage.visual.kind == "plot"


def test_new_visuals_take_follow_ups(stage):
    run(stage, "fourier series of a square wave", "9 terms")
    assert stage.visual.terms.value == 9
    run(stage, "sawtooth wave")
    assert (stage.visual.wave, stage.visual.terms.target) == ("sawtooth", 9)
    run(stage, "limit of x^2 at 1", "at 2")
    assert stage.visual.value == 4
    run(stage, "matrix [[2,0],[0,1]]", "vector (1, 3)", "show the eigenvectors")
    assert stage.visual.kind == "matrix" and tuple(stage.visual.vector.value) == (1, 3) and stage.visual.eigen.value
    run(stage, "(1, 2) and (3, 4)" , "vectors (1, 2) and (3, 4)", "dot product")
    assert stage.visual.kind == "vector" and stage.visual.mode.value == "dot"
    run(stage, "sin x")
    assert stage.visual.kind == "plot"
    run(stage, "at infinity")
    assert stage.message


def test_dragging_a_vector_and_a_matrix_column(stage):
    for request, handle, value in (
        ("vectors (1,2) and (3,1)", lambda v: v.handles[0], lambda v: v.tips[0].value),
        ("matrix [[1,1],[0,1]]", lambda v: v.basis_handles[1], lambda v: v.columns[0][1].value),
    ):
        run(stage, request, frames=200)
        visual = stage.visual
        goal = at(*visual.plane.to_screen(-1, 1.5)[0])
        stage.on_mouse_press(at(*handle(visual).position), 1, 0)
        stage.on_mouse_drag(goal, at(0, 0), 1, 0)
        stage.on_mouse_release(goal, 1, 0)
        for _ in range(120):
            stage.update_mobjects(1 / 60)
        assert np.allclose(value(visual), (-1, 1.5))


VAGUE = {
    "taylor": ["Show me a taylor series", "I'd like to see a Maclaurin series", "how does a taylor series work",
               "give me an example of a taylor series", "a taylor series centered at 1", "taylor series of degree 7",
               "let’s look at Taylor series!", "show me something", "one taylor series please"],
    "tangent": ["show me a derivative", "what does a derivative look like", "show me a secant line",
                "show me the slope of a curve at a point", "derivative at 2", "teach me differentiation"],
    "riemann": ["show me an integral", "area under a curve", "riemann sum with 20 rectangles", "the integral from 0 to 1",
                "show me how to find the area under a curve", "how does integration work"],
    "fourier": ["show me a fourier series", "fourier series with 10 terms", "show me a square wave", "how do fourier series work"],
    "limit": ["show me a limit", "show me a limit at infinity", "show me a limit that doesn't exist", "epsilon delta",
              "what happens when x approaches 0", "limit as x goes to infinity", "show me a one-sided limit"],
    "vector": ["show me a vector", "a 2d vector", "two 2d vectors", "show me two vectors", "how do vectors add", "add two vectors", "show me a dot product",
               "show me a linear combination", "show me a projection"],
    "matrix": ["show me a matrix", "multiply two matrices", "what does a matrix do to space", "show me a rotation",
               "show me eigenvectors", "show me a shear", "show me a linear transformation", "what is a determinant"],
    "plot": ["show me a function", "plot something", "draw a parabola", "show me a sine wave", "show me a bell curve"],
}


@pytest.mark.parametrize("request_, kind", [(r, k) for k, rs in VAGUE.items() for r in rs])
def test_vague_requests_always_show_something(stage, request_, kind):
    run(stage, request_, frames=2)
    assert stage.message == ""
    assert stage.visual.kind == kind


@pytest.mark.parametrize("kind", VISUALS)
def test_every_example_draws(stage, kind):
    for i in range(len(VISUALS[kind].examples)):
        stage.show_example(kind, {}, i)
        assert stage.example == i
        run(stage, frames=60)


def test_asking_again_moves_to_the_next_example(stage):
    run(stage, "show me a taylor series", frames=2)
    seen = {stage.visual.f.expr}
    for request in ("show me a taylor series", "another one", "give me a different example"):
        run(stage, request, frames=2)
        assert stage.visual.kind == "taylor"
        seen.add(stage.visual.f.expr)
    assert len(seen) == 4


def test_a_chosen_function_carries_over_but_an_example_does_not(stage):
    run(stage, "taylor of cos x", "show me a derivative", frames=2)
    assert str(stage.visual.f.expr) == "cos(x)"
    run(stage, "show me a different integral", frames=2)
    assert str(stage.visual.f.expr) == "x**2"
    run(stage, "show me a limit", frames=2)
    assert str(stage.visual.f.expr) == "sin(x)/x"
    run(stage, "now show the tangent line", frames=2)
    assert str(stage.visual.f.expr) == "sin(x)/x"


def test_a_chosen_function_that_cannot_work_falls_back(stage):
    run(stage, "plot ln x", "show me a fourier series", frames=2)
    assert stage.message == "" and stage.visual.kind == "fourier"
    run(stage, "limit of 1/x at 0", "show me an integral", frames=2)
    assert np.isfinite(stage.visual.exact())


@pytest.mark.parametrize("request_", ["taylor of blorp", "integral of banana", "derivative of the zorp", "taylor of sin x at banana"])
def test_named_things_it_does_not_know_are_refused(stage, request_):
    run(stage, "plot x^2", request_, frames=2)
    assert "I don't know" in stage.message
    assert stage.visual.kind == "plot"


@pytest.mark.parametrize("request_", [
    "show me a 2x2 matrix", "2x2 matrix", "a 2 x 2 matrix", "a 2×2 matrix", "a two by two matrix", "a 2-by-2 matrix",
    "two-by-two matrix", "a 2X2 matrix please", "2x2 matrices", "a 2d matrix", "show me a 2x2", "random 2x2 matrix",
    "determinant of a 2x2 matrix", "eigenvectors of a 2x2 matrix", "a 2x2 matrix and a vector", "a square matrix", "a matrix times a vector"])
def test_a_two_by_two_matrix_needs_no_numbers(stage, request_):
    run(stage, request_, frames=2)
    assert stage.message == "" and stage.visual.kind == "matrix"
    assert len(stage.visual.columns) == 1


@pytest.mark.parametrize("request_, total", [
    ("2x2 matrix 1 2 3 4", [[1, 2], [3, 4]]), ("2x2 matrix [[1,2],[3,4]]", [[1, 2], [3, 4]]),
    ("a 2x2 matrix with entries 1, 2, 3 and 4", [[1, 2], [3, 4]]),
    ("matrix with rows (1,2) and (3,4)", [[1, 2], [3, 4]]), ("matrix with columns (1,2) and (3,4)", [[1, 3], [2, 4]]),
    ("a 2x2 identity matrix", [[1, 0], [0, 1]]), ("zero matrix", [[0, 0], [0, 0]]),
    ("a diagonal matrix", [[2, 0], [0, 3]]), ("transpose of [[1,2],[3,4]]", [[1, 3], [2, 4]]),
    ("inverse of [[1,2],[3,4]]", [[1, 0], [0, 1]]), ("inverse of a 2x2 matrix", [[1, 0], [0, 1]]),
    ("multiply two 2x2 matrices", [[1, -1], [1, 0]]), ("show me two 2x2 matrices", [[1, -1], [1, 0]])])
def test_matrices_by_description(stage, request_, total):
    run(stage, request_, frames=200)
    assert stage.message == "" and np.allclose(stage.visual.total(), total)


def test_kinds_of_matrix_and_vector_are_what_they_say(stage):
    for request, singular in (("a singular matrix", True), ("a non-invertible matrix", True), ("an invertible matrix", False),
                              ("a nonsingular matrix", False), ("a projection matrix", True)):
        run(stage, request, frames=200)
        assert (abs(np.linalg.det(stage.visual.total())) < 1e-9) == singular, request
    run(stage, "perpendicular vectors", frames=200)
    assert np.dot(*(t.value for t in stage.visual.tips)) == 0


def test_inverse_of_what_is_on_screen(stage):
    run(stage, "matrix [[1,2],[3,4]]", "show me the inverse", frames=200)
    assert stage.message == "" and np.allclose(stage.visual.columns[0][0].value, (-2, 1.5))
    run(stage, "a singular matrix", "show me the inverse", frames=2)
    assert "no inverse" in stage.message


@pytest.mark.parametrize("request_", ["a 4x4 matrix", "a 10 by 10 matrix", "a 2x5 matrix", "a 0x2 matrix"])
def test_sizes_beyond_space_are_refused_clearly(stage, request_):
    run(stage, request_, frames=2)
    assert "3 rows and 3 columns" in stage.message


@pytest.mark.parametrize("request_, size", [
    ("show me a 3x3 matrix", (3, 3)), ("a 3 by 3 matrix", (3, 3)), ("a three by three matrix", (3, 3)), ("show me a 3x3", (3, 3)),
    ("a 3×3 matrix", (3, 3)), ("a 3d matrix", (3, 3)), ("a 2x3 matrix", (2, 3)), ("a 3-by-2 matrix", (3, 2)),
    ("a rectangular matrix", (2, 3)), ("a tall matrix", (3, 2)), ("a 1x3 matrix", (1, 3)), ("a 3x1 matrix", (3, 1)),
    ("a 2x1 matrix", (2, 1)), ("a 1x2 matrix", (1, 2)), ("a 1x1 matrix", (1, 1)), ("a bigger matrix", (3, 3)),
    ("eigenvectors of a 3x3 matrix", (3, 3)), ("determinant of a 3x3 matrix", (3, 3)), ("a 3x3 matrix and a vector", (3, 3)),
    ("a 3x3 matrix times a 3x1 vector", (3, 3)), ("transpose of a 2x3 matrix", (3, 2)),
    ("a 2x3 matrix times a 3x2 matrix", (2, 2)), ("multiply two 3x3 matrices", (3, 3))])
def test_other_sizes_need_no_numbers(stage, request_, size):
    run(stage, request_, frames=3)
    assert stage.message == "" and stage.visual.kind == "matrix"
    assert stage.visual.size == size


@pytest.mark.parametrize("request_, total", [
    ("matrix 1 2 3 4 5 6 7 8 9", [[1, 2, 3], [4, 5, 6], [7, 8, 9]]), ("2x3 matrix 1 2 3 4 5 6", [[1, 2, 3], [4, 5, 6]]),
    ("matrix [[1,2,3],[4,5,6]]", [[1, 2, 3], [4, 5, 6]]), ("matrix [1 2; 3 4; 5 6]", [[1, 2], [3, 4], [5, 6]]),
    ("matrix with columns (1,2,3) and (4,5,6)", [[1, 4], [2, 5], [3, 6]]), ("a 3x3 identity matrix", np.eye(3)),
    ("rotate 90 degrees about the z axis", [[0, -1, 0], [1, 0, 0], [0, 0, 1]]),
    ("rotate 90 degrees about the x axis", [[1, 0, 0], [0, 0, -1], [0, 1, 0]]),
    ("rotate 90 degrees around the y axis", [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]),
    ("reflect across the xy plane", np.diag([1, 1, -1])), ("a 3x3 scaling matrix", 2 * np.eye(3)), ("scale by 2", 2 * np.eye(2)),
    ("inverse of a 3x3 matrix", np.eye(3)), ("a 2x3 zero matrix", np.zeros((2, 3)))])
def test_matrices_of_any_size_by_description(stage, request_, total):
    run(stage, request_, frames=3)
    assert stage.message == "" and np.allclose(stage.visual.total(), total)


@pytest.mark.parametrize("request_, why", [
    ("a 2x3 identity matrix", "square"), ("inverse of a 2x3 matrix", "square"), ("eigenvectors of a 2x3 matrix", "square"),
    ("multiply two 2x3 matrices", "as many columns"), ("3x3 matrix 1 2 3", "needs 9 numbers"), ("vector (1,2,3,4)", "two or three"), ("vectors (1,2,3) and (1,2)", "same number"), ("a 4d vector", "two or three"),
    ("3x3 matrix and vector (1,2)", "3 numbers"), ("inverse of a singular 3x3 matrix", "no inverse")])
def test_impossible_matrix_requests_say_why(stage, request_, why):
    run(stage, request_, frames=2)
    assert why in stage.message


def test_moving_between_sizes(stage):
    run(stage, "a 3x3 matrix", frames=3)
    first = stage.visual.total()
    run(stage, "another one", frames=3)
    assert stage.visual.size == (3, 3) and not np.allclose(stage.visual.total(), first)
    run(stage, "vector (1, 2, 3)", "show the eigenvectors", frames=200)
    assert np.allclose(stage.visual.vector.value, (1, 2, 3)) and stage.visual.eigen.value
    run(stage, "a 2x2 matrix", frames=3)
    assert stage.visual.size == (2, 2)
    run(stage, "a 3x3 matrix", "taylor of sin x", frames=3)  # and the camera goes flat again
    assert np.allclose(stage.frame.get_orientation().as_matrix(), np.eye(3)) and np.allclose(stage.frame.get_center(), 0)


def test_turning_zooming_and_dragging_in_space(stage):
    run(stage, "a 3x3 matrix", frames=300)
    visual = stage.visual
    corner = at(style.PLOT[0] + 0.3, style.PLOT[2] + 0.3)
    before = visual.plane.theta.value
    stage.on_mouse_press(corner, 1, 0)
    stage.on_mouse_drag(corner, at(0.5, 0.1), 1, 0)
    stage.on_mouse_release(corner, 1, 0)
    stage.on_mouse_scroll(at(-2, 0), at(0, 0), 0, 1)
    run(stage, frames=30)
    assert visual.plane.theta.value != before

    handle = visual.basis_handles[2]
    goal = handle.position + [0.5, 0.4]
    stage.on_mouse_press(at(*handle.position), 1, 0)
    stage.on_mouse_drag(at(*goal), at(0, 0), 1, 0)
    for _ in range(120):
        stage.update_mobjects(1 / 60)
    assert np.hypot(*(handle.position - goal)) < 0.1
    stage.on_mouse_release(at(*goal), 1, 0)


def test_flat_images_stay_flat_when_dragged(stage):
    run(stage, "a 2x3 matrix", frames=300)
    handle = stage.visual.basis_handles[0]
    stage.on_mouse_press(at(*handle.position), 1, 0)
    stage.on_mouse_drag(at(*(handle.position + [0.4, 0.2])), at(0, 0), 1, 0)
    run(stage, frames=60)
    assert len(handle.point.value) == 2


def test_sizes_do_not_swallow_functions(stage):
    for request, want in (("plot 2x^2", "2*x**2"), ("plot 2x", "2*x"), ("taylor of 3x + 2", "3*x + 2"), ("plot 2x + 2", "2*x + 2")):
        run(stage, request, frames=2)
        assert str(stage.visual.f.expr) == want


@pytest.mark.parametrize("request_, count, mode", [
    ("a 3d vector", 1, "combine"), ("show me a 3-dimensional vector", 1, "combine"), ("vector (1,2,3)", 1, "combine"),
    ("a 3x1 vector", 1, "combine"), ("3d vectors", 2, "combine"), ("two 3d vectors", 2, "combine"), ("add two 3d vectors", 2, "combine"),
    ("show me a cross product", 2, "cross"), ("what is a cross product", 2, "cross"), ("cross product of two vectors", 2, "cross"),
    ("dot product of (1,2,3) and (3,2,1)", 2, "dot"), ("(1,2,3) cross (3,2,1)", 2, "cross"), ("(1,2,3) × (3,2,1)", 2, "cross"),
    ("cross product of (1,2) and (3,1)", 2, "cross"), ("a vector perpendicular to (1,0,0) and (0,1,0)", 2, "cross"),
    ("perpendicular 3d vectors", 2, "combine"), ("a 3d unit vector", 1, "combine"), ("dot product of 3d vectors", 2, "dot")])
def test_vectors_in_space(stage, request_, count, mode):
    run(stage, request_, frames=20)
    assert stage.message == "" and stage.visual.kind == "vector"
    assert (stage.visual.dims, len(stage.visual.tips), stage.visual.mode.value) == (3, count, mode)


def test_vectors_move_between_flat_and_space(stage):
    run(stage, "vectors (1,2) and (3,1)", "cross product", frames=3)  # lifts the ones on screen
    assert [tuple(t.target) for t in stage.visual.tips] == [(1, 2, 0), (3, 1, 0)] and stage.visual.mode.value == "cross"
    run(stage, "dot product", frames=3)
    assert stage.visual.dims == 3 and stage.visual.mode.value == "dot"
    before = [tuple(t.target) for t in stage.visual.tips]
    run(stage, "another one", frames=3)
    assert stage.visual.dims == 3 and [tuple(t.target) for t in stage.visual.tips] != before
    run(stage, "two 2d vectors", frames=3)
    assert stage.visual.dims == 2
    run(stage, "vector (4, 1)", "dot product", frames=3)  # keeps the one on screen
    assert tuple(stage.visual.tips[0].target) == (4, 1)
    run(stage, "a 2x2 matrix", "vector (1,2,3)", frames=3)  # doesn't fit that matrix, so it stands alone
    assert stage.message == "" and stage.visual.kind == "vector"
    run(stage, "a 3x3 matrix", "vector (1,2,3)", frames=3)
    assert stage.visual.kind == "matrix"


def test_cross_product_is_right_and_draggable(stage):
    run(stage, "cross product of (1,2,3) and (4,5,6)", frames=300)
    visual = stage.visual
    assert visual.formulas()[1][-1] == [["-3"], ["6"], ["-3"]]
    assert any("7.35" in line for line in visual.readout())
    handle = visual.handles[0]
    before = visual.tips[0].target
    stage.on_mouse_press(at(*handle.position), 1, 0)
    stage.on_mouse_drag(at(*(handle.position + [0.3, 0.3])), at(0, 0), 1, 0)
    assert not np.allclose(visual.tips[0].target, before)
    stage.on_mouse_release(at(0, 0), 1, 0)
    run(stage, "cross product of (1,1,1) and (2,2,2)", frames=30)
    assert any("zero" in line for line in stage.visual.readout())


def test_talking_about_what_is_on_screen(stage):
    run(stage, "a 3x3 matrix", frames=200)
    visual = stage.visual
    run(stage, "double j-hat by two", "set the z of v to 4", "make Av (1, 2, 3)", frames=200)
    assert stage.message == "" and stage.visual is visual
    assert np.allclose(visual.columns[0][1].value, (-2, 2, 2))
    assert np.allclose(visual.total() @ visual.vector.value, (1, 2, 3), atol=1e-3)
    run(stage, "undo", "set v to 5", frames=2)
    assert "Which number of v" in stage.message
    run(stage, "a 2x2 matrix", "double i-hat", "vectors (1,2) and (3,1)", "double v", "taylor of sin x", frames=2)
    assert stage.message == "" and stage.visual.kind == "taylor"
