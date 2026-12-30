"""Adding more of something to what's on screen, and taking it away."""
from itertools import product

import numpy as np
import pytest
import sympy as sp

from mathaide import venn
from mathaide.counting import region_counts
from mathaide.graphs import region_of
from mathaide.growing import read_change
from mathaide.stage import Stage


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def ask(stage, *requests, fails=False):
    stage.window = None
    stage.clear()
    stage.setup()
    for k, request in enumerate(requests):
        stage.message = ""
        stage.submit(request)
        for _ in range(4):
            stage.update_mobjects(1 / 20)
        assert bool(stage.message) == (fails and k == len(requests) - 1), (request, stage.message)
    return stage.visual


# ---- Sets -------------------------------------------------------------------

@pytest.mark.parametrize("requests, sets", [
    (["venn diagram", "add a set"], "A B C"), (["venn diagram", "add a third set"], "A B C"), (["venn diagram", "add another set", "add another set", "add one more set"], "A B C D E"), (["venn diagram", "add another"], "A B C"),
    (["venn diagram of cats and dogs", "add birds"], "Cats Dogs Birds"), (["venn diagram of cats and dogs", "add a set called birds", "add fish"], "Cats Dogs Birds Fish"), (["venn diagram of cats and dogs", "add birds and fish"], "Cats Dogs Birds Fish"),
    (["venn diagram of cats and dogs", "add a third circle"], "Cats Dogs C"), (["venn diagram", "add two more sets"], "A B C D"), (["venn diagram", "make it 4 sets"], "A B C D"), (["venn diagram of cats and dogs", "make it 3 sets"], "Cats Dogs C"),
    (["venn diagram with 5 sets", "remove the last set"], "A B C D"), (["venn diagram of cats, dogs and birds", "remove dogs"], "Cats Birds"), (["venn diagram", "add a set", "remove set b"], "A B"), (["venn diagram with 4 sets"], "A B C D"),
    (["venn diagram of cats, dogs, birds and fish"], "Cats Dogs Birds Fish"), (["venn diagram", "call set a primes"], "Primes B"), (["venn diagram of cats, dogs and birds", "rename dogs to wolves"], "Cats Wolves Birds"), (["venn diagram", "please add a third set to the venn diagram"], "A B C")])
def test_sets(stage, requests, sets):
    assert " ".join(ask(stage, *requests).sets) == sets


@pytest.mark.parametrize("requests, why", [(["venn diagram with 5 sets", "add a set"], "up to 5"), (["venn diagram", "remove a set"], "at least 2"), (["venn diagram with 7 sets"], "2 to 5"), (["venn diagram of cats and dogs", "add cats"], "already")])
def test_sets_refused_plainly(stage, requests, why):
    ask(stage, *requests, fails=True)
    assert why in stage.message


@pytest.mark.parametrize("count", [2, 3, 4, 5])
def test_every_combination_has_a_place(stage, count):
    """manim's pieces cover what they should, and clicking the middle of each picks that one."""
    visual = ask(stage, f"venn diagram with {count} sets")
    assert len(visual.where) == 2**count == len(venn.places(count))
    x, y = np.meshgrid(np.arange(-4.7, 4.7, 0.02), np.arange(-2.45, 2.45, 0.02))
    inside = [venn.holds(shape, x, y) for shape in venn.SHAPES[count]]
    for who, outline in zip(visual.where, visual.outlines):
        cells = np.logical_and.reduce([yes if w else ~yes for w, yes in zip(who, inside)]).sum() * 0.02**2
        total = 0.0
        ring = outline[::2, :2]  # corner points, piece by piece
        breaks = np.flatnonzero(np.isclose(outline[0:-1:2, :2], outline[1::2, :2]).all(axis=1)) + 1
        for piece in np.split(ring, breaks):
            px, py = piece.T
            total += 0.5 * np.sum(px * np.roll(py, -1) - np.roll(px, -1) * py)
        assert abs(abs(total) - cells) < 0.03 * cells + 0.02, who
        a, b, room = venn.places(count)[who]
        assert room > 0.02 and tuple(bool(venn.holds(s, a, b)) for s in venn.SHAPES[count]) == who
        before = visual.chosen()
        visual.grab(np.array([*visual.plane.to_screen(a, b)[0], 0.0]))
        assert [i for i, (p, q) in enumerate(zip(before, visual.chosen())) if p != q] == [visual.where.index(who)]


@pytest.mark.parametrize("said, test", [("a and d", lambda a, b, c, d: a and d), ("only d", lambda a, b, c, d: d and not (a or b or c)), ("not c", lambda a, b, c, d: not c), ("three", lambda *s: sum(s) == 3), ("a or d", lambda a, b, c, d: a or d),
                                        ("only a and b", lambda a, b, c, d: a and b and not c and not d), ("d minus a", lambda a, b, c, d: d and not a)])
def test_regions_of_four(said, test):
    run = region_of(said, 4)
    assert all(run(*s) == bool(test(*s)) for s in product((False, True), repeat=4))


def test_regions_by_name(stage):
    visual = ask(stage, "venn diagram of cats, dogs, birds and fish", "only fish")
    assert [w for w, on in zip(visual.where, visual.chosen()) if on] == [(False, False, False, True)]
    ask(stage, "venn diagram with 4 sets", "in exactly three")
    assert "exactly three" in stage.visual.meaning()[1]


# ---- Functions, equations and curves --------------------------------------------

@pytest.mark.parametrize("requests, count", [
    (["plot sin x", "add another function"], 2), (["plot sin x", "add another function", "add a third function"], 3), (["plot sin x and cos x", "add 3 more functions"], 5), (["plot sin x", "add cos x", "add x^2", "add x^3", "add x", "add e^x", "add ln x", "add 1/x"], 8),
    (["plot sin x and cos x", "and x^2"], 3), (["plot sin x and cos x", "add x^2", "remove cos x"], 2), (["plot sin x, cos x and x^2", "remove the last one"], 2), (["plot sin x, cos x and x^2", "remove the yellow curve"], 2), (["plot sin x, cos x and x^2", "remove the first function"], 2),
    (["plot sin x and cos x", "make it 4 functions"], 4)])
def test_functions(stage, requests, count):
    assert len({f.expr for f in ask(stage, *requests).all}) == count


def test_removing_the_right_function(stage):
    x = sp.Symbol("x", real=True)
    left = [str(f.expr) for f in ask(stage, "plot sin x, cos x and x^2", "remove cos x").all]
    assert left == ["sin(x)", "x**2"], x
    assert ask(stage, "plot sin x and cos x", "remove g").kind == "plot"


@pytest.mark.parametrize("requests, count", [
    (["x^2 + y^2 = 9", "add x^2 + y^2 = 4", "add x^2 + y^2 = 1"], 3), (["x^2 + y^2 = 9", "add another curve", "add another equation"], 3), (["y > x^2", "add y < 4", "add x > 0"], 3), (["x^2 + y^2 = 9", "add y = x"], 2), (["plot x^2", "add x^2 + y^2 = 4"], 2), (["plot x^2", "add y < 3"], 2),
    (["x^2 + y^2 = 9", "add x^2 + y^2 = 4", "remove x^2 + y^2 = 9"], 1)])
def test_equations(stage, requests, count):
    assert len(ask(stage, *requests).rules) == count


@pytest.mark.parametrize("requests, others", [(["r = 1 + cos t", "add r = 2"], 1), (["cardioid", "add another curve", "add another curve"], 2), (["x = cos 3t, y = sin 2t", "add x = t, y = t^2"], 1), (["cardioid", "add r = 2", "remove the last curve"], 0), (["cardioid", "add r = 2", "remove the first curve"], 0)])
def test_traced_curves(stage, requests, others):
    visual = ask(stage, *requests)
    assert len(visual.others) == others == sum(len(s.get_points()) > 0 for s in visual.besides)


# ---- Vectors, numbers and the rest -----------------------------------------------

@pytest.mark.parametrize("requests, tips", [
    (["vectors (3,1) and (1,2)", "add (2,2)"], [(3, 1), (1, 2), (2, 2)]), (["vector (3,1)", "add (0,2)"], [(3, 1), (0, 2)]), (["vectors (3,1), (1,2) and (0,-2)"], [(3, 1), (1, 2), (0, -2)]), (["vectors (3,1) and (1,2)", "add (2,2)", "remove v"], [(3, 1), (2, 2)]),
    (["vectors (1,0,0) and (0,1,0)", "add (0,0,2)"], [(1, 0, 0), (0, 1, 0), (0, 0, 2)]), (["vectors (3,1) and (1,2)", "add (2,2)", "double w"], [(3, 1), (1, 2), (4, 4)]), (["vectors (3,1) and (1,2)", "add (2,2)", "set the x of w to 5"], [(3, 1), (1, 2), (5, 2)]),
    (["vectors (3,1) and (1,2)", "add (2,2)", "double the third vector"], [(3, 1), (1, 2), (4, 4)]), (["vectors (3,1) and (1,2)", "add (2,2)", "undo"], [(3, 1), (1, 2)])])
def test_vectors(stage, requests, tips):
    assert np.allclose([t.target for t in ask(stage, *requests).tips], tips)


def test_sum_of_many(stage):
    for start, more in (("vectors (3,1) and (1,2)", "add (-1,2)"), ("vectors (1,0,0) and (0,1,0)", "add (0,0,2)")):
        visual = ask(stage, start, more, "set scale c to 2")
        scales = [s.target for s in visual.scales]
        assert scales[2] == 2 and np.allclose(visual.total(False), sum(s * t.target for s, t in zip(scales, visual.tips)))
    assert any("volume of the box = 2" in line for line in visual.readout())


def test_vectors_refused_plainly(stage):
    ask(stage, "vectors (3,1) and (1,2)", "add 2 more vectors", "add another vector", fails=True)
    assert "up to 4" in stage.message
    ask(stage, "vectors (3,1) and (1,2)", "add (1,2,3)", fails=True)
    assert "2 numbers" in stage.message


def test_products_still_take_two(stage):
    assert len(ask(stage, "vectors (3,1) and (1,2)", "dot product").tips) == 2
    assert len(ask(stage, "3d vectors", "add another vector", "cross product").tips) == 2


@pytest.mark.parametrize("requests, check", [
    (["number line with points at 1 and 2", "add 5", "add another point"], lambda v: len(v.points) == 4), (["x < -1", "add x > 3"], lambda v: len(v.stretches) == 2), (["number line with points at 1, 2 and 5", "remove 2"], lambda v: [p.target[0] for p in v.points] == [1, 5]),
    (["complex number 3 + 2i", "add 1 - i", "add another number"], lambda v: len(v.points) == 3), (["complex number 3 + 2i", "add 1 - i", "remove 3 + 2i"], lambda v: tuple(v.points[0].target) == (1, -1)),
    (["bar graph of apples 5 and pears 3", "add another bar", "add another bar"], lambda v: len(v.numbers) == 4), (["pie chart of 3, 5 and 10", "add another slice"], lambda v: len(v.numbers) == 4),
    (["circle", "add a square", "add a triangle", "add a hexagon", "add a pentagon"], lambda v: len(v.shape.members) == 5), (["cube", "add a sphere", "add a cone", "add a cylinder"], lambda v: len(v.shape.members) == 4 == len(v.bodies)),
    (["tree diagram", "add another stage"], lambda v: v.sizes() == (3, 2, 2, 2)), (["tree diagram", "add 3 belts"], lambda v: v.sizes() == (3, 2, 2, 3) and v.names[-1] == "belts"), (["tree diagram", "remove hats"], lambda v: v.sizes() == (3, 2)), (["tree diagram", "add 3 hats"], lambda v: v.sizes() == (3, 2, 5)),
    (["inclusion exclusion", "at 5"], lambda v: v.divisors == (2, 3, 5)),  # how "add 5" is often heard
    (["inclusion exclusion", "add 5", "add 7", "add another set"], lambda v: v.divisors == (2, 3, 5, 7, 11)), (["divisible by 2, 3, 5 or 7", "remove 3"], lambda v: v.divisors == (2, 5, 7))])
def test_the_rest(stage, requests, check):
    assert check(ask(stage, *requests))


@pytest.mark.parametrize("divisors", [(2, 3, 5, 7), (2, 3, 5, 7, 11), (4, 6, 9, 10)])
def test_inclusion_and_exclusion_of_many(stage, divisors):
    visual = ask(stage, f"divisible by {', '.join(map(str, divisors[:-1]))} or {divisors[-1]} up to 300")
    right = sum(any(n % d == 0 for d in divisors) for n in range(1, 301))
    assert f"= {right}" in visual.formulas()[0] and eval(visual.formulas()[1].strip("= ")) == right
    assert region_counts(300, divisors) == visual.counts


def test_drawings_and_view_stay(stage):
    ask(stage, "plot sin x", "add a point at x = 1", "highlight the curve")
    stage.use_tool("marker")
    stage.on_mouse_press(np.array([-5, 0, 0.0]), 1, 0)
    for k in range(6):
        stage.on_mouse_drag(np.array([-5 + 0.2 * k, 0.1 * k, 0]), np.zeros(3), 1, 0)
    stage.on_mouse_release(np.zeros(3), 1, 0)
    stage.use_tool("pointer")
    for request in ("zoom in", "add another function", "add x^2"):
        stage.submit(request)
        for _ in range(20):
            stage.update_mobjects(1 / 20)
    view = stage.visual.plane.remember()
    assert len(stage.visual.ink.lines) == 1 and len(stage.visual.markup.items) == 2 and len(stage.visual.all) == 3
    stage.submit("add x/2")
    stage.update_mobjects(1 / 20)
    assert np.allclose(np.array(stage.visual.plane.remember(), float), np.array(view, float))
    for left in (3, 2):
        stage.submit("undo")
        stage.update_mobjects(1 / 20)
        assert len(stage.visual.all) == left and len(stage.visual.ink.lines) == 1


@pytest.mark.parametrize("request_", ["add a point at x = 2", "add a boundary at x = 1", "add the grid", "highlight the curve", "show me another function", "double it", "add 2 to u", "zoom in", "taylor series"])
def test_other_requests_are_left_alone(request_):
    change = read_change(request_, r"(?:functions?|curves?|vectors?)")
    assert change is None or not change.named and change.rest


def test_grown_ones_can_be_saved(stage):
    import json

    from mathaide import saving
    for requests in (["venn diagram of cats and dogs", "add birds", "add fish", "only fish"], ["cardioid", "add r = 2"], ["vectors (3,1) and (1,2)", "add (2,2)"], ["3d vectors", "add another vector"], ["plot sin x", "add cos x", "add x^2"], ["y > x^2", "add y < 4"],
                     ["circle", "add a square", "add a triangle", "add a hexagon"], ["divisible by 2 or 3", "add 5", "add 7"], ["x < -1", "add x > 3", "add 5"], ["complex number 3 + 2i", "add 1 - i"], ["tree diagram", "add 3 belts"]):
        before = ask(stage, *requests)
        after = saving.decode_visual(json.loads(json.dumps(saving.encode_visual(before))), stage.prepare)
        assert after.formulas() == before.formulas() and after.readout() == before.readout(), requests
