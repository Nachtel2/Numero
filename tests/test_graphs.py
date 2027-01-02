"""Graphs beyond one function of x: read from words, drawn, and checked against the maths."""
import numpy as np
import pytest
import sympy as sp

from mathaide import style
from mathaide.analysis import x
from mathaide.graphs import y
from mathaide.request import parse
from mathaide.stage import Stage
from mathaide.visuals import VISUALS, visual_for
from mathaide.voice.codeword import after_codeword
from mathaide.voice.spoken import is_request, tidy

KINDS = "several piecewise parametric polar implicit contour surface spacecurve field slopes complex numberline venn fractal".split()


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def run(stage, frames=40):
    for _ in range(frames):
        stage.update_mobjects(1 / 30)


def ask(stage, *requests, frames=40, fails=False):
    stage.clear()
    stage.setup()
    for request in requests:
        stage.submit(request)
        run(stage, frames)
        assert fails or not stage.message, f"{request}: {stage.message}"
    return stage.visual


def picture(stage):
    stage.update_frame(force_draw=True)
    return np.asarray(stage.get_image().convert("RGB")).astype(int)


# ---- Reading ----------------------------------------------------------------

@pytest.mark.parametrize("words, kind", [
    ("plot sin x and cos x", "several"), ("graph x, x^2 and x^3", "several"), ("area between x^2 and x + 2", "several"), ("where do x^2 and x + 2 intersect", "several"),
    ("x^2 if x < 0, x + 1 otherwise", "piecewise"), ("show me a piecewise function", "piecewise"), ("x = cos 3t, y = sin 2t", "parametric"), ("cycloid", "parametric"), ("heart curve", "parametric"),
    ("r = 1 + cos theta", "polar"), ("cardioid", "polar"), ("rose with 8 petals", "polar"), ("polar graph", "polar"), ("x^2 + y^2 = 9", "implicit"), ("y > x^2 and y < 4", "implicit"), ("elliptic curve", "implicit"),
    ("contour map", "contour"), ("contour plot of x^2 + y^2", "contour"), ("level curves of x y", "contour"), ("z = x^2 - y^2", "surface"), ("saddle", "surface"), ("mobius strip", "surface"), ("3d graph of sin x cos y", "surface"),
    ("helix", "spacecurve"), ("(cos t, sin t, t/4)", "spacecurve"), ("vector field", "field"), ("vector field (-y, x)", "field"), ("3d vector field", "field"), ("gradient field of x^2 + y^2", "field"),
    ("slope field dy/dx = x - y", "slopes"), ("direction field", "slopes"), ("f(z) = z^2", "complex"), ("complex number 3 + 2i", "complex"), ("f of z equals z squared", "complex"), ("x is greater than 3", "numberline"), ("5th roots of unity", "complex"),
    ("x < -1 or x >= 3", "numberline"), ("number line", "numberline"), ("venn diagram", "venn"), ("a union b", "venn"), ("mandelbrot set", "fractal"), ("julia set", "fractal"), ("newton's fractal", "fractal"),
])
def test_reads(words, kind):
    assert parse(words).kind == kind


@pytest.mark.parametrize("words, kind", [
    ("plot x^2", "plot"), ("taylor series of sin x", "taylor"), ("vectors (3,1) and (1,2)", "vector"), ("a circle and a square", "shape"), ("hypothesis test with z = 1.7", "test"), ("tangent line of x^2 at 1", "tangent"),
    ("a 3d vector", "vector"), ("draw a cone", "shape"), ("scatter plot", "scatter"), ("normal distribution", "distribution"), ("matrix [[2,1],[1,2]]", "matrix"), ("limit of sin(x)/x as x approaches 0", "limit"),
])
def test_leaves_the_rest_alone(words, kind):
    assert parse(words).kind == kind


@pytest.mark.parametrize("kind", KINDS)
def test_every_example_draws(stage, kind):
    stage.clear()
    stage.setup()
    empty = picture(stage)
    for example in VISUALS[kind].examples:
        stage.show_visual(visual_for(kind, example)(dict(example)))
        run(stage, 45)
        seen = picture(stage)
        assert (np.abs(seen - empty).sum(axis=2) > 40).mean() > 0.005, example
        written = " ".join([*stage.visual.formulas(), *stage.visual.readout()])
        assert "nan" not in written and "inf" not in written.replace(r"\infty", ""), written


# ---- Several functions, and pieces ------------------------------------------

def test_crossings_and_area(stage):
    visual = ask(stage, "area between x^2 and x + 2")
    assert sorted((round(a, 6), round(b, 6)) for a, b, _ in visual.meet) == [(-1, 1), (2, 4)]
    assert visual.area() == pytest.approx(4.5, abs=1e-4)


def test_a_pole_is_not_a_crossing(stage):
    assert all(abs(np.tan(a) ** 2 - 1) < 1e-4 for a, _, _ in ask(stage, "plot tan x and cot x").meet)


def test_adding_functions(stage):
    visual = ask(stage, "plot sin x", "add cos x", "add x/2")
    assert visual.kind == "several" and [f.expr for f in visual.all] == [sp.sin(x), sp.cos(x), x / 2]


def test_too_many_functions(stage):
    ask(stage, "plot x and x^2", *[f"add x^{n}" for n in range(3, 11)], fails=True, frames=3)
    assert "up to" in stage.message


def test_a_function_after_several_stands_alone(stage):
    assert ask(stage, "plot sin x and cos x", "plot x^2").kind == "plot"


def test_ends_of_pieces(stage):
    visual = ask(stage, "x^2 if x < 1, 3 - x otherwise")
    assert visual.breaks == [1.0] and visual.ends(1.0) == pytest.approx((1, 2, 2), abs=1e-5)


# ---- Curves -----------------------------------------------------------------

def test_lengths(stage):
    def length(visual):
        return np.hypot(np.diff(visual.xs), np.diff(visual.ys)).sum()
    assert length(ask(stage, "r = 1 + cos theta")) == pytest.approx(8, rel=1e-3)
    assert length(ask(stage, "x = 2 cos t, y = 2 sin t")) == pytest.approx(4 * np.pi, rel=1e-3)


def test_a_rose_closes(stage):
    visual = ask(stage, "r = cos(theta/2)")
    assert (visual.xs[0], visual.ys[0]) == pytest.approx((visual.xs[-1], visual.ys[-1]), abs=1e-6) and visual.ts[-1] == pytest.approx(4 * np.pi)


def test_motion(stage):
    visual = ask(stage, "cardioid", "pause", "set theta to 2")
    assert visual.t.value == pytest.approx(2, abs=0.01)
    run(stage)
    assert visual.t.value == pytest.approx(2, abs=0.01)
    stage.submit("play")
    run(stage, 5)
    assert visual.t.value > 2.05


@pytest.mark.parametrize("words", ["parametric curve", "helix"])
def test_velocity(stage, words):
    visual = ask(stage, words, "show the velocity")
    assert visual.arrow.value is True
    at = np.array(1.0)
    parts, slopes = (visual.components, visual.slopes) if words == "helix" else ((visual.x, visual.y), (visual.dx, visual.dy))
    for part, slope in zip(parts, slopes):
        assert float(slope(at)) == pytest.approx(float(part(1 + 1e-6) - part(1 - 1e-6)) / 2e-6, abs=1e-5)


# ---- Equations and heights --------------------------------------------------

def on_plane(visual, stroke):
    points = np.concatenate([stroke.get_points()[0::2]])
    return np.array([visual.plane.to_maths(p) for p in points])


def test_points_satisfy_the_equation(stage):
    visual = ask(stage, "x^2 + y^2 = 9")
    assert np.hypot(*on_plane(visual, visual.curves[0]).T) == pytest.approx(3, abs=0.02)
    stage.submit("make the right side 4")
    run(stage, 60)
    assert np.hypot(*on_plane(visual, visual.curves[0]).T) == pytest.approx(2, abs=0.02)


def test_poles_are_not_solutions(stage):
    visual = ask(stage, "tan(x) = y^3")
    at = on_plane(visual, visual.curves[0])
    assert np.abs(np.arctan(at[:, 1] ** 3) - np.arctan(np.tan(at[:, 0]))).max() < 0.35


def test_squared_equation_is_still_seen(stage):
    assert not ask(stage, "(x - y)^2 = 0").empty


def test_impossible_equation(stage):
    assert "no points" in " ".join(ask(stage, "x^2 + y^2 = -1").readout())


def test_region(stage):
    visual = ask(stage, "y > x^2 and y < 1")
    at = on_plane(visual, visual.filled)
    assert (at[:, 1] >= at[:, 0] ** 2 - 0.03).all() and (at[:, 1] <= 1.03).all()


@pytest.mark.parametrize("words, name", [("x^2 + y^2 = 4", "circle"), ("x^2/4 + y^2 = 1", "ellipse"), ("x^2 - y^2 = 1", "hyperbola"), ("x y = 1", "hyperbola")])
def test_conics(stage, words, name):
    assert name in ask(stage, words).conic()


def test_gradient_is_steepest(stage):
    visual = ask(stage, "contour map of x^2 y")
    a, b = visual.at.target
    assert (float(visual.fx(a, b)), float(visual.fy(a, b))) == pytest.approx((2 * a * b, a * a))


def test_same_heights_every_way(stage):
    visual = ask(stage, "z = x^2 y", "show the contour map")
    assert visual.kind == "contour" and visual.asked["height"].equals(x**2 * y)
    stage.submit("show the gradient field")
    run(stage)
    assert stage.visual.kind == "field" and [part.expr for part in stage.visual.components] == [2 * x * y, x**2]
    stage.submit("show it as a surface")
    run(stage)
    assert stage.visual.kind == "surface" and stage.visual.f.expr.equals(x**2 * y)


def test_surface_views(stage):
    visual = ask(stage, "z = x^2 + y^2", "show the tangent plane")
    assert visual.show.value == "tangent"
    stage.submit("show the level curve")
    run(stage)
    stage.submit("slice at 4")
    run(stage, 60)
    assert visual.show.value == "level" and visual.cut.value == pytest.approx(4, abs=0.1)


@pytest.mark.parametrize("request_", ["paraboloid", "saddle", "egg box", "z = sin(x) y"])
def test_dragging_the_height_shows_the_cut(stage, request_):
    visual = ask(stage, request_)
    left, right = style.SIDE[:2]
    for share in (0.3, 0.7):
        point = np.array([left + share * (right - left), visual.cut.row, 0.0])
        stage.on_mouse_press(point, 1, 0)
        stage.on_mouse_drag(point, np.zeros(3), 1, 0)
        stage.on_mouse_release(point, 1, 0)
        run(stage)
        assert visual.show.value == "level" and len(visual.slice.get_points())
        drawn = visual.slice.get_points()[:, 2] * visual.plane.scale.value / visual.stretch
        assert np.median(drawn) == pytest.approx(visual.cut.target, abs=0.1) and visual.cut.target == pytest.approx(visual.cut.low + share * (visual.cut.high - visual.cut.low), abs=0.1)


@pytest.mark.parametrize("requests, a, b", [
    (["paraboloid"], 0.25, 0.25), (["paraboloid", "set a to 1"], 1, 0.25), (["paraboloid", "set a to 1 and b to 0.5"], 1, 0.5), (["paraboloid", "make b -0.5"], 0.25, -0.5), (["paraboloid", "double a"], 0.5, 0.25), (["paraboloid", "set a and b to 2"], 2, 2),
    (["paraboloid", "make it steeper"], 0.375, 0.375), (["paraboloid", "make the paraboloid wider"], 0.125, 0.125), (["paraboloid", "make it narrower along y"], 0.25, 0.375), (["paraboloid", "make it flatter in the x direction"], 0.125, 0.25), (["paraboloid", "set a to 0 and b to 0"], 0, 0),
    (["paraboloid with a = 1 and b = 2"], 1, 2), (["saddle", "set the second value to 1"], 0.25, 1), (["z = 4 - x^2 - 3y^2"], -1, -3), (["paraboloid", "set a to 1", "undo"], 0.25, 0.25), (["paraboloid", "set a to 1", "reset"], 0.25, 0.25)])
def test_two_values_of_a_paraboloid(stage, requests, a, b):
    visual = ask(stage, *requests, frames=60)
    assert [s.target for s in visual.sizes] == pytest.approx([a, b])
    at = visual.trimmed
    assert at[..., 2] == pytest.approx(visual.squares.c + a * at[..., 0] ** 2 + b * at[..., 1] ** 2, abs=1e-3)
    assert np.abs(at[..., 2] - visual.squares.c).max() <= visual.limit + 1e-6  # never out of the box
    assert all(np.isfinite(visual.sheet.data[key]).all() for key in ("point", "du_point", "dv_point")) and np.isfinite(visual.mesh.get_points()).all()


def test_other_views_follow_the_two_values(stage):
    visual = ask(stage, "paraboloid", "set a to 1 and b to 0.5", "show the tangent plane")
    assert float(visual.fx(1, 1)) == 2 and float(visual.fy(1, 1)) == 1
    stage.submit("show the contour map")
    run(stage)
    assert stage.visual.kind == "contour" and stage.visual.asked["height"].equals(x**2 + y**2 / 2)
    assert not hasattr(ask(stage, "egg box"), "sizes")


def test_a_changed_paraboloid_is_saved(stage):
    import json
    before = ask(stage, "paraboloid", "set a to 1.3", "slice at 2")
    after = stage.unpacked(json.loads(json.dumps(stage.packed())))[0][0].visual
    assert [s.target for s in after.sizes] == [1.3, 0.25] and after.show.value == "level"
    assert after.sheet.data["point"] == pytest.approx(before.sheet.data["point"], abs=0.01) and after.formulas() == before.formulas()


def test_poles_leave_holes_in_a_surface(stage):
    visual = ask(stage, "z = 1/(x y)")
    assert not visual.shown.all() and np.isfinite(visual.sheet.data["point"]).all()


def test_mobius_strip_has_one_side(stage):
    visual = ask(stage, "mobius strip")
    first, last = visual.place[0], visual.place[-1]
    assert first == pytest.approx(last[::-1], abs=1e-6)


# ---- Fields -----------------------------------------------------------------

def test_path_goes_round(stage):
    visual = ask(stage, "vector field (-y, x)")
    assert np.hypot(*on_plane(visual, visual.track).T) == pytest.approx(np.sqrt(5), abs=0.02)


def test_solution_curve(stage):
    visual = ask(stage, "slope field dy/dx = x - y")
    at = on_plane(visual, visual.track)
    assert at[:, 1] == pytest.approx(at[:, 0] - 1 + 2 * np.exp(-at[:, 0]), abs=0.03)
    assert len(at) > 40


def test_solution_stops_where_it_must(stage):
    visual = ask(stage, "slope field dy/dx = -x/y through (0, 2)")
    at = on_plane(visual, visual.track)
    assert np.hypot(*at.T) == pytest.approx(2, abs=0.05)


def test_flow_and_arrows(stage):
    visual = ask(stage, "vector field", "only arrows")
    assert visual.show.value == "arrows"
    stage.submit("hide the arrows")
    run(stage)
    assert visual.show.value == "flow"


def test_arrows_stay_inside(stage):
    visual = ask(stage, "vector field (x, y)", "only arrows")
    points = visual.arrows.get_points()
    plane = visual.plane
    assert points[:, 0].min() > plane.left - 0.05 and points[:, 0].max() < plane.right + 0.05 and points[:, 1].max() < plane.top + 0.05


def test_field_changing_with_time(stage):
    assert ask(stage, "vector field that changes with time").changing


# ---- The complex plane, lines, sets, fractals -------------------------------

def test_complex_map(stage):
    visual = ask(stage, "f(z) = z^2", frames=200)
    assert visual.run(np.array([1 + 2j]))[0] == pytest.approx(-3 + 4j) and visual.progress.value == pytest.approx(1, abs=1e-3)


def test_branch_cut_is_a_gap(stage):
    visual = ask(stage, "f(z) = sqrt(z)")
    assert any(torn.any() for _, _, torn in visual.images)


def test_roots_of_unity(stage):
    roots = np.array(ask(stage, "5th roots of unity").numbers)
    assert len(roots) == 5 and roots**5 == pytest.approx(np.ones(5))


@pytest.mark.parametrize("words, answer", [
    ("x < -1 or x >= 3", r"(-\infty,\ -1)\ \cup\ [3,\ \infty)"), ("-1 < x <= 3", r"(-1,\ 3]"), ("x^2 >= 4", r"(-\infty,\ -2]\ \cup\ [2,\ \infty)"), ("abs(x) < 3", r"(-3,\ 3)"), ("2x + 1 > 5", r"(2,\ \infty)"),
])
def test_inequalities(stage, words, answer):
    assert ask(stage, words).formulas()[1] == answer


def test_no_solutions(stage):
    assert "no numbers" in " ".join(ask(stage, "x^2 < -1").readout())


def test_points_on_a_line(stage):
    visual = ask(stage, "number line with points at 1, 2 and 5", "add a point at 3", "highlight the points")
    assert [p.target[0] for p in visual.points] == [1, 2, 5] and len(visual.markup.items) == 2


@pytest.mark.parametrize("words, chosen", [
    ("a union b", {"a", "b", "ab"}), ("a intersect b", {"ab"}), ("a minus b", {"a"}), ("not a", {"", "b"}), ("symmetric difference", {"a", "b"}), ("neither", {""}),
])
def test_sets(stage, words, chosen):
    visual = ask(stage, "venn diagram", words)
    assert {"".join(n for n, yes in zip("ab", inside) if yes) for inside, on in zip(visual.where, visual.chosen()) if on} == chosen


def test_naming_sets(stage):
    visual = ask(stage, "venn diagram of cats, dogs and birds", "shade only cats", "highlight the intersection", "undo")
    assert visual.sets == ["Cats", "Dogs", "Birds"]
    assert [inside for inside, on in zip(visual.where, visual.chosen()) if on] == [(True, False, False)]


def test_clicking_a_set(stage):
    visual = ask(stage, "venn diagram")
    before = visual.chosen()
    visual.grab(np.append(visual.plane.to_screen(-2.0, 0)[0], 0))
    assert visual.chosen() != before
    stage.submit("undo")
    run(stage, 3)
    assert visual.chosen() == before


def test_mandelbrot_colours(stage):
    visual = ask(stage, "mandelbrot set")
    image, plane = picture(stage), visual.plane

    def colour(a, b):
        spot = plane.to_screen(a, b)[0]
        return image[int((4 - spot[1]) / 8 * 270), int((spot[0] + 7.111) / 14.222 * 480)]
    assert colour(-1.0, 0.1).sum() < 30 < colour(1.2, 0.9).sum()  # in the set, and well outside
    assert len(visual.steps_from(0.5 + 0.5j)) < 10 < len(visual.steps_from(-1 + 0j))


def test_newton_roots(stage):
    roots = sorted((complex(*p.target) for p in ask(stage, "newton's fractal of z^3 - 8").points), key=lambda r: r.imag)
    assert np.array(roots) ** 3 == pytest.approx(np.full(3, 8))


# ---- By hand ----------------------------------------------------------------

@pytest.mark.parametrize("words", ["contour map", "vector field", "slope field", "f(z) = z^2", "complex number 3 + 2i", "number line with points at 1 and 4", "julia set", "newton's fractal"])
def test_dragging(stage, words):
    visual = ask(stage, words)
    handle = visual.handles[0]
    before = tuple(visual.points[0].target)
    held = visual.grab(np.append(handle.position, 0))
    assert held is not None
    held.drag(np.append(handle.position + [0.7, 0.0], 0))
    run(stage)
    assert visual.points[0].target[0] > before[0] and np.allclose(visual.points[0].value, visual.points[0].target, atol=1e-2)


def test_zooming_keeps_up(stage):
    for words in ("x^2 + y^2 = 9", "contour map", "vector field", "mandelbrot set", "cardioid", "f(z) = z^2"):
        visual = ask(stage, words, "zoom in", "zoom out", "undo")
        assert visual.plane.x1 > visual.plane.x0


@pytest.mark.parametrize("words", ["highlight the curve", "highlight the crossings in green", "highlight the second function"])
def test_highlighting(stage, words):
    assert len(ask(stage, "sin x and cos x", words).markup.items) == 1


def test_nothing_to_highlight(stage):
    ask(stage, "saddle", "highlight the hypotenuse", fails=True)
    assert "Try: ." not in stage.message and "hypotenuse" in stage.message


@pytest.mark.parametrize("words", ["surface z = foo(x, y)", "z = log(-1 - x^2 - y^2)", "newton's fractal of sin z"])
def test_says_what_is_wrong(stage, words):
    ask(stage, words, fails=True)
    assert stage.message and "Something went wrong" not in stage.message




@pytest.mark.parametrize("heard, meant", [
    ("Numopolar graph.", "polar graph"), ("Numovan diagram.", "venn diagram"), ("Numomobius strip.", "mobius strip"), ("Numero, Mandel brought set.", "mandelbrot set"), ("Numero, x is greater than 3.", "x is greater than 3"),
    ("Numero slope feel.", "slope field"), ("Numero, a cardiolid.", "a cardioid"),
])
def test_heard(heard, meant):
    said = tidy(after_codeword(heard, "Numero")[1])
    assert said == meant and is_request(said)


@pytest.mark.parametrize("heard", ["Numerology is fun.", "Numerators go on top.", "Numbering the axes.", "Numeracy matters.", "Newmarket is a town."])
def test_not_the_codeword(heard):
    assert after_codeword(heard, "Numero") is None


def test_more_sets(stage):
    visual = ask(stage, "venn diagram", "make it 3 sets", "only c")
    assert [inside for inside, on in zip(visual.where, visual.chosen()) if on] == [(False, False, True)]


def test_flat_and_back(stage):
    assert ask(stage, "z = x y", "make it 2d").kind == "contour" and ask(stage, "contour map of x y", "make it 3d").kind == "surface"


def test_just_the_curves(stage):
    assert ask(stage, "sin x and cos x", "just the curves").show.value == "curves"
