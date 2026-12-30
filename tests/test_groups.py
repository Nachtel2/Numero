"""Several shapes at once: how they fit, asking for them, and changing them."""
import numpy as np
import pytest
from scipy.optimize import minimize

from mathaide.groups import WIDE, fit, largest, place, points_of, stretch
from mathaide.shapes import SHAPES, SOLID
from mathaide.stage import Stage


@pytest.fixture(scope="module")
def stage():
    stage = Stage(camera_config=dict(resolution=(320, 180)))
    stage.debug = False
    return stage


def say(stage, *requests, frames=1):
    stage.clear()
    stage.setup()
    for request in requests:
        stage.submit(request)
        for _ in range(frames):
            stage.update_mobjects(1 / 60)
    return stage.visual


def default(shape):
    return {key: dim.value for key, dim in shape.dims.items()}


def size(shape, d):
    return shape.volume(d) if shape.solid else shape.area(d)


def sticks_out(shape, d, points) -> float:
    """How far points lie outside a shape, worked out straight from what the shape is."""
    x, y = points[:, 0], points[:, 1]
    z = points[:, 2] if points.shape[1] == 3 else None
    around = np.hypot(x, y)
    if shape.name == "circle":
        return (around - d["radius"]).max()
    if shape.name == "ellipse":
        return (np.hypot(x / d["across"], y / d["up"]) - 1).max()
    if shape.name == "sphere":
        return (np.linalg.norm(points - [0, 0, d["radius"]], axis=1) - d["radius"]).max()
    if shape.name in ("cylinder", "cone"):
        allowed = d["radius"] * (1 if shape.name == "cylinder" else 1 - z / d["height"])
        return max((around - allowed).max(), -z.min(), (z - d["height"]).max())
    if shape.name in ("cube", "box"):
        w, l, h = shape.whd(d)
        return max((abs(x) - w / 2).max(), (abs(y) - l / 2).max(), -z.min(), (z - h).max())
    if shape.solid:  # prisms and pyramids: their cross-section at each height
        tall = shape.tall(d)
        shrink = 1 - z / tall if shape.name in ("pyramid", "tetrahedron") else np.ones(len(z))
        turns = -np.pi / 2 + 2 * np.pi * np.arange(shape.n) / shape.n
        inner = d["side"] / (2 * np.tan(np.pi / shape.n))
        walls = max((x * np.cos(t) + y * np.sin(t) - inner * shrink).max() for t in turns)
        return max(walls, -z.min(), (z - tall).max())
    corners = shape.outline(d)
    ends = np.roll(corners, -1, axis=0)
    return max((-((b - a)[0] * (y - a[1]) - (b - a)[1] * (x - a[0])) / np.hypot(*(b - a))).max() for a, b in zip(corners, ends))


def surface_points(shape, d):
    """Points on the shape, close enough together that any poking out shows."""
    if shape.name == "sphere":
        a, t = np.meshgrid(np.linspace(0, np.pi, 91), np.linspace(0, 2 * np.pi, 91))
        return d["radius"] * np.column_stack([(np.sin(a) * np.cos(t)).ravel(), (np.sin(a) * np.sin(t)).ravel(), (1 - np.cos(a)).ravel()])
    if shape.name == "torus":
        a, t = (v.ravel() for v in np.meshgrid(np.linspace(0, 2 * np.pi, 91), np.linspace(0, 2 * np.pi, 91)))
        r = d["ring"] + d["tube"] * np.cos(a)
        return np.column_stack([r * np.cos(t), r * np.sin(t), d["tube"] * (1 + np.sin(a))])
    return points_of(shape, d)


FLATS = ["triangle", "circle", "rectangle", "square", "ellipse", "parallelogram", "trapezoid", "rhombus", "polygon"]
OUTER = [n for n in SOLID if n != "torus"]
PAIRS = [(a, b) for a in FLATS for b in FLATS] + [(a, b) for a in SOLID for b in OUTER]


@pytest.mark.parametrize("inner, outer", PAIRS)
def test_the_inner_shape_fits_and_touches(inner, outer):
    a, b = SHAPES[inner](), SHAPES[outer]()
    do = default(b)
    da = largest(a, default(a), b, do)
    at = place(a, da, b, do)
    scale = np.abs(points_of(b, do)).max()
    assert sticks_out(b, do, surface_points(a, da) + at) < 2e-5 * scale
    bigger = a.grown(da, 1.01)
    assert fit(a, bigger, b, do) == pytest.approx(1 / 1.01, abs=1e-6)
    # Try hard to place the slightly bigger one anywhere at all: it always pokes out.
    pts = surface_points(a, bigger)

    def worst(t):
        return sticks_out(b, do, pts + ([0, 0, t[0]] if a.solid else t))
    starts = [at[2:] if a.solid else at] + [(at[2:] if a.solid else at) + s * scale for s in (-0.05, 0.05)]
    assert min(minimize(worst, s, method="Nelder-Mead", options=dict(maxiter=150)).fun for s in starts) > 1e-4 * scale


@pytest.mark.parametrize("inner, outer, share", [
    ("circle", "square", np.pi / 4), ("square", "circle", 2 / np.pi), ("triangle", "circle", 3 * np.sqrt(3) / (4 * np.pi)), ("rectangle", "triangle", 1 / 2),
    ("ellipse", "triangle", None), ("ellipse", "rectangle", np.pi / 4), ("rhombus", "rectangle", 1 / 2), ("rectangle", "ellipse", 2 / np.pi),
    ("cone", "cylinder", 1 / 3), ("sphere", "cube", np.pi / 6), ("cylinder", "cone", 4 / 9), ("cone", "sphere", 8 / 27), ("cylinder", "sphere", 1 / np.sqrt(3)),
    ("pyramid", "cube", 1 / 3), ("cylinder", "cube", np.pi / 4), ("cube", "sphere", 2 / (np.pi * np.sqrt(3))), ("box", "sphere", 2 / (np.pi * np.sqrt(3)))])
def test_known_shares(inner, outer, share):
    a, b = SHAPES[inner](), SHAPES[outer]()
    do = default(b)
    if inner == "ellipse" and outer == "triangle":
        do, share = {"base": 4.0, "height": 3.0, "top": 2.0}, np.pi / (3 * np.sqrt(3))
    da = largest(a, default(a), b, do)
    assert size(a, da) / size(b, do) == pytest.approx(share, rel=1e-5)


@pytest.mark.parametrize("inner, outer", [("rectangle", "circle"), ("rectangle", "ellipse"), ("cylinder", "sphere"), ("cone", "sphere"), ("cylinder", "cone"),
                                          ("prism", "cone"), ("pyramid", "sphere"), ("cylinder", "pyramid"), ("rhombus", "ellipse")])
def test_no_other_proportions_do_better(inner, outer):
    a, b = SHAPES[inner](), SHAPES[outer]()
    do = default(b)
    best = largest(a, default(a), b, do)
    for squash in (0.9, 0.97, 0.99, 1.01, 1.03, 1.1):
        other = stretch(a, best, squash, 1)
        assert size(a, a.grown(other, fit(a, other, b, do))) <= size(a, best) * (1 + 1e-6)


def test_placing_does_not_depend_on_what_came_before():
    circle, triangle = SHAPES["circle"](), SHAPES["triangle"]()
    want = {"base": 2.0, "height": 1.0, "top": 0.4}
    first = place(triangle, want, circle, {"radius": 2.0})
    for top in (-3.0, 5.0, 1.0):
        place(triangle, {"base": 1.0, "height": 1.5, "top": top}, circle, {"radius": 4.0})
        assert np.allclose(place(triangle, want | {"base": 2.0 + 1e-9}, circle, {"radius": 2.0}), first, atol=1e-6)


# ---- Asking -----------------------------------------------------------------

@pytest.mark.parametrize("said, names, inside", [
    ("a circle inside a square", "square circle", True), ("a square with a circle in it", "square circle", True), ("a circle around a square", "circle square", True),
    ("a square with a circle around it", "circle square", True), ("a circle inscribed in a triangle", "triangle circle", True),
    ("put a cone inside a cylinder", "cylinder cone", True), ("a cone and a sphere inside a cylinder", "cylinder cone sphere", True),
    ("a cylinder with a cone and a sphere inside", "cylinder cone sphere", True), ("a circle and a square", "circle square", False),
    ("a circle next to a square", "circle square", False), ("compare a cube and a sphere", "cube sphere", False),
    ("a circle, a square and a triangle", "circle square triangle", False), ("two circles", "circle circle", False), ("three cubes", "cube cube cube", False),
    ("two circles and a square", "circle circle square", False), ("a hexagon in a circle", "circle polygon", True)])
def test_asking(stage, said, names, inside):
    shape = say(stage, said).shape
    assert not stage.message and [m.name for m in shape.members] == names.split() and shape.inside == inside


@pytest.mark.parametrize("said, sizes", [
    ("a circle with radius 1 inside a square with side 4", [4, 1]), ("a circle with radius 3 inside a square", [6, 3]),
    ("a cone with radius 2 and height 6 inside a cylinder", [2, 6, 2, 6]), ("a cone inside a cylinder with radius 2 and height 5", [2, 5, 2, 5]),
    ("a 3 by 4 rectangle inside a circle", [2.5, 3, 4]), ("a circle with radius 3 and a square with side 4", [3, 4]),
    ("a right triangle inside a circle", [2, 3.2, 2.4, 0])])
def test_asking_with_sizes(stage, said, sizes):
    assert np.allclose(list(say(stage, said).sizes().values()), sizes, atol=1e-5) and not stage.message


@pytest.mark.parametrize("said, why", [
    ("a circle with radius 3 inside a square with side 4", "at most 2"), ("a circle inside a cube", "mix"), ("a sphere inside a torus", "nothing fits"),
    ("a circle inside a square inside a triangle", "nested"), ("a circle, a square, a triangle, a hexagon, a pentagon and an octagon", "up to 5"), ("6 circles and a square", "up to 5")])
def test_impossible_groups_say_why(stage, said, why):
    assert say(stage, said) is None and why in stage.message


@pytest.mark.parametrize("said, name", [("a pyramid with a square base", "pyramid"), ("turn the circle into a sphere", "sphere"), ("a square pyramid", "pyramid")])
def test_two_shape_words_can_mean_one_shape(stage, said, name):
    assert say(stage, said).shape.name == name


@pytest.mark.parametrize("said, title", [("two circles", "Two circles"), ("show me three circles", "Three circles"), ("a circle with radius 3", "Circle"),
                                         ("a circle inside a square", "Circle inside a square"), ("two cones", "Two cones")])
@pytest.mark.parametrize("start", ["a triangle inside a circle", "a circle and a square", "a cone inside a cylinder", "two circles"])
def test_asking_for_something_new_while_a_group_is_showing(stage, start, said, title):
    visual = say(stage, start, said)
    assert not stage.message and visual.shape.title(visual.sizes()) == title


# ---- Adding and removing ----------------------------------------------------

@pytest.mark.parametrize("start, said, names, inside, sizes", [
    ("circle", "add a square", "circle square", False, [2, 3]), ("circle", "put it inside a square", "square circle", True, [4, 2]),
    ("circle", "put a square around it", "square circle", True, [4, 2]), ("circle", "add a square inside", "circle square", True, [2, 8**.5]),
    ("circle", "inscribe a hexagon", "circle polygon", True, [2, 6, 2]), ("circle", "add another circle", "circle circle", False, [2, 2]),
    ("circle with radius 5", "put a square inside it", "circle square", True, [5, 50**.5]), ("circle", "and a square with side 1", "circle square", False, [2, 1]),
    ("a circle and a square", "add a triangle", "circle square triangle", False, None), ("a cone inside a cylinder", "add a sphere inside", "cylinder cone sphere", True, None),
    ("a circle inside a square", "put them side by side", "square circle", False, [3, 1.5])])
def test_adding(stage, start, said, names, inside, sizes):
    visual = say(stage, start, said)
    assert not stage.message and [m.name for m in visual.shape.members] == names.split() and visual.shape.inside == inside
    assert sizes is None or np.allclose(list(visual.sizes().values()), sizes)


def test_removing_and_undo(stage):
    assert say(stage, "a circle inside a square", "remove the circle").shape.name == "square"
    visual = say(stage, "a circle inside a square with side 8", "take away the square")
    assert visual.shape.name == "circle" and visual.sizes() == {"radius": 4}
    assert len(say(stage, "two circles", "remove the left one").sizes()) == 1
    visual = say(stage, "circle", "double the radius", "add a square", "undo")
    assert visual.shape.name == "circle" and visual.sizes() == {"radius": 4}
    assert say(stage, "circle", "double the radius", "add a square", "undo", "undo").sizes() == {"radius": 2}
    assert say(stage, "taylor of sin x", "a circle", "undo").kind == "taylor" and not stage.message
    solid = say(stage, "a circle inside a square", "make it 3d")
    assert [m.name for m in solid.shape.members] == ["cube", "sphere"]


# ---- Changing ---------------------------------------------------------------

@pytest.mark.parametrize("start, said, sizes", [
    ("a circle inside a square", "make the square's side 6", [6, 3]), ("a circle inside a square", "double the square", [6, 3]),
    ("a circle inside a square", "make the circle's radius 1", [3, 1]), ("a circle inside a square", "set the radius of the circle to 1", [3, 1]),
    ("a circle inside a square", "make the circle smaller", [3, .75]), ("a circle inside a square", "make it bigger", [4.5, 2.25]),
    ("a circle inside a square", "make the radius 1 and the side 5", [5, 1]), ("a circle inside a square", "make the inner one smaller", [3, .75]),
    ("a circle inside a square", "make the square 10 wide", [10, 5]), ("a circle and a square", "double the radius", [4, 3]),
    ("a circle and a square", "make both bigger", [3, 4.5]), ("a circle and a square", "double the circle's radius and halve the square's side", [4, 1.5]),
    ("two circles", "make the left one bigger", [3, 2]), ("two circles", "make the right circle's radius 3", [2, 3]), ("two circles", "double the second circle", [2, 4]),
    ("a cone inside a cylinder", "make the cylinder taller", [1.5, 4.5, 1.5, 4.5]), ("a cone inside a cylinder", "make the cone shorter", [1.5, 3, 1.5, 1.5]),
    ("a cone inside a cylinder", "make the cylinder 5 tall", [1.5, 5, 1.5, 5]), ("a cone inside a cylinder", "set the height to 6", [1.5, 6, 1.5, 6]),
    ("a cone inside a cylinder", "make it taller", [1.5, 4.5, 1.5, 4.5]), ("a cylinder and a cone", "make the cone taller", [1.5, 3, 1.5, 4.5]),
    ("a rectangle inside a triangle", "double the base", [8, 3, 1, 4, 1.5])])
def test_changing(stage, start, said, sizes):
    visual = say(stage, start, said)
    assert not stage.message and hasattr(visual.shape, "members")
    if start == "a rectangle inside a triangle":  # leaning the triangle changes the fit too
        assert visual.sizes()["abase"] == 8 and fit(*visual.shape.each(visual.sizes())[1][:2], *visual.shape.each(visual.sizes())[0][:2]) == pytest.approx(1, abs=1e-5)
        return
    assert np.allclose(list(visual.sizes().values()), sizes, atol=1e-5)


@pytest.mark.parametrize("start, said, why", [
    ("a circle inside a square", "make the circle bigger", "wouldn't fit"), ("a circle and a square", "make the area 9", "Whose area"),
    ("two circles", "set the radius to 3", "Whose radius"), ("two circles", "make the circle bigger", "Which one"), ("a cylinder and a cone", "make it taller", "Which one"),
    ("a cone inside a cylinder", "make the cone 9 tall", "height can be at most 3"), ("a circle and a square", "move the circle right", "together"),
    ("a circle and a square", "add a sphere", "mix")])
def test_unclear_or_impossible_changes(stage, start, said, why):
    before = say(stage, start).sizes()
    assert say(stage, start, said).sizes() == before and why in stage.message


def test_turning_moving_and_undoing(stage):
    visual = say(stage, "a circle inside a square", "rotate it 45 degrees", "move them right by 2")
    assert visual.turn.target == 45 and np.allclose(visual.shift.target, (2, 0)) and not stage.message
    before = say(stage, "a cone inside a cylinder").plane.theta.target
    assert say(stage, "a cone inside a cylinder", "rotate it 45 degrees").plane.theta.target == before + 45
    assert say(stage, "a circle inside a square", "double the square", "undo").sizes() == {"aside": 3, "bradius": 1.5}


def test_dragging_keeps_things_fitting(stage):
    visual = say(stage, "a cone inside a cylinder", frames=60)
    visual.sliders["aheight"].set(6)  # the outer one's slider: the cone follows
    stage.update_mobjects(1 / 60)
    assert visual.sizes()["bheight"] == pytest.approx(6)
    visual.sliders["bradius"].set(9)  # too big: held at the largest that fits
    stage.update_mobjects(1 / 60)
    assert fit(*visual.shape.each(visual.sizes())[1][:2], *visual.shape.each(visual.sizes())[0][:2]) > 1 - 1e-5
    visual = say(stage, "a circle inside a triangle", frames=60)
    apex = visual.handles[1]
    for x in np.linspace(1, 3.5, 6):
        apex.drag(visual.plane.to_screen(x, 2.5)[0])
        stage.update_mobjects(1 / 60)
        shape, d, at = visual.shape.each(visual.sizes())[1]
        assert sticks_out(visual.shape.members[0], visual.shape.of(0, visual.sizes()), points_of(shape, d) + at) < 1e-4
    apex.release()
    visual = say(stage, "a square inside a circle", frames=60)
    corner = visual.handles[1]
    corner.drag(visual.plane.to_screen(1.9, 1.9)[0])  # outside the circle
    assert visual.sizes()["bside"] == pytest.approx(8**.5, abs=1e-4) and visual.sizes()["aradius"] == 2
    corner.release()


@pytest.mark.parametrize("said", ["a circle and a square", "three cubes", "a cone and a sphere inside a cylinder", "a hexagon inside a circle", "a cylinder and a cone",
                                  "a triangle, a circle and a square", "a torus and a sphere", "a pentagon with a circle inside"])
def test_drawing_fits_the_view_without_overlap(stage, said):
    visual = say(stage, said, frames=130)
    stage.update_frame(force_draw=True)
    if visual.shape.solid:
        middle = [0, 0, visual.shape.tall(visual.sizes()) / 2]
        spots = [visual.plane.to_screen(p - middle) for p in visual.shape.spread(visual.sizes())]
    else:
        spots = np.vstack([rim.get_points()[:, :2] for rim in visual.rims])
    assert all(visual.plane.contains(p) for p in spots)
    if not visual.shape.inside:
        spans = [((points_of(s, d) + at)[:, 0].min(), (points_of(s, d) + at)[:, 0].max()) for s, d, at in visual.shape.each(visual.sizes())]
        assert all(a[1] < b[0] for a, b in zip(spans, spans[1:]))
    lowest = min(c.row for c in visual.controls)
    assert lowest - 0.36 * len(visual.readout()) > -4 and len({c.row for c in visual.controls}) == len(visual.controls)
