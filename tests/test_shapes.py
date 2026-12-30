"""Shapes: the geometry, asking for them, changing them, and drawing them."""
import numpy as np
import pytest
from scipy.spatial import ConvexHull

from mathaide.shapes import FLAT, SHAPES, SOLID, Triangle
from mathaide.stage import Stage
from mathaide.visuals.shapes import EXAMPLES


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


# ---- Geometry, checked against something other than its own formulas --------

@pytest.mark.parametrize("name, n", [("box", None), ("cube", None), ("cylinder", None), ("cone", None), ("tetrahedron", None),
                                     *((s, n) for s in ("prism", "pyramid") for n in (3, 4, 5, 6))])
def test_volume_and_surface_match_the_drawn_edges(name, n):
    shape = SOLID[name](n)
    d = {key: v * f for (key, v), f in zip(default(shape).items(), (1.3, 0.8, 1.7))}
    points = np.vstack([*shape.edges(d), *([[0, 0, shape.tall(d)]] if name in ("cone", "pyramid", "tetrahedron") else [[0, 0, 0]])])
    hull = ConvexHull(points)
    assert shape.volume(d) == pytest.approx(hull.volume, rel=2e-3)  # round ones are drawn with 72 sides
    assert shape.surface(d) == pytest.approx(hull.area, rel=2e-3)
    if name == "tetrahedron":
        assert np.allclose([np.linalg.norm(np.diff(e, axis=0), axis=1) for e in shape.edges(d)], d["side"])


def test_round_solids():
    z = np.linspace(-1, 1, 200001)
    ball, ring = SOLID["sphere"](), SOLID["torus"]()
    assert ball.volume({"radius": 3}) == pytest.approx(27 * np.trapezoid(np.pi * (1 - z**2), z), rel=1e-6)
    big, r = 3.0, 1.2
    slices = np.pi * ((big + r * np.sqrt(1 - z**2))**2 - (big - r * np.sqrt(1 - z**2))**2) * r
    assert ring.volume({"ring": big, "tube": r}) == pytest.approx(np.trapezoid(slices, z), rel=1e-5)
    for shape, d, r in ((ball, {"radius": 3.0}, "radius"), (ring, {"ring": 3.0, "tube": 1.2}, "tube")):
        more, less = shape.volume(d | {r: d[r] + 1e-5}), shape.volume(d | {r: d[r] - 1e-5})
        assert shape.surface(d) == pytest.approx((more - less) / 2e-5, rel=1e-5)  # a surface is how fast the volume grows


@pytest.mark.parametrize("name, area, edge", [
    ("rectangle", 15, 16), ("square", 9, 12), ("parallelogram", 12, 8 + 2 * np.hypot(1.5, 3)), ("trapezoid", 12, 8 + 2 * np.hypot(1, 3)),
    ("rhombus", 7.5, 2 * np.hypot(5, 3)), ("polygon", 6 * np.sqrt(3), 12), ("circle", 4 * np.pi, 4 * np.pi), ("triangle", 6, 4 + np.sqrt(10) + np.sqrt(18))])
def test_flat_areas(name, area, edge):
    shape = FLAT[name]()
    assert shape.area(default(shape)) == pytest.approx(area) and shape.perimeter(default(shape)) == pytest.approx(edge)


@pytest.mark.parametrize("name", SHAPES)
def test_every_measure_can_be_set(name):
    shape = SHAPES[name]()
    for measure in shape.measures():
        d = default(shape)
        wanted = measure.get(d) * 1.1
        after = measure.put(d, wanted)
        shape.check(d | after)
        assert measure.get(d | after) == pytest.approx(wanted), measure.words


def test_triangle_from_sides_and_angles():
    t = Triangle()
    d = t.from_sides(5, 6, 7)
    assert np.allclose(t.lengths(d), (5, 6, 7))
    assert sum(t.corner(d, s) for s in "abc") == pytest.approx(180)
    d = t.from_angles(40, 60, 5)
    assert np.allclose([t.corner(d, s) for s in "abc"], (40, 60, 80))


# ---- Asking for them --------------------------------------------------------

@pytest.mark.parametrize("said, name, sizes", [
    ("show me a circle", "circle", [2]), ("circle with radius 5", "circle", [5]), ("a circle with a diameter of 10", "circle", [5]),
    ("unit circle", "circle", [1]), ("a 3x4 rectangle", "rectangle", [3, 4]), ("a 3 by 4 rectangle", "rectangle", [3, 4]),
    ("rectangle 5 wide and 2 tall", "rectangle", [5, 2]), ("show me rectangles", "rectangle", [5, 3]), ("a square with side four", "square", [4]),
    ("square with area 16", "square", [4]), ("a right triangle", "triangle", [4, 3, 0]), ("right triangle with legs 5 and 12", "triangle", [5, 12, 0]),
    ("3-4-5 triangle", "triangle", [4, 3, 0]), ("a triangle with sides 3, 4 and 5", "triangle", [4, 3, 0]),
    ("equilateral triangle with side 2", "triangle", [2, 3**.5, 1]), ("triangle with base 6 and height 4", "triangle", [6, 4, 1]),
    ("a 45 45 90 triangle", "triangle", [4, 4, 0]), ("pentagon", "polygon", [5, 2]), ("a 7-sided polygon", "polygon", [7, 2]),
    ("a hexagon with side 3", "polygon", [6, 3]), ("an oval", "ellipse", [3, 2]), ("ellipse 6 wide and 4 tall", "ellipse", [3, 2]),
    ("a diamond", "rhombus", [5, 3]), ("a trapezoid", "trapezoid", [5, 3, 3]), ("parallelogram", "parallelogram", [4, 3, 1.5]),
    ("cube", "cube", [3]), ("a cube with volume 64", "cube", [4]), ("a 2x3x4 box", "box", [2, 3, 4]), ("rectangular prism 2 by 3 by 4", "box", [2, 3, 4]),
    ("sphere of radius 3", "sphere", [3]), ("a ball", "sphere", [2]), ("a cylinder with radius 2 and height 5", "cylinder", [2, 5]),
    ("cone 4 tall with radius 1", "cone", [1, 4]), ("a pyramid", "pyramid", [3, 3]), ("a square pyramid with base 4 and height 6", "pyramid", [4, 6]),
    ("triangular prism", "prism", [3, 3]), ("donut", "torus", [2, .7]), ("a torus with ring radius 3 and tube radius 1", "torus", [3, 1]),
    ("tetrahedron", "tetrahedron", [3]), ("what's the area of a circle", "circle", [2]), ("volume of a sphere", "sphere", [2]),
    ("draw a triangle", "triangle", [4, 3, 1]), ("a 3d shape", "cube", [3]), ("a 2d shape", "triangle", [4, 3, 1]), ("show me a shape", "triangle", [4, 3, 1])])
def test_asking(stage, said, name, sizes):
    visual = say(stage, said)
    assert not stage.message and visual.kind == "shape" and visual.shape.name == name
    assert np.allclose(list(visual.sizes().values()), sizes)


@pytest.mark.parametrize("said, kind", [
    ("show me a square wave", "fourier"), ("triangle wave", "fourier"), ("area under x^2 from 0 to 2 with 10 rectangles", "riemann"),
    ("riemann sum with 20 rectangles", "riemann"), ("area under a curve", "riemann"), ("square root of x", "plot"), ("x squared", "plot"),
    ("a square matrix", "matrix"), ("triangular matrix", "matrix"), ("fourier series with 10 circles", "fourier")])
def test_words_that_only_sound_like_shapes(stage, said, kind):
    assert say(stage, said).kind == kind and not stage.message


@pytest.mark.parametrize("said, why", [
    ("a triangle with sides 1, 2 and 5", "can't meet"), ("a 2 by 3 cube", "box instead"), ("a triangle with angles 90, 90 and 20", "180"),
    ("a circle with height 3", "doesn't have a height"), ("a 50-sided polygon", "3 to 20"), ("a 2 by 3 by 4 rectangle", "only has 2"),
    ("a circle with radius 0", "more than 0"), ("a circle with radius 99999", "at most")])
def test_impossible_shapes_say_why(stage, said, why):
    assert say(stage, said) is None and why in stage.message


# ---- Changing them ----------------------------------------------------------

@pytest.mark.parametrize("start, said, sizes", [
    ("circle", "double the radius", [4]), ("circle", "make the shape bigger", [3]), ("circle", "double the shape", [4]), ("circle", "double it", [4]), ("circle", "make the circle twice as big", [4]), ("circle", "a bigger circle", [3]),
    ("circle", "make the diameter 5", [2.5]), ("circle", "shrink it by half", [1]), ("circle", "scale by 2", [4]), ("circle", "radius 4", [4]),
    ("circle", "set the area to 4 pi", [2]), ("circle", "make the area half as big", [2**.5]), ("circle", "increase the radius by one and a half", [3.5]),
    ("triangle", "make it equilateral", [4, 12**.5, 2]), ("triangle", "make it a right triangle", [4, 3, 0]), ("triangle", "make the sides 3, 4 and 5", [4, 3, 0]),
    ("triangle", "double the height", [4, 6, 1]), ("triangle", "make it twice as tall", [4, 6, 1]), ("triangle", "set angle A to 90", [4, 10**.5, 0]),
    ("triangle", "make the base 2 longer", [6, 3, 1]), ("triangle", "flip it", [4, 3, 3]), ("triangle", "move the top corner right by 2", [4, 3, 3]),
    ("triangle", "double the sides", [8, 6, 2]), ("triangle", "set all the sides to 2", [2, 3**.5, 1]), ("triangle", "make the triangle bigger", [6, 4.5, 1.5]),
    ("rectangle", "make it 5 by 2", [5, 2]), ("rectangle", "make it 8 wide", [8, 3]), ("rectangle", "swap the width and height", [3, 5]),
    ("rectangle", "set the width to 6 and the height to 1", [6, 1]), ("rectangle", "double the width", [10, 3]), ("rectangle", "make the area 60", [10, 6]),
    ("hexagon", "add a side", [7, 2]), ("hexagon", "make it have 8 sides", [8, 2]), ("hexagon", "remove a side", [5, 2]), ("hexagon", "make the sides longer", [6, 3]),
    ("hexagon", "set the side length to 3", [6, 3]), ("cube", "make the volume 64", [4]), ("cube", "double the side", [6]), ("cube", "surface area 24", [2]),
    ("cylinder", "double the height of the cylinder", [1.5, 6]), ("cylinder", "make the cylinder's radius 1", [1, 3]), ("cylinder", "make it 5 tall", [1.5, 5]),
    ("cylinder", "halve the radius and double the height", [.75, 6]), ("cylinder", "make the radius and height 2", [2, 2]),
    ("cylinder", "double the radius and height", [3, 6]), ("cylinder", "radius 2, height 4", [2, 4]), ("torus", "make the tube radius 1", [2, 1]),
    ("torus", "set the ring radius to 4", [4, .7]), ("pyramid", "make the base 5", [5, 3])])
def test_changing(stage, start, said, sizes):
    first = say(stage, start)
    kind = type(first.shape)
    visual = say(stage, start, said)
    assert not stage.message and type(visual.shape) is kind
    assert np.allclose(list(visual.sizes().values()), sizes)


@pytest.mark.parametrize("start, said, name", [
    ("circle", "make it 3d", "sphere"), ("circle", "turn it into a sphere", "sphere"), ("triangle", "turn the triangle into a square", "square"),
    ("cube", "make it flat", "square"), ("rectangle", "make it 3D", "box"), ("cylinder", "make it a cone", "cone"), ("cube", "what about a pyramid", "pyramid")])
def test_turning_one_into_another(stage, start, said, name):
    assert say(stage, start, said).shape.name == name and not stage.message


@pytest.mark.parametrize("start, said, why", [
    ("circle", "set the height to 3", "no height"), ("circle", "add a side", "pentagon"), ("hexagon", "30 sides", "3 to 20"), ("circle", "make the radius -2", "0.01 to"),
    ("torus", "make the tube 5", "thicker than the ring"), ("triangle", "make side a 20", "can't meet"), ("triangle", "set angle a to 200", "180")])
def test_impossible_changes_leave_it_alone(stage, start, said, why):
    before = say(stage, start).sizes()
    assert say(stage, start, said).sizes() == before and why in stage.message


def test_turning_and_moving(stage):
    assert say(stage, "triangle", "rotate it 45 degrees").turn.target == 45
    assert say(stage, "triangle", "rotate the triangle 90 degrees clockwise").turn.target == -90
    assert np.allclose(say(stage, "circle", "move it right by 2", "move the circle up").shift.target, (2, 1))
    visual = say(stage, "rectangle", "center it at (2, 1)")
    assert np.allclose(visual.out([(2.5, 1.5)], now=False), (2, 1))
    before = say(stage, "cube").plane.theta.target
    assert say(stage, "cube", "rotate the cube 45 degrees").plane.theta.target == before + 45 and not stage.message
    assert say(stage, "cube", "look at it from above").plane.phi.target <= 1


def test_undo_reset_and_it(stage):
    visual = say(stage, "cylinder", "double the height", "halve it", "make it 7", "undo")
    assert visual.sizes() == {"radius": 1.5, "height": 3}
    visual = say(stage, "rectangle", "rotate it 30 degrees", "double the width", "undo")
    assert visual.turn.target == 30 and visual.sizes()["width"] == 5
    assert say(stage, "rectangle", "rotate it 30 degrees", "undo").turn.target == 0
    visual = say(stage, "triangle", "double the base", "move it up", "reset")
    assert visual.sizes()["base"] == 4 and np.allclose(visual.shift.target, 0)


def test_another_one_differs(stage):
    first = say(stage, "a triangle").sizes()
    assert say(stage, "a triangle", "another triangle").sizes() != first
    assert say(stage, "a triangle", "another shape").shape.name == "circle"
    assert say(stage, "a 3d shape", "another 3d shape").shape.name == "sphere"


# ---- Drawing ----------------------------------------------------------------

@pytest.mark.parametrize("which", range(len(EXAMPLES)))
def test_every_example_is_drawn_at_its_true_size(stage, which):
    stage.clear()
    stage.setup()
    stage.show_example("shape", {}, which)
    visual = stage.visual
    for _ in range(150):
        stage.update_mobjects(1 / 60)
    stage.update_frame(force_draw=True)
    d = visual.sizes()
    if visual.shape.solid:
        points = np.vstack([s.data["point"] for s in visual.bodies[0].submobjects]) * visual.plane.scale.value
        drawn = np.ptp(points, axis=0)
        edges = np.vstack(visual.shape.edges(d))
        if visual.shape.name != "torus":
            assert drawn[2] == pytest.approx(visual.shape.tall(d), abs=0.02)
        assert np.allclose(drawn[:2], np.ptp(edges, axis=0)[:2], atol=0.02)
        corners = np.array([visual.plane.to_screen(p - [0, 0, visual.shape.tall(d) / 2]) for p in edges])
        assert all(visual.plane.contains(c) for c in corners)
    else:
        points = visual.rims[0].get_points()[:, :2]
        low, high = visual.shape.bounds(d)
        assert np.allclose(np.ptp(points, axis=0), (high - low) * visual.plane.x_scale, rtol=0.01)
        assert all(visual.plane.contains(p) for p in points)


def test_dragging_corners(stage):
    visual = say(stage, "triangle", frames=100)
    apex = visual.handles[1]
    assert visual.grab(apex.position) is apex
    stage.on_mouse_press(np.append(apex.position, 0), 1, 0)
    stage.on_mouse_drag(np.append(visual.plane.to_screen(3, 2)[0], 0), np.zeros(3), 1, 0)
    assert visual.sizes() == {"base": 4, "height": 2, "top": 3}
    stage.on_mouse_release(None, 1, 0)
    # on a turned shape, the corner still follows the mouse
    visual = say(stage, "square", "rotate it 90 degrees", frames=150)
    start = visual.handles[0].position.copy()
    centre = visual.plane.to_screen(1.5, 1.5)[0]
    visual.handles[0].drag(centre + 1.2 * (start - centre))
    assert visual.sizes()["side"] > 3


def test_growing_shows_as_growing_until_it_no_longer_fits(stage):
    visual = say(stage, "circle", frames=100)
    view = visual.plane.remember()
    stage.submit("make the radius 2.3")
    for _ in range(100):
        stage.update_mobjects(1 / 60)
    assert visual.plane.remember() == view
    stage.submit("make the radius 50")
    for _ in range(200):
        stage.update_mobjects(1 / 60)
    assert visual.plane.y1 > 50 and all(visual.plane.contains(p) for p in visual.rims[0].get_points()[:, :2])
