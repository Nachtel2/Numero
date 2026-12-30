"""Highlights, points, boundaries and focus; and the marker and eraser."""
import numpy as np
import pytest

from mathaide import style
from mathaide.ink import RUBBER, Ink, read_tool, smooth, spaced
from mathaide.marks import Dot, Edge, Focus, Highlight, Stretch, read, split
from mathaide.pieces import Plane
from mathaide.stage import KEY_ESCAPE, KEY_F3, KEY_F4, MOD_CTRL, Stage
from mathaide.targets import find_target, targets


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def say(stage, *requests, frames=50, fresh=True):
    if fresh:
        stage.clear()
        stage.setup()
    for request in requests:
        stage.submit(request)
        for _ in range(frames):
            stage.update_mobjects(1 / 30)
    return stage.visual


def marks(stage, *requests, **options):
    return say(stage, *requests, **options).markup.items


def lit(stage):
    """Each highlight's name, colour and drawn points."""
    markup = stage.visual.markup
    return {m.target.name: (m.colour, markup.lit[id(m)].get_points()) for m in markup.items if isinstance(m, Highlight)}


# ---- Highlights -------------------------------------------------------------

@pytest.mark.parametrize("start, request_, names", [
    ("circle", "highlight the circle's circumference", ["circumference"]), ("circle", "highlight the circle circumference", ["circumference"]), ("square", "highlight the squares diagonal", ["diagonal"]), ("circle", "highlight the radius and the circumference in green", ["radius", "circumference"]),
    ("circle", "make the radius red", ["radius"]), ("circle", "could you highlight the border please", ["circumference"]), ("circle", "add a point at the center", ["centre"]),
    ("triangle", "highlight the hypotenuse", ["longest side"]), ("triangle", "highlight all the sides", ["perimeter"]), ("triangle", "highlight angle b", ["angle B"]),
    ("a circle inside a square", "highlight the circle's circumference", ["circle's circumference"]), ("a circle inside a square", "highlight the radius", ["circle's radius"]),
    ("a circle inside a square", "highlight the square's sides and diagonal", ["square's perimeter", "square's diagonal"]),
    ("cylinder", "highlight the base", ["base"]), ("cube", "highlight the vertices", ["corners"]), ("two cones", "highlight the left cone's height", ["left cone's height"]),
    ("taylor series", "highlight the polynomial", ["polynomial"]), ("riemann sum", "highlight the third rectangle", ["third rectangle"]), ("plot x^2", "highlight the parabola", ["curve"]),
    ("bar graph", "highlight the bananas", ["bananas"]), ("pie chart", "highlight the biggest slice", ["biggest slice"]), ("vectors", "highlight the sum", ["result"]), ("3x3 matrix", "highlight j-hat", ["j-hat"]),
])
def test_highlighting(stage, start, request_, names):
    say(stage, start, request_)
    assert not stage.message and list(lit(stage)) == names
    for _, points in lit(stage).values():
        assert len(points) and np.isfinite(points).all()


def test_a_highlight_follows_the_shape_and_takes_its_colour(stage):
    say(stage, "a circle with radius 2", "highlight the circle's circumference in green")
    colour, _ = lit(stage)["circumference"]
    piece = stage.visual.markup.mobjects[0]
    assert colour == "green" and piece.get_stroke_color().lower() == style.COLOURS["green"].lower()
    say(stage, "make the radius 3", fresh=False)
    after = lit(stage)["circumference"][1]
    plane = stage.visual.plane  # the view may rescale to fit, so measure in the graph's own units
    assert np.isclose(np.ptp(after[:, 0]) / plane.x_scale, 6, atol=0.02) and np.allclose(after, stage.visual.rims[0].get_points())
    say(stage, "change the highlight to blue", fresh=False)
    assert lit(stage)["circumference"][0] == "blue"


def test_only_the_right_angle_is_lit(stage):
    say(stage, "right triangle", "highlight the right angle")
    [points] = [p for _, p in lit(stage).values()]
    say(stage, "right triangle", "highlight angle a")
    assert np.allclose(points, lit(stage)["angle A"][1])
    say(stage, "equilateral triangle", "highlight the right angle")
    assert "isn't showing" in stage.message
    say(stage, "rectangle", "highlight the right angles")
    assert not stage.message


def test_highlights_go_away_and_come_back(stage):
    say(stage, "circle", "highlight the radius", "highlight the circumference")
    assert set(lit(stage)) == {"radius", "circumference"}
    say(stage, "unhighlight the radius", fresh=False)
    assert set(lit(stage)) == {"circumference"}
    say(stage, "undo", fresh=False)
    assert set(lit(stage)) == {"radius", "circumference"}
    say(stage, "remove the highlights", fresh=False)
    assert not lit(stage) and not stage.overlay
    assert marks(stage, "remove the highlights", fresh=False) == [] and "Nothing is highlighted" in stage.message


def test_what_cannot_be_highlighted_is_explained(stage):
    say(stage, "circle", "highlight the hypotenuse")
    assert "circumference" in stage.message and not lit(stage)
    say(stage, "a circle inside a square", "highlight the area")
    assert "Whose area" in stage.message
    say(stage, "highlight the radius")
    assert "nothing to mark" in stage.message


@pytest.mark.parametrize("start", ["ellipse", "right triangle", "trapezoid", "hexagon", "box", "sphere", "cone", "pyramid", "torus", "a triangle, a circle and a square", "sphere inside a cube",
                                   "fourier series", "limit of sin(x)/x", "one vector (1, 2)", "cross product", "2x2 matrix", "histogram", "box plot", "scatter plot", "normal distribution",
                                   "hypothesis test", "bayes theorem", "roll two dice", "confidence intervals"])
def test_every_part_can_be_drawn(stage, start):
    visual = say(stage, start)
    showing = 0
    for target in targets(visual):
        if target.name:
            for path in target.paths():
                assert np.isfinite(path).all() and len(path) % 2 == 1
                showing += 1
    assert showing


def test_where_the_curve_does_something(stage):
    [mark] = marks(stage, "plot x^3/3 - x", "highlight where it's decreasing")
    assert isinstance(mark, Stretch)
    points = stage.visual.markup.curves["pink"].get_points()
    left, right = stage.visual.plane.to_screen([-1, 1], 0)[:, 0]
    assert abs(points[:, 0].min() - left) < 0.05 and abs(points[:, 0].max() - right) < 0.05


# ---- Points and boundaries --------------------------------------------------

def places(stage):
    f = stage.visual.markup.f
    return [(round(m.x.target, 3), round(m.y.target if m.y else f(m.x.target), 3) + 0.0) for m in stage.visual.markup.items if isinstance(m, Dot)]


@pytest.mark.parametrize("start, request_, wanted", [
    ("plot x^2", "add a point at x equals two", [(2, 4)]), ("plot x^2", "add points at x = 2 and x = 4", [(2, 4), (4, 16)]), ("plot x^2", "add a point at (1, 3)", [(1, 3)]),
    ("plot x^2", "add a point where y = 4", [(-2, 4), (2, 4)]), ("plot x^2", "mark the vertex", [(0, 0)]), ("plot x^2", "put a red dot on the curve at negative one", [(-1, 1)]),
    ("sin x", "mark the zeros", [(-3.142, 0), (0, 0), (3.142, 0)]), ("sin x", "mark the first maximum", [(-4.712, 1)]), ("sin x", "show the maximum between 0 and 3", [(1.571, 1)]),
    ("plot x^3/3 - x", "find the turning points", [(-1, 0.667), (1, -0.667)]), ("plot x^3 - 3x", "mark the inflection point", [(0, 0)]), ("plot 1/x", "highlight the point at x = 2", [(2, 0.5)]),
    ("vectors", "add a point at (1, 2)", [(1, 2)]), ("circle", "add a point at (1, 1)", [(1, 1)]),
])
def test_points(stage, start, request_, wanted):
    say(stage, start, request_)
    assert not stage.message and np.allclose(places(stage), wanted, atol=1e-3)
    plane = stage.visual.plane
    assert all(plane.shows(*p) for p in wanted)  # the view makes room for them


def test_a_pole_is_not_a_root(stage):
    say(stage, "plot 1/x", "mark the roots")
    assert "root" in stage.message
    say(stage, "plot 1/x", "add a point at x = 0")
    assert "isn't defined" in stage.message and not stage.visual.markup.items


@pytest.mark.parametrize("request_, wanted", [
    ("add boundaries at x=2 and x=4", [(0, 2), (0, 4)]), ("draw a horizontal line at y = 2", [(1, 2)]), ("put a boundary at x equals negative one", [(0, -1)]), ("set boundaries between 1 and 3", [(0, 1), (0, 3)]),
])
def test_boundaries(stage, request_, wanted):
    found = marks(stage, "plot x^2", request_)
    assert [(m.axis, m.at.target) for m in found] == wanted
    assert len(marks(stage, "remove the boundaries", fresh=False)) == 0


def test_moving_and_removing(stage):
    say(stage, "plot x^2", "add points at x = 1 and x = 2", "add boundaries at 0 and 3", "move the point at 2 to 3", "move the left boundary to -1", "remove the point at x = 1")
    assert not stage.message and places(stage) == [(3, 9)]
    assert [m.at.target for m in stage.visual.markup.items if isinstance(m, Edge)] == [-1, 3]


@pytest.mark.parametrize("request_, name, spot, shift", [("add a point at x = 1", "x", (1, 0.5), 0.5), ("add a boundary at x = -2", "at", (-2, -2), -0.5)])
def test_dragging(stage, request_, name, spot, shift):
    visual = say(stage, "plot x^2/2", request_)
    start = visual.plane.to_screen(*spot)[0]
    stage.on_mouse_press(np.array([*start, 0]), 1, 0)
    stage.on_mouse_drag(np.array([start[0] + shift, start[1], 0]), None, 1, 0)
    stage.on_mouse_release(np.array([*start, 0]), 1, 0)
    assert abs(getattr(visual.markup.items[0], name).target - (spot[0] + shift / visual.plane.x_scale)) < 0.06
    say(stage, "undo", fresh=False)
    assert np.isclose(getattr(visual.markup.items[0], name).target, spot[0])


# ---- Focus ------------------------------------------------------------------

def test_the_example_that_was_asked_for(stage):
    [mark] = marks(stage, "focus only between the points x=2 and x=4 under the function x^2")
    visual = stage.visual
    assert isinstance(mark, Focus) and str(visual.f.expr) == "x**2" and mark.under and (mark.a.target, mark.b.target) == (2, 4)
    assert np.isclose(visual.markup.area(2, 4), 56 / 3)
    plane = visual.plane
    assert plane.x0 < 2 and plane.x1 > 4 and plane.x1 - plane.x0 < 4 and plane.y1 > 16
    shaded = visual.markup.regions["pink"].get_points()
    assert np.allclose([shaded[:, 0].min(), shaded[:, 0].max()], plane.to_screen([2, 4], 0)[:, 0], atol=1e-3)
    assert len(visual.markup.shade.get_points())


def test_leaving_a_focus_brings_the_view_back(stage):
    say(stage, "plot x^2")
    view = np.ravel(stage.visual.plane.remember())
    say(stage, "focus between 2 and 4", "show the whole graph", fresh=False, frames=90)
    assert not stage.visual.markup.items and np.allclose(np.ravel(stage.visual.plane.remember()), view, atol=0.05)
    say(stage, "focus between 2 and 4", "undo", fresh=False)
    assert not stage.visual.markup.items and np.allclose(np.ravel(stage.visual.plane.remember()), view, atol=0.05)


def test_two_requests_in_one(stage):
    say(stage, "plot x^2 and highlight the curve between 1 and 2")
    assert str(stage.visual.f.expr) == "x**2" and stage.visual.markup.items[0].b.target == 2
    say(stage, "sin x with boundaries at x = 1 and x = 3")
    assert len(stage.visual.markup.items) == 2
    say(stage, "show me a circle and highlight its circumference")
    assert list(lit(stage)) == ["circumference"]
    assert split("draw a circle and a square") is None and split("a circle and a square") is None


@pytest.mark.parametrize("request_", [
    "show me a taylor series", "area under x^2 from 0 to 3", "add a square", "draw a circle", "plot x^2 from 2 to 4", "draw a line graph", "show the mean line", "double the radius", "zoom in", "undo",
    "a circle with radius 2", "move the point to 2 degrees", "riemann sum of x^2 between 0 and 2", "mark the outliers", "show me a scatter plot", "tangent line at x = 2", "limit of 1/x at 0", "add a circle", "make it 3d", "make it bigger"])
def test_other_requests_are_left_alone(request_):
    change = read(request_)
    assert change is None or change.which == "maybe"


def test_the_data_keeps_its_own_words(stage):
    visual = say(stage, "scatter plot", "add a point at (3, 4)")
    assert not visual.markup.items
    visual = say(stage, "tangent line to x^2", "move the point to 2")
    assert visual.at.target == 2
    visual = say(stage, "riemann sum of x^2 from 0 to 3", "move the left boundary to 1")
    assert visual.start.target == 1


# ---- The marker and the eraser ----------------------------------------------

def draw(stage, points):
    points = [np.array([*p, 0.0]) for p in points]
    stage.on_mouse_press(points[0], 1, 0)
    for p in points[1:]:
        stage.on_mouse_drag(p, None, 1, 0)
    stage.on_mouse_release(points[-1], 1, 0)
    stage.update_mobjects(1 / 60)


LINE = [(x, 1.0) for x in np.linspace(-5, 1, 30)]


def test_drawing_stays_with_the_graph(stage):
    visual = say(stage, "plot x^2/2", "marker")
    assert stage.tools.tool == "marker"
    view = visual.plane.remember()
    draw(stage, LINE)
    assert visual.plane.remember() == view  # drawing doesn't also drag the graph
    [line] = visual.ink.lines
    before = visual.ink.pieces["red"].get_points().copy()
    assert line.on_graph and len(before) and np.allclose(before[:, 1], 1.0)
    visual.plane.zoom(0.5, (0, 0))
    visual.dirty = True
    stage.update_mobjects(1 / 60)
    after = visual.ink.pieces["red"].get_points()
    assert not np.allclose(after[:, 1].max(), 1.0) and after[:, 0].min() >= style.PLOT[0] - 1e-6 and after[:, 0].max() <= style.PLOT[1] + 1e-6


def test_drawing_beside_the_graph_and_on_solids_stays_on_the_screen(stage):
    visual = say(stage, "cube", "use the blue marker")
    draw(stage, LINE)
    assert not visual.ink.lines[0].on_graph and visual.ink.lines[0].colour == "blue"
    assert visual.plane.theta.target == -28  # and the cube didn't turn


def test_rubbing_out_only_what_is_touched(stage):
    visual = say(stage, "plot x^2/2", "marker")
    draw(stage, LINE)
    draw(stage, [(x, -2.0) for x in np.linspace(-5, 1, 30)])
    say(stage, "eraser", fresh=False)
    draw(stage, [(-2, 1.6), (-2, 0.4)])
    assert len(visual.ink.lines) == 3  # one line cut in two, the other whole
    gaps = np.concatenate([visual.ink.shown(line) for line in visual.ink.lines])
    assert np.hypot(gaps[:, 0] + 2, gaps[:, 1] - 1).min() >= RUBBER - 1e-9
    say(stage, "undo", fresh=False)
    assert len(visual.ink.lines) == 2
    say(stage, "clear the drawings", fresh=False)
    assert not visual.ink.lines
    say(stage, "undo", "undo", "undo", fresh=False)
    assert not visual.ink.lines  # both strokes were undone, one at a time


def test_each_visual_keeps_its_own_drawings(stage):
    first = say(stage, "plot x^2/2", "marker")
    draw(stage, LINE)
    second = say(stage, "circle", fresh=False)
    assert not second.ink.lines and not any(m in stage.mobjects for m in first.ink.mobjects)
    say(stage, "undo", fresh=False)
    assert stage.visual is first and len(first.ink.lines) == 1 and first.ink.pieces["red"] in stage.mobjects


def test_drawing_before_there_is_a_visual(stage):
    say(stage, "marker")
    draw(stage, LINE)
    assert len(stage.board.ink.lines) == 1
    say(stage, "undo", fresh=False)
    assert not stage.board.ink.lines


def test_controls_still_work_with_a_tool_in_hand(stage):
    visual = say(stage, "a circle", "marker")
    slider = visual.sliders["radius"]
    draw(stage, [(4.0, slider.row), (5.0, slider.row)])
    assert not visual.ink.lines and slider.target > 2.5


def test_keys(stage):
    say(stage, "plot x^2")
    for key, tool in (("d", "marker"), ("e", "eraser"), ("e", "pointer")):  # Ctrl, or Command on a Mac
        for held in (2, 64):
            stage.use_tool("pointer" if tool != "pointer" else "eraser")
            stage.on_key_press(ord(key), held)
            assert stage.tools.tool == tool
    stage.on_key_press(KEY_F3, 0)
    assert stage.tools.tool == "marker"
    draw(stage, LINE)
    stage.on_key_press(ord("z"), MOD_CTRL & 2)
    stage.update_mobjects(1 / 60)
    assert not stage.visual.ink.lines
    stage.on_key_press(KEY_F4, 0)
    assert stage.tools.tool == "eraser"
    stage.on_key_press(KEY_ESCAPE, 0)
    assert stage.tools.tool == "pointer"


@pytest.mark.parametrize("request_, tool", [
    ("give me the marker", ("marker", None)), ("use the red pen", ("marker", "red")), ("make the marker green", ("marker", "green")), ("switch to the eraser", ("eraser", None)), ("start drawing", ("marker", None)),
    ("put the marker away", ("pointer", None)), ("stop drawing", ("pointer", None)), ("erase everything", ("clear", None)), ("clear the drawings", ("clear", None)), ("clear the screen", ("clear", None)),
    ("draw a circle", None), ("remove the points", None), ("erase the circle", None), ("draw it in 3d", None), ("mark the maximum", None), ("clear", None)])
def test_asking_for_tools(request_, tool):
    assert read_tool(request_) == tool


def test_the_toolbar(stage):
    say(stage, "plot x^2")
    tools = stage.tools
    for name, place in tools.places.items():
        assert tools.hit(place) == name and place[1] > style.PLOT[3]
    assert tools.hit(np.array([0.0, 0.0])) is None


def test_lines_are_smooth_and_even():
    points = spaced([(0, 0), (0, 0), (3, 4)])
    assert np.hypot(*np.diff(points, axis=0).T).max() < 0.06
    path = smooth(points)
    assert len(path) % 2 == 1 and np.allclose(path[[0, -1], :2], points[[0, -1]])
    ink = Ink(Plane())
    ink.begin((0, 0, 0), "red")
    ink.finish()  # a click leaves a dot
    ink.step()
    assert len(ink.pieces["red"].get_points())


@pytest.mark.parametrize("heard, meant", [
    ("Racer.", "eraser"), ("Highlight the hypot news.", "highlight the hypotenuse"), ("Martha maximum.", "mark the maximum"), ("used the blue marker.", "use the blue marker"),
    ("add a pointed x equals 2.", "add a point at x equals 2"), ("had appointed the vertex.", "add a point at the vertex"), ("add a boundary, hit x equals 3.", "add a boundary at x equals 3")])
def test_mishearings(heard, meant):
    from mathaide.voice.spoken import is_request, tidy
    assert tidy(heard) == meant and is_request(meant)
