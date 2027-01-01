"""The drop-down list of what to ask for."""
from types import SimpleNamespace as Thing

import numpy as np
import pytest

from mathaide import style
from mathaide.menu import BUTTON, COLUMNS, read_menu
from mathaide.stage import KEY_ESCAPE, Stage
from mathaide.visuals import VISUALS

ENTRIES = {name: example for column in COLUMNS for _, entries in column for name, example in entries}
KINDS = {"Graph of a function": "plot", "Several functions": "several", "Piecewise function": "piecewise", "Parametric curve": "parametric", "Polar graph": "polar", "Implicit curve": "implicit",
         "Limit": "limit", "Tangent line": "tangent", "Riemann sum": "riemann", "Taylor series": "taylor", "Fourier series": "fourier", "Slope field": "slopes", "3D surface": "surface", "Contour map": "contour", "Helix": "spacecurve",
         "Vector field": "field", "3D vector field": "field", "Klein bottle": "surface", "2D vectors": "vector", "3D vectors": "vector", "Cross product": "vector", "2x2 matrix": "matrix", "3x3 matrix": "matrix", "Eigenvectors": "matrix",
         "Number line": "numberline", "Complex number": "complex", "Complex function": "complex", "Venn diagram": "venn", "Triangle": "shape", "Flat shape": "shape", "3D shape": "shape", "Circle inside a square": "shape",
         "Mandelbrot set": "fractal", "Julia set": "fractal", "Newton's fractal": "fractal", "Bar graph": "data", "Line graph": "data", "Pie chart": "data", "Histogram": "data", "Box plot": "data", "Scatter plot": "scatter",
         "Mean and median": "data", "Standard deviation": "data", "Normal distribution": "distribution", "Binomial distribution": "distribution", "Central limit theorem": "sampling", "Confidence interval": "sampling",
         "Hypothesis test": "test", "Bayes' theorem": "bayes"} | {name: "counting" for column in COLUMNS[-2:] for heading, entries in column if heading != "Machine learning" for name, _ in entries} \
    | {name: "learning" for column in COLUMNS for heading, entries in column if heading == "Machine learning" for name, _ in entries}


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def fresh(stage):
    """As if in a window, which is where the list belongs."""
    stage.window = None
    stage.clear()
    stage.setup()
    stage.window = Thing()
    return stage


def click(stage, x, y):
    stage.on_mouse_press(np.array([x, y, 0.0]), 1, 0)
    stage.on_mouse_release(np.array([x, y, 0.0]), 1, 0)
    stage.update_mobjects(1 / 30)


def middle(box):
    return (box[0] + box[1]) / 2, (box[2] + box[3]) / 2


@pytest.fixture(autouse=True)
def no_window_after(stage):
    yield
    stage.window = None


def test_every_kind_is_listed():
    assert set(KINDS) == set(ENTRIES) and set(KINDS.values()) == set(VISUALS)


@pytest.mark.parametrize("before", [None, "circle", "plot x^2", "bar graph of apples 5 and pears 3", "3d vectors", "venn diagram", "saddle"])
def test_entries_show_what_they_say(stage, before):
    fresh(stage)
    for name, kind in KINDS.items():
        if before:
            stage.submit(before)
            stage.update_mobjects(1 / 30)
        click(stage, *middle(BUTTON))
        assert stage.menu.open
        click(stage, *middle(stage.menu.places[name]))
        assert not stage.message and stage.visual.kind == kind and not stage.menu.open, (name, stage.message, stage.visual and stage.visual.kind)
        if name[:2] in ("2D", "3D") or name == "Klein bottle":
            assert hasattr(stage.visual.plane, "theta") == (name != "2D vectors"), name


def test_examples_work(stage):
    for name, example in ENTRIES.items():
        fresh(stage).submit(example)
        stage.update_mobjects(1 / 30)
        assert stage.visual is not None and not stage.message, (example, stage.message)


@pytest.mark.parametrize("words, wanted", [
    ("show me the list", True), ("open the menu", True), ("what can you graph?", True), ("help", True), ("what can I ask for", True), ("Numero, what can you do?", True), ("show me everything you can draw", True), ("close the menu", False), ("hide the list", False),
    ("show me a limit", None), ("list 3, 5 and 8", None), ("plot x^2", None), ("what is the area", None), ("close", None),
])
def test_asking_for_it(words, wanted):
    assert read_menu(words) is wanted


def test_opening_and_closing(stage):
    fresh(stage)
    for request, is_open in (("show me the list", True), ("close the menu", False), ("what can you graph", True), ("plot x^2", False)):
        stage.submit(request)
        stage.update_mobjects(1 / 30)
        assert stage.menu.open is is_open and (stage.menu.panel[0] in stage.mobjects) is is_open
    stage.on_key_press(ord("g"), 2)
    stage.on_key_press(KEY_ESCAPE, 0)
    assert not stage.menu.open
    stage.on_key_press(ord("g"), 64)  # Command, on a Mac
    before = stage.visual.plane.remember()
    left, _, low, _ = stage.menu.box
    click(stage, left + 0.5, low - 0.15)  # beside it: only closes it
    assert not stage.menu.open and stage.visual.plane.remember() == before


def test_the_graph_beneath_is_left_alone(stage):
    fresh(stage).submit("plot x^2")
    stage.update_mobjects(1 / 30)
    click(stage, *middle(BUTTON))
    before = stage.visual.plane.remember()
    x, y = middle(stage.menu.box)
    stage.on_mouse_scroll(np.array([x, y, 0]), 0, 0, 2)
    click(stage, stage.menu.box[0] + 0.05, stage.menu.box[2] + 0.05)  # the edge of the list, where there's no entry
    assert stage.menu.open and stage.visual.plane.remember() == before


def test_it_fits(stage):
    menu = fresh(stage).menu
    boxes = list(menu.places.values())
    assert menu.box[0] > -7.1 and menu.box[1] < 7.1 and menu.box[2] > -3.9
    assert all(menu.box[0] < a and b < menu.box[1] and menu.box[2] + 0.35 < c for a, b, c, _ in boxes)
    for i, (a, b, c, d) in enumerate(boxes):
        assert not any(a < f and e < b and c < h - 1e-6 and g < d - 1e-6 for e, f, g, h in boxes[i + 1:])
    assert BUTTON[1] < stage.tools.places["pointer"][0] and BUTTON[2] > style.PLOT[3]
