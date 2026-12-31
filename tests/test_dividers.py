"""Stars and bars: adding, moving and removing bars, by asking and by hand."""
import json
from itertools import product

import numpy as np
import pytest

from mathaide import dividers, saving
from mathaide.request import RequestError
from mathaide.stage import Stage
from mathaide.voice.spoken import is_request, tidy


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def run(stage, frames=3):
    for _ in range(frames):
        stage.update_mobjects(1 / 20)
    return stage.visual


def ask(stage, *requests):
    stage.window = None
    stage.clear()
    stage.setup()
    for request in ("stars and bars", *requests):
        stage.message = ""
        stage.submit(request)
        run(stage)
    return stage.visual


def spot(visual, x, y=None):
    return np.array([*visual.plane.to_screen(x, visual.line if y is None else y)[0][:2], 0.0])


def click(stage, x, y=None):
    point = spot(stage.visual, x, y)
    stage.on_mouse_press(point, 1, 0)
    stage.on_mouse_release(point, 1, 0)
    return run(stage)


def across(visual, kind):
    return [x for what, x in visual.places() if what == kind]


SAID = [  # each from **|*|**
    ("add a bar", "*|*|*|**"), ("add another bar", "*|*|*|**"), ("add two more bars", "*|*|*|*|*"), ("insert a divider", "*|*|*|**"), ("please add a bar", "*|*|*|**"), ("add bars between the stars", "*|*|*|**"),
    ("put a bar between the second and third stars", "**||*|**"), ("add a bar between stars 1 and 2", "*|*|*|**"), ("add a bar between star 4 and star 5", "**|*|*|*"), ("add a bar between the first two stars", "*|*|*|**"),
    ("add a bar between the last two stars", "**|*|*|*"), ("add a bar between every star", "*|*|*|*|*"), ("add a bar after the third star", "**|*||**"), ("add a bar after the first two stars", "**||*|**"), ("add a bar after star 4", "**|*|*|*"),
    ("put a bar before the first star", "|**|*|**"), ("add a bar at the end", "**|*|**|"), ("add a bar in the middle", "**|*||**"), ("add bars after the first and fourth stars", "*|*|*|*|*"), ("put another bar in the third gap", "**|*||**"),
    ("add a bar to the right of the second star", "**||*|**"), ("add a line between the second and third star", "**||*|**"),
    ("remove a bar", "**|***"), ("remove the first bar", "***|**"), ("remove the bar after the second star", "***|**"), ("remove 2 bars", "*****"), ("remove all the bars", "*****"), ("clear the bars", "*****"), ("delete the last bar", "**|***"),
    ("move the first bar to the right", "***||**"), ("move the second bar left", "**||***"), ("move the first bar 2 to the right", "***|*|*"), ("move the first bar to the end", "***|**|"), ("move the second bar after the fourth star", "**|**|*"),
    ("slide the last bar one star to the left", "**||***"), ("make it 4 bars", "*|*|*|*|*"), ("4 bars", "*|*|*|*|*"), ("set the bars to 1", "**|***"), ("no bars", "*****"), ("one more bar", "*|*|*|**"), ("fewer bars", "**|***"),
    ("5 stars and 1 bar", "**|***"), ("add a star", "**|*|***"), ("add a star to the second group", "**|**|**"), ("remove a star from the first group", "*|*|**"), ("make it 3, 1 and 1", "***|*|*"), ("make it 3 one in one", "***|*|*"), ("2 + 2 + 1", "**|**|*"), ("groups of 1, 2, 2", "*|**|**"),
    ("4 groups", "*|*|*|**"), ("show the third one", "****||*")]


def drawn(row):
    return "|".join("*" * size for size in row)


@pytest.mark.parametrize("request_, row", SAID)
def test_asking(stage, request_, row):
    visual = ask(stage, request_)
    assert (drawn(visual.row), stage.message) == (row, "")
    assert visual.v("n") == sum(visual.row) and visual.v("k") == len(visual.row)
    assert visual.all[visual.chosen] == visual.row
    stage.submit("undo")
    assert drawn(run(stage).row) == "**|*|**"


@pytest.mark.parametrize("request_, why", [("add a bar between stars 1 and 4", "next to each other"), ("add a bar after star 9", "There are 5 stars"), ("move the bar right", "Which bar"), ("add 9 bars", "up to 7"), ("remove the fifth bar", "There are 2 bars"), ("remove the bar after star 1", "no bar there")])
def test_refused_plainly(stage, request_, why):
    assert drawn(ask(stage, request_).row) == "**|*|**" and why in stage.message


def test_at_least_one_each(stage):
    visual = ask(stage, "add a bar at the end", "at least one each")
    assert 0 not in visual.row and sum(visual.row) == 5
    before = visual.row
    stage.submit("add a bar at the start")
    assert run(stage).row == before and "at least one star" in stage.message


@pytest.mark.parametrize("request_, row", [("stars and bars with 6 stars and 2 bars", (3, 3)), ("7 stars and 3 bars", None), ("stars and bars with 4 stars and 0 bars", (4,)), ("share 7 identical sweets among 3 children", None)])
def test_from_scratch(stage, request_, row):
    visual = ask(stage, "circle", request_)
    sizes = {"stars and bars with 6 stars and 2 bars": (6, 3), "7 stars and 3 bars": (7, 4), "stars and bars with 4 stars and 0 bars": (4, 1)}.get(request_, (7, 3))
    assert (sum(visual.row), len(visual.row)) == sizes and max(visual.row) - min(visual.row) <= 2


def test_clicking_between_stars(stage):
    """Every gap, from before the first star to after the last."""
    for gap in range(6):
        visual = ask(stage, "no bars")
        stars = across(visual, "star")
        click(stage, stars[0] + (gap - 0.5) * visual.unit)
        assert visual.row == (gap, 5 - gap)


def test_clicking_a_star_uses_its_nearer_side(stage):
    visual = ask(stage, "no bars")
    third = across(visual, "star")[2]
    assert click(stage, third - 0.2 * visual.unit).row == (2, 3)


def test_clicking_a_bar_removes_it(stage):
    visual = ask(stage)
    assert click(stage, across(visual, "bar")[0]).row == (3, 2)
    stage.submit("undo")
    assert run(stage).row == (2, 1, 2)


def test_dragging_a_bar(stage):
    visual = ask(stage)
    start = across(visual, "bar")[0]
    stage.on_mouse_press(spot(visual, start), 1, 0)
    for k in range(30):
        stage.on_mouse_drag(spot(visual, start + 0.2 * k * visual.unit), np.zeros(3), 1, 0)
        run(stage, 1)
    stage.on_mouse_release(spot(visual, start + 6 * visual.unit), 1, 0)
    assert run(stage).row == (3, 2, 0)
    stage.submit("undo")  # the whole drag at once
    assert run(stage).row == (2, 1, 2)


def test_picking_from_the_list(stage):
    visual = ask(stage)
    left, right, bottom, top = visual.boxes[0]
    assert click(stage, (left + right) / 2, (bottom + top) / 2).row == (5, 0, 0) and visual.chosen == 0


def test_by_hand_says_why_not(stage):
    visual = ask(stage, "at least one each")
    click(stage, across(visual, "bar")[0] + 0.4 * visual.unit)
    assert visual.row == (2, 1, 2) and "at least one" in " ".join(visual.readout())
    stage.submit("remove a bar")
    assert "at least one star" not in " ".join(run(stage).readout())
    visual = ask(stage, "7 bars")
    click(stage, across(visual, "star")[0] - 0.5 * visual.unit)
    assert len(visual.row) == 8 and "up to 7 bars" in " ".join(visual.readout())


def test_shows_where_a_bar_would_go(stage):
    visual = ask(stage)
    stage.on_mouse_motion(spot(visual, across(visual, "star")[0] + 0.5 * visual.unit), None)
    run(stage)
    assert len(visual.ghost.get_points())
    stage.on_mouse_motion(spot(visual, visual.extent[0], visual.extent[2]), None)
    run(stage)
    assert not len(visual.ghost.get_points())


def test_sliders_keep_the_row_in_step(stage):
    visual = ask(stage)
    for n, k in product((0, 1, 4, 9, 20), (1, 2, 5, 8)):
        visual.d["n"].target, visual.d["k"].target = float(n), float(k)
        run(stage, 1)
        assert (sum(visual.row), len(visual.row)) == (n, k)


def test_changes_as_little_as_it_can():
    for row in product(range(4), repeat=3):
        n = sum(row)
        assert dividers.fitted(row, n, 3) == row == dividers.row_of(dividers.bars_of(row), n)
        for least, stars, groups in product((0, 1), range(8), range(1, 8)):
            if stars >= least * groups:
                new = dividers.fitted(row, stars, groups, least)
                assert sum(new) == stars and len(new) == groups and min(new) >= least


def test_saving(stage):
    visual = ask(stage, "add a bar at the end", "move the first bar right")
    click(stage, across(visual, "star")[0] - 0.5 * visual.unit)
    after = saving.decode_visual(json.loads(json.dumps(saving.encode_visual(visual))), stage.prepare)
    assert after.row == visual.row == (0, 3, 0, 2, 0) and after.readout() == visual.readout()


@pytest.mark.parametrize("heard, meant", [("at a bar.", "add a bar"), ("had a bar between the second and third stars", "add a bar between the second and third stars"), ("at two bars", "add two bars")])
def test_misheard(heard, meant):
    assert tidy(heard) == meant and is_request(meant)


@pytest.mark.parametrize("request_", ["add a point at (1, 2)", "add a square", "pascal's triangle", "at least one each", "undo", "zoom in", "5 choose 3", "highlight the bars", "taylor series"])
def test_other_requests_are_left_alone(request_):
    assert dividers.change(request_, (2, 1, 2)) is None


def test_check():
    with pytest.raises(RequestError):
        dividers.check((1,) * 9, 0)
