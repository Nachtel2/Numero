"""Tabs, the menu bar, and saving and opening."""
import json
from types import SimpleNamespace as Thing

import numpy as np
import pytest
import sympy as sp

from mathaide import saving, style
from mathaide.menu import COLUMNS
from mathaide.panels import MENUS
from mathaide.stage import KEY_BACKSPACE, KEY_ENTER, KEY_ESCAPE, MOD_CTRL, MOD_SHIFT, Stage
from mathaide.tabs import MOST, read_tabs

CTRL = MOD_CTRL & 2


@pytest.fixture(scope="module")
def shared():
    return Stage(camera_config=dict(resolution=(480, 270)))


@pytest.fixture
def stage(shared, tmp_path):
    shared.window = None
    shared.clear()
    shared.window = Thing()  # as if in a window, which is where all this belongs
    shared.quit_interaction = False
    shared.folder = tmp_path
    shared.setup()
    yield shared
    shared.window, shared.folder = None, None


def ask(stage, *requests):
    for request in requests:
        stage.submit(request)
        stage.update_mobjects(1 / 30)
    return stage.message


def click(stage, box):
    at = np.array([(box[0] + box[1]) / 2, (box[2] + box[3]) / 2, 0.0])
    stage.on_mouse_motion(at, at * 0)
    stage.on_mouse_press(at, 1, 0)
    stage.on_mouse_release(at, 1, 0)
    stage.update_mobjects(1 / 30)


def scribble(stage, y=0.0):
    stage.use_tool("marker")
    stage.on_mouse_press(np.array([-5, y, 0.0]), 1, 0)
    for k in range(10):
        stage.on_mouse_drag(np.array([-5 + 0.2 * k, y + 0.1 * k, 0]), np.zeros(3), 1, 0)
    stage.on_mouse_release(np.zeros(3), 1, 0)
    stage.use_tool("pointer")


def button(stage, name):
    return stage.box.places[len(stage.box.places) - len(stage.box.buttons):][::-1][[b[0] for b in stage.box.buttons].index(name)][0]


def kinds(stage):
    stage.put_away()
    return [tab.visual.kind if tab.visual else None for tab in stage.tabs]


# ---- Tabs -------------------------------------------------------------------

def test_plus_is_right_above_the_graph(stage):
    left, right, bottom, top = stage.strip.plus
    assert style.PLOT[3] <= bottom < style.PLOT[3] + 0.1 and left > style.PLOT[0] and right < style.PLOT[1]
    click(stage, stage.strip.plus)
    assert len(stage.tabs) == 2 and stage.current == 1 and stage.visual is None


def test_drawings_belong_to_their_tab(stage):
    ask(stage, "plot x^2")
    scribble(stage)
    click(stage, stage.strip.plus)
    assert not stage.board.ink.lines
    scribble(stage)
    scribble(stage, 1)
    ask(stage, "new tab", "circle")
    assert [len(tab.visual.ink.lines if tab.visual else tab.blank.ink.lines) for tab in stage.tabs] == [1, 2, 0]
    click(stage, stage.strip.boxes[0])
    assert stage.visual.kind == "plot" and len(stage.board.ink.lines) == 1
    ask(stage, "undo")
    assert not stage.board.ink.lines
    ask(stage, "go to tab 2")
    assert len(stage.board.ink.lines) == 2


def test_only_the_open_tab_is_drawn(stage):
    ask(stage, "plot x^2", "highlight the curve", "new tab", "saddle", "new tab", "circle")
    for i in (0, 1, 2, 1):
        ask(stage, f"tab {i + 1}")
        on = {id(m) for m in stage.mobjects}
        for k, tab in enumerate(stage.tabs):
            assert all((id(m) in on) == (k == i) for m in tab.visual.mobjects), (i, k)


def test_undo_stays_in_its_tab(stage):
    ask(stage, "plot x^2", "taylor series", "new tab", "circle")
    ask(stage, "undo")
    assert stage.visual is None or stage.visual.kind == "shape"
    ask(stage, "tab 1", "undo")
    assert stage.visual.kind == "plot"


def test_closing_and_reopening(stage):
    ask(stage, "plot x^2", "new tab", "circle", "new tab", "saddle")
    click(stage, stage.strip.crosses[0])
    assert kinds(stage) == ["shape", "surface"] and stage.visual.kind == "surface"
    ask(stage, "close this tab")
    assert stage.visual.kind == "shape" and len(stage.tabs) == 1
    ask(stage, "reopen tab", "reopen the closed tab")
    assert kinds(stage) == ["plot", "shape", "surface"]
    assert "no closed tab" in ask(stage, "reopen tab")
    ask(stage, "close tab", "close tab", "close tab")
    assert len(stage.tabs) == 1 and stage.visual is None
    ask(stage, "close tab", "reopen tab")
    assert len(stage.tabs) == 1 and stage.visual is not None


def test_tabs_run_out(stage):
    for _ in range(MOST - 1):
        ask(stage, "new tab")
    stage.message = ""
    assert "Close one" in ask(stage, "new tab") and len(stage.tabs) == MOST
    assert stage.strip.plus[1] <= style.SIDE[1] + 0.05


def test_names(stage):
    ask(stage, "circle", "rename this tab to Warm Up")
    assert stage.tabs[0].title == "Warm Up"
    ask(stage, "plot x^2")
    assert stage.tabs[0].title == "Warm Up"
    ask(stage, "rename tab")
    stage.on_text("B")
    stage.on_key_press(KEY_ENTER, 0)
    assert stage.tabs[0].title == "B" and not stage.box.open


def test_a_graph_in_a_new_tab(stage):
    ask(stage, "plot x^2", "show me a circle in a new tab")
    assert kinds(stage) == ["plot", "shape"] and stage.current == 1


@pytest.mark.parametrize("said, meant", [
    ("new tab", ("new", None)), ("open a new tab", ("new", None)), ("Add another tab.", ("new", None)), ("next tab", ("go", "next")), ("go to the second tab", ("go", 1)),
    ("switch to tab three", ("go", 2)), ("go back to the previous tab", ("go", "previous")), ("show me the first tab", ("go", 0)), ("the last tab", ("go", "last")), ("close the third tab", ("close", 2)),
    ("close tab", ("close", None)), ("save", ("save", None)), ("save this", ("save", None)), ("save everything", ("save", None)), ("save my work", ("save", None)), ("save it as Lesson 1", ("save as", "Lesson 1")),
    ("save this as Chain Rule", ("save as", "Chain Rule")), ("Save as", ("save as", "")), ("open a file", ("open", None)), ("open a previous save", ("open", None)), ("load a save", ("open", None)),
    ("open lesson 1", ("open named", "1")), ("open the file called derivatives", ("open named", "derivatives")), ("open last session", ("open named", "Last session")), ("quit", ("quit", None)), ("new file", ("file new", None))])
def test_reading(said, meant):
    assert read_tabs(said) == meant


@pytest.mark.parametrize("entry", [e for column in COLUMNS for _, entries in column for pair in entries for e in pair]
                         + ["add sin x", "close up", "another one", "add another", "undo", "table of values", "rename a to 3", "go to 5", "next", "show me a taylor series", "restore", "make it smaller"])
def test_graphs_are_not_taken_for_tabs(entry):
    assert read_tabs(entry) is None


# ---- The menu bar -------------------------------------------------------------

def test_every_item_does_something(stage):
    for name, items in MENUS.items():
        for item in filter(None, items):
            stage.quit_interaction = False
            ask(stage, "new file")
            stage.dismiss()
            ask(stage, "plot x^2", "new tab", "plot x^3")
            stage.message = ""
            click(stage, stage.bar.heads[name])
            assert stage.bar.open == name
            click(stage, dict(stage.bar.rows)[item[2]])
            assert stage.bar.open is None
            fine = not stage.message or item[2] in ("reopen tab", "undo")
            assert fine or item[2].startswith("clear"), (item, stage.message)
            stage.dismiss()


def test_menu_closes(stage):
    ask(stage, "circle")
    for leave in (lambda: stage.on_key_press(KEY_ESCAPE, 0), lambda: click(stage, stage.bar.heads["File"]), lambda: click(stage, (0, 0, 0, 0))):
        click(stage, stage.bar.heads["File"])
        assert stage.bar.open
        leave()
        assert stage.bar.open is None
    assert stage.dragging is None  # the last click went no further than the menu


def test_shortcuts(stage):
    stage.on_key_press(ord("t"), CTRL)
    stage.update_mobjects(1 / 30)
    assert len(stage.tabs) == 2
    stage.on_key_press(ord("w"), CTRL)
    stage.update_mobjects(1 / 30)
    assert len(stage.tabs) == 1
    ask(stage, "circle")
    stage.on_key_press(ord("s"), CTRL)
    stage.update_mobjects(1 / 30)
    assert stage.box.open and stage.box.heading == "Save as"
    stage.on_key_press(KEY_ESCAPE, 0)
    assert not stage.box.open


# ---- Files ----------------------------------------------------------------------

def test_save_and_open(stage, tmp_path):
    ask(stage, "plot x^2", "add a point at x = 1", "highlight the curve")
    scribble(stage)
    ask(stage, "new tab")
    scribble(stage)
    ask(stage, "new tab", "3x3 matrix", "double j-hat", "rename tab to Matrix", "tab 1", "save as Lesson 1")
    assert (tmp_path / "Lesson 1.numero").is_file() and not stage.unsaved
    matrix = {k: p.get() for k, p in stage.tabs[2].visual.parts().items()}
    ask(stage, "new file")
    assert kinds(stage) == [None] and stage.file is None
    ask(stage, "open the file lesson one")
    assert not stage.message and kinds(stage) == ["plot", None, "matrix"] and stage.current == 0 and not stage.unsaved
    assert len(stage.visual.ink.lines) == 1 and len(stage.tabs[1].blank.ink.lines) == 1 and len(stage.visual.markup.items) == 2
    assert stage.tabs[2].title == "Matrix"
    assert str({k: p.get() for k, p in stage.tabs[2].visual.parts().items()}) == str(matrix)
    ask(stage, "tab 3", "double i-hat", "undo")
    assert str({k: p.get() for k, p in stage.visual.parts().items()}) == str(matrix) and not stage.message


def test_opened_graphs_still_take_requests(stage):
    ask(stage, "taylor series", "degree 7", "save as a", "new file", "open a", "degree 9", "make the centre 1")
    assert not stage.message and stage.visual.degree.target == 9 and stage.visual.kind == "taylor"
    assert stage.unsaved


def test_typing_a_name(stage, tmp_path):
    ask(stage, "circle", "save")
    assert stage.box.typed == "Circle"
    for c in "Sheet?":
        stage.on_text(c)
    stage.on_key_press(KEY_BACKSPACE, 0)
    click(stage, button(stage, "Save"))
    assert (tmp_path / "Sheet.numero").is_file() and not stage.box.open
    ask(stage, "save as")
    stage.on_key_press(KEY_BACKSPACE, 0)
    stage.on_key_press(KEY_ENTER, 0)
    assert stage.box.open and "name" in stage.box.problem  # says so there, and waits


def test_replacing_asks_first(stage, tmp_path):
    ask(stage, "circle", "save as one", "new file", "plot x^2")
    before = (tmp_path / "one.numero").read_text(encoding="utf-8")
    ask(stage, "save as One")
    assert stage.box.open and (tmp_path / "one.numero").read_text(encoding="utf-8") == before
    ask(stage, "cancel")
    assert not stage.box.open
    ask(stage, "save as one", "replace")
    assert (tmp_path / "one.numero").read_text(encoding="utf-8") != before and not stage.unsaved
    assert len(saving.saves(tmp_path)) == 1


def test_unsaved_work_is_asked_about(stage):
    ask(stage, "circle", "save as one", "plot x^2", "open one")
    assert stage.box.open and stage.visual.kind == "plot"
    click(stage, button(stage, "Cancel"))
    assert stage.visual.kind == "plot"
    ask(stage, "open a file")
    click(stage, stage.box.places[0][0])
    click(stage, button(stage, "Don't save"))
    assert stage.visual.kind == "shape"
    ask(stage, "plot x^2", "open one")
    click(stage, button(stage, "Save"))
    assert stage.visual.kind == "plot"  # saved over "one", then opened it


def test_leaving_keeps_unsaved_work(stage, tmp_path):
    stage.keep_last()
    assert not list(tmp_path.iterdir())
    ask(stage, "circle")
    stage.keep_last()
    ask(stage, "new file")
    stage.dismiss()
    stage.replace_all([type(stage.tabs[0])()], 0)
    ask(stage, "open last session")
    assert stage.visual.kind == "shape"


@pytest.mark.parametrize("spoil", [lambda s: s[:len(s) // 2], lambda s: "", lambda s: "[1, 2]", lambda s: s.replace('"Plot"', '"Nothing"').replace('"kind"', '"kinds"'),
                                   lambda s: s.replace('"app":"numero"', '"app":"other"'), lambda s: s.replace('"version":1', '"version":99'), lambda s: s.replace('"tabs"', '"tibs"')])
def test_a_bad_file_changes_nothing(stage, tmp_path, spoil):
    ask(stage, "plot x^2", "save as one")
    path = tmp_path / "one.numero"
    path.write_text(spoil(path.read_text(encoding="utf-8")), encoding="utf-8")
    visual = stage.visual
    assert ask(stage, "open one") and stage.visual is visual and visual.mobjects[0] in stage.mobjects


def test_reading_a_file_never_runs_it():
    for bad in (["__import__", "os"], ["eval", {"symbol": "x", "real": True}], ["Lambda"]):
        with pytest.raises(KeyError):
            saving.decode({"~": "maths", "v": bad})
    with pytest.raises(KeyError):
        saving.decode({"~": "object", "v": "os.system"})


def test_a_failed_save_keeps_the_old_one(tmp_path, monkeypatch):
    path = tmp_path / "a.numero"
    saving.write(path, {"tabs": [1]})
    monkeypatch.setattr(saving.os, "replace", lambda *_: (_ for _ in ()).throw(OSError(28, "No space left")))
    with pytest.raises(saving.SaveError, match="No space"):
        saving.write(path, {"tabs": [2]})
    assert json.loads(path.read_text(encoding="utf-8"))["tabs"] == [1] and len(list(tmp_path.iterdir())) == 1


@pytest.mark.parametrize("name, kept", [("a/b: c?", "a b c"), (" x. ", "x"), ("..", None), ("CON", None), ("com1", None), ("été", "été"), ("k.numero", "k"), ("", None)])
def test_names_allowed_everywhere(name, kept):
    if kept is None:
        with pytest.raises(saving.SaveError):
            saving.tidy_name(name)
    else:
        assert saving.tidy_name(name) == kept


def test_values_survive():
    x = sp.Symbol("x", real=True)
    for value in (None, True, 3, 2.5, float("inf"), 1 + 2j, "a", (1, [2, (3,)]), {"a": {1, 2}, 3: None}, sp.sin(x) / x + sp.pi, sp.Piecewise((x, x < 1), (sp.exp(x), True)), sp.Rational(1, 3), sp.Abs(x) ** 2):
        assert saving.decode(json.loads(json.dumps(saving.encode(value)))) == value


@pytest.mark.parametrize("name, example", [pair for column in COLUMNS for _, entries in column for pair in entries])
def test_every_graph_saves(stage, name, example):
    """The same picture comes back, for everything on the list."""
    ask(stage, example)
    before = stage.visual
    for _ in range(160):
        before.step(1 / 20)
    for moving in (getattr(before, "motion", None), getattr(before, "spin", None), getattr(before, "o", {}).get("motion")):
        if hasattr(moving, "options"):
            moving.set(False)
            moving.draw()
    after = stage.unpacked(json.loads(json.dumps(stage.packed())))[0][0].visual
    for _ in range(160):
        before.step(1 / 20)
        after.step(1 / 20)
    assert type(after) is type(before) and after.title == before.title
    for i, (one, other) in enumerate(zip(before.mobjects, after.mobjects, strict=True)):
        if before.kind == "field" and one is getattr(before, "drift", None):
            continue  # dots let go at random
        for a, b in zip(one.get_family(), other.get_family(), strict=True):
            a, b = a.get_points(), b.get_points()
            assert a.shape == b.shape and (not len(a) or np.abs(a - b).max() < 0.02), i
