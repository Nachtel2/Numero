"""The one long-lived manim scene that every visual appears on."""
from __future__ import annotations

import logging
import queue
import re

import numpy as np
import screeninfo

from mathaide import style
from mathaide.manim import FRAME_SHAPE as FRAME, Scene, Window
from mathaide.pieces import Fill, Stroke, circle, rectangle, text, text_width
from mathaide.request import NotUnderstood, Request, RequestError, parse
from mathaide.groups import read_joining
from mathaide.shapes import IN_SPACE, ON_PAPER, ShapeError
from mathaide.edits import apply_edits
from mathaide.analysis import x
from mathaide.graphs import MOST_CURVES, y
from mathaide.ink import Ink, Toolbar, read_tool
from mathaide.knobs import apply_knobs
from mathaide.menu import Menu, read_menu
from mathaide.marks import Editor, Marks, read, split
from mathaide.system import SYSTEM, monitor_scale, pick_monitor, window_size
from mathaide.examples import matrix_examples
from mathaide.saving import carry_marks, encode_marks, settle_view
from mathaide.tabs import Blank, Tabs
from mathaide.visuals import VISUALS, examples_for, visual_for

log = logging.getLogger(__name__)
# What "a different size" moves on to.
OTHER_SIZES = {(2, 2): (3, 3), (3, 3): (2, 3), (2, 3): (3, 2)}
HINT = "debug: type a request, e.g.  show me a taylor series"

KEY_BACKSPACE, KEY_ENTER, KEY_ESCAPE = 0xFF08, 0xFF0D, 0xFF1B
KEY_KEYPAD_ENTER, KEY_F2, KEY_F3, KEY_F4 = 0xFF8D, 0xFFBF, 0xFFC0, 0xFFC1
KEY_UP, KEY_DOWN = 0xFF52, 0xFF54
KEY_TAB = 0xFF09
MOD_SHIFT, MOD_CTRL = 1, 2 | 64  # or Command, on a Mac
LISTEN_KEY = "Command+L" if SYSTEM == "macos" else "F2"

UNDO = r"\W*(?:please )?(?:undo|go back|take that back|never ?mind)(?: that| it| please)*\W*"


class StageWindow(Window):
    """manim's window, kept on one named monitor and passing typed text through."""

    def __init__(self, monitor: str | int, size: tuple[int, int]):
        self.chosen_monitor = pick_monitor(screeninfo.get_monitors(), monitor)
        self.mouse_at = None
        super().__init__(position_string="OO", size=window_size(size, self.chosen_monitor, monitor_scale(self.chosen_monitor)))
        self.exit_key = None

    def get_monitor(self, index):
        return self.chosen_monitor

    def position_from_string(self, _):
        m, (w, h) = self.monitor, self.default_size
        return m.x + max(0, (m.width - w) // 2), m.y + max(0, (m.height - h) // 2)

    def on_key_press(self, symbol, modifiers):
        super().on_key_press(symbol, modifiers)
        return True  # handled: stops pyglet's default of closing the window on Esc

    def pixel_coords_to_space_coords(self, px, py, relative=False):
        """Mouse positions on the flat screen, even while the 3D camera is turned."""
        # pyglet's own size, not self.size: on a Mac's Retina screen the mouse is
        # counted in pixels, while self.size can be in points, half as many.
        width, height = self._window.get_size()
        point = np.array([px * FRAME[0] / width, py * FRAME[1] / height, 0.0])
        return point if relative else point - [FRAME[0] / 2, FRAME[1] / 2, 0]

    def on_mouse_motion(self, x, y, dx, dy):
        self.mouse_at = x, y
        super().on_mouse_motion(x, y, dx, dy)

    def on_mouse_press(self, x, y, button, mods):
        self.mouse_at = x, y
        super().on_mouse_press(x, y, button, mods)

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        """Measures the movement itself: a Mac reports it in points, not pixels."""
        if self.mouse_at is not None:
            dx, dy = x - self.mouse_at[0], y - self.mouse_at[1]
        self.mouse_at = x, y
        super().on_mouse_drag(x, y, dx, dy, buttons, modifiers)

    def on_text(self, typed: str):
        if self.scene:
            self.scene.on_text(typed)


class Before:
    """How the marks were, in a visual's history of what "undo" goes back to."""

    def __init__(self, visual):
        self.ink = visual.ink.lines
        self.marks = visual.markup.snapshot() if hasattr(visual, "markup") else None

    def put_back(self, visual):
        visual.ink.lines, visual.ink.changed = self.ink, True
        if self.marks:
            visual.markup.restore(self.marks)


class Stage(Tabs, Scene):
    default_camera_config = dict(background_color=style.BACKGROUND)
    listener = None  # what F2 mutes
    debug = False  # show a text box standing in for voice input

    def setup(self):
        self.camera.fps = 60
        self.visual = None
        self.earlier: list = []  # visuals shown before this one, for "undo"
        self.example = 0      # which of the visual's examples is showing
        self.chosen = False   # whether the function on screen was asked for by name
        self.dragging = None
        self.requests: queue.Queue[tuple[str, bool]] = queue.Queue()
        self.typed, self.message, self.clock = "", "", 0.0
        self.history: list[str] = []
        self.recall = 0
        self.prompt_box = Fill(style.PANEL).draw(rectangle(*style.PROMPT))
        self.prompt_words = Fill(style.INK)
        self.prompt_hint = Fill(style.MUTED)
        self.prompt_message = Fill(style.HANDLE)
        self.voice, self.voice_shown = ("", ""), ("", "")
        self.voice_dot, self.voice_words = Fill(style.MUTED), Fill(style.MUTED)
        self.caret = Stroke(style.ACCENT, 3)
        self.prompt = [self.prompt_message, self.voice_dot, self.voice_words]
        if self.debug:
            self.prompt = [self.prompt_box, self.prompt_words, self.prompt_hint, *self.prompt, self.caret]
        for depth, piece in enumerate(self.prompt):
            piece.set_z_index(1000 + depth)
            piece.fix_in_frame()
        self.add(*self.prompt)
        self.blank, self.rubbed = Blank(), None
        self.overlay: list = []  # the marks' pieces that are on the scene
        self.tools = Toolbar()
        if self.window:  # a saved picture has no use for them
            self.add(*self.tools.mobjects)
        self.menu = Menu()
        if self.window:
            self.add(*self.menu.mobjects)
        self.setup_tabs()
        self.draw_prompt()
        self.sync()

    # -- Requests ------------------------------------------------------------

    def submit(self, request: str, spoken: bool = False):
        """Ask for something. Safe to call from another thread (e.g. a listener)."""
        self.requests.put((request, spoken))

    def hearing(self, state: str, words: str | None = None):
        """What the listener is up to, and what it last heard. Safe from another thread."""
        self.voice = state, self.voice[1] if words is None else words

    def handle(self, request: str, spoken: bool = False):
        try:
            wanted = read_menu(request) if self.window else None
            if wanted is not None or not self.handle_tabs(request):
                self.dismiss()
                if wanted is None:
                    self.apply(request)
                    self.touch()
            self.show_menu(bool(wanted))  # anything else that worked is worth seeing
            self.bar.show(None)
            self.message = ""
        except NotUnderstood as problem:
            self.message = "" if spoken else str(problem)  # people say other things too
        except RequestError as problem:
            self.message = str(problem)
            if self.debug:
                print(f"{request!r} -> refused: {problem}", flush=True)
        except Exception:  # a bad request must never take the lesson down
            log.exception("Couldn't draw %r", request)
            self.message = "Something went wrong drawing that; details are in the terminal."
        self.draw_prompt()

    # -- Marks and ink --

    @property
    def board(self):
        """Whatever is being marked: the visual, or the empty stage."""
        return self.visual or self.blank

    def sync(self):
        """Put the pieces that marks need on the scene, and take away the rest."""
        marks = self.visual.markup.mobjects if self.visual else []
        wanted = [*marks, *(self.board.ink.mobjects if self.board.ink.lines or self.board.ink.drawing else [])]
        now, then = set(map(id, wanted)), set(map(id, self.overlay))
        if now != then:
            self.remove(*(m for m in self.overlay if id(m) not in now))
            self.add(*(m for m in wanted if id(m) not in then))
        self.overlay = wanted

    def remember(self):
        """Let "undo" take back what's about to be marked."""
        self.board.past = [*getattr(self.board, "past", [])[-49:], Before(self.board)]

    def undo_mark(self, request) -> bool:
        past = getattr(self.board, "past", None)
        if not past or not isinstance(past[-1], Before) or not re.fullmatch(UNDO, request.lower()):
            return False
        past.pop().put_back(self.board)
        self.sync()
        self.report(request, ["undone"])
        return True

    def show_menu(self, wanted: bool):
        """Drop down the list of what to ask for, or put it away."""
        if wanted != self.menu.open:
            self.remove(*self.menu.mobjects)
            self.menu.show(wanted)
            self.add(*self.menu.mobjects)

    def use_tool(self, tool: str, colour: str | None = None):
        if tool == "clear":
            if self.board.ink.lines:
                self.remember()
                self.board.ink.lines, self.board.ink.changed = [], True
                self.sync()
        elif tool in style.COLOURS:
            self.tools.choose("marker", tool)
        else:
            self.tools.choose(tool, colour)

    def mark(self, request: str) -> bool:
        """Highlight, point at or fence off part of a visual, if that's what was asked."""
        if hasattr(self.visual, "said_first"):  # it has its own names for its parts
            before = self.visual.snapshot()
            if (note := self.visual.said_first(request)) is not None:
                self.visual.past = [*self.visual.past[-49:], before]
                self.visual.dirty = True
                self.report(request, [note])
                return True
        change = read(self.visual.reword(request) if hasattr(self.visual, "reword") else request)
        if change is None:
            return False
        if change.function is not None and not (self.visual and self.visual.uses_function and self.visual.f.expr.equals(change.function)):
            self.show_visual(visual_for("plot", {})({"function": change.function}))
            self.chosen = True
        if self.visual is None:
            if change.which == "maybe" or change.kind in ("remove", "recolour", "move"):
                return False
            raise RequestError("There's nothing to mark yet. Try: plot x^2")
        before = Before(self.visual)
        notes = Editor(self.visual, self.visual.markup, change).run()
        if notes is None:
            return False
        self.visual.past = [*getattr(self.visual, "past", [])[-49:], before]
        self.sync()
        self.report(request, notes)
        return True

    def apply(self, request: str):
        if self.undo_mark(request):
            return
        if grown := self.visual.grown(request) if self.visual else None:
            params, note = grown
            self.regrow(params.pop("kind", self.visual.kind), params)
            self.report(request, [note])
            return
        if tool := read_tool(request):
            wiped = tool[0] == "clear" and not self.board.ink.lines
            self.use_tool(*tool)
            if not wiped or re.search(r"draw|ink|board|screen|marker|pen", request.lower()):
                self.report(request, [tool[0]])
                return
        if parts := split(request):
            for part in parts:
                self.apply(part)
            return
        if self.mark(request):
            return
        if re.fullmatch(UNDO, request.lower()) and self.earlier and not getattr(self.visual, "past", None):
            self.show_visual(self.earlier.pop(), again=True)  # nothing left to undo here, so step back
            self.report(request, ["back to what was there before"])
            return
        if hasattr(self.visual, "parts"):
            changes = apply_edits(request, self.visual)
            if changes is not None:
                self.report(request, changes)
                return
        joined = self.joined(request)
        if self.visual and not joined:
            changes = apply_knobs(request, self.visual)
            if changes is not None:
                self.visual.dirty = True
                self.report(request, changes)
                return
        wanted = joined or self.other_dimension(request) or parse(request)
        if self.debug:
            print(f"{request!r} -> {wanted.kind or 'about current'} {wanted.params or '(use an example)'}", flush=True)
        params, current = dict(wanted.params), self.visual
        kind = self.choose_kind(wanted)
        if params.pop("of", None):  # "the gradient field" of the surface or contour map on screen
            params["gradient"] = getattr(current, "asked", {}).get("height", x * y / 2)
        if "more" in params:  # "add cos x" to the function on screen
            shown = [f.expr for f in current.all] if kind == "several" and current is not None and current.kind == "several" else [current.f.expr] if current is not None and current.uses_function else []
            params = {"functions": [*shown, *params["more"]]}
            if len(params["functions"]) > MOST_CURVES:
                raise RequestError(f"I can plot up to {MOST_CURVES} functions together.")
            if len(shown) and current.kind in ("plot", "several"):
                self.chosen = True
                self.regrow(kind, params | ({"show": current.show.value} if current.kind == "several" else {}))
                return
            if len(params["functions"]) == 1:
                kind, params = "plot", {"function": params["functions"][0]}
        same = current is not None and kind == current.kind
        size = params.pop("size", None)
        if size == "other":
            size = OTHER_SIZES.get(current.size if same else (2, 2), (2, 2))
        if "derive" in params:
            params["matrices"] = self.derived(params.pop("derive"), params.get("matrices"), size)
        if kind == "matrix" and "matrices" not in params:
            if same and size in (None, current.size):
                size = current.size
            else:
                wide = len(params["vectors"][0]) if "vectors" in params else 2
                self.show_example(kind, {"size": size or (wide, wide)} | params)
                return
        if kind == "vector" and "vectors" not in params:
            crossing = params.get("operation") == "cross"
            wanted_dims = size or (3 if crossing else current.dims if same else 2)
            if same and wanted_dims != current.dims and size is None and not wanted.fresh:
                # "now the cross product": lift the vectors on screen into space
                params["vectors"] = [(*v, 0.0) for v in current.carry_over()["vectors"]]
            elif not same or wanted_dims != current.dims:
                self.show_example(kind, {"size": wanted_dims} | params)
                return
            size = wanted_dims
        elif kind == "vector" and params.get("operation") == "cross":
            params["vectors"] = [(*v, 0.0) if len(v) == 2 else v for v in params["vectors"]]
        unchanged = kind == "vector" and same and "vectors" not in params
        visual = type(current) if unchanged else visual_for(kind, params)
        if np.isinf(params.get("at", 0.0)) and kind != "limit":
            raise RequestError("Only limits can go to infinity.")
        named = bool(visual.subjects & set(params))  # did they say what it's of?
        if kind == "shape" and same and wanted.fresh:  # carry on from the shape on screen
            listed = [e["shape"] for e in examples_for(kind, params)]
            if current.shape.name in listed and listed[self.example % len(listed)] != current.shape.name:
                self.example = listed.index(current.shape.name)
            while not named and len(set(listed)) > 1 and listed[(self.example + 1) % len(listed)] == current.shape.name:
                self.example += 1  # "another shape" should be a different one

        if kind == "data" and same:
            if not named and not wanted.context and not current.own and "chart" in params:
                # A new chart: another example of it, rather than whatever is on screen.
                self.show_example(kind, params, self.example + 1 if params["chart"] == current.chart else 0)
                return
            if named:  # "x^3", or other numbers, in the chart on screen
                kept = current.carry_over() if "function" in params and current.uses_function else {}
                params = {k: kept[k] for k in ("over", "count") if k in kept} | {"chart": current.chart} | params
                visual = visual_for(kind, params)
        if same and not named:
            if wanted.fresh or not (params or wanted.context):
                self.show_example(kind, params | ({"size": size} if size else {}), self.example + 1)
            elif not params:
                current.reveal = 0.0  # "show me the taylor series again"
            elif current.needs_rebuild(params):
                kept = current.carry_over()
                if visual.uses_function and "wave" not in kept:
                    kept["function"] = current.f.expr
                self.show_visual(visual(kept | params))
            else:
                if hasattr(current, "snapshot"):
                    current.past.append(current.snapshot())  # so "undo" covers these too
                current.update(params)
                current.dirty = True
            return
        if named:
            if kind == "shape" and same and wanted.fresh and "shape" in params and not {"given", "measures", "sort"} & set(params) and params["shape"] == current.shape.name:
                self.show_example(kind, params, self.example + 1)  # "another triangle"
                return
            if same and not visual.uses_function and not current.needs_rebuild(params):
                if hasattr(current, "snapshot") and kind != "shape":
                    current.past.append(current.snapshot())
                current.update(params)
                current.dirty = True
                return
            if same and "wave" in params:
                params = current.carry_over() | params
            self.show_visual(visual(params))
            self.chosen = bool({"function", "functions", "height", "gradient"} & set(params))
            return

        # The same f(x, y) as a surface, a contour map or a gradient field.
        two = getattr(current, "asked", {})
        two = two.get("height", two.get("gradient"))
        if two is not None and kind in ("surface", "contour", "field") and not wanted.fresh and (self.chosen or wanted.context) and kind != current.kind:
            self.show_visual(visual_for(kind, {})({"gradient" if kind == "field" else "height": two} | {k: v for k, v in params.items() if k != "gradient"}))
            self.chosen = True
            return
        # A new topic with nothing named: keep a function they chose, if it works there.
        both = current is not None and current.uses_function and visual.uses_function and kind != "several"
        if both and not wanted.fresh and (self.chosen or wanted.context):
            try:
                self.show_visual(visual({"function": current.f.expr} | params))
                return
            except RequestError:
                pass
        self.show_example(kind, params)

    def joined(self, text: str):
        """Adding a shape to those on screen, or taking one away."""
        if self.visual is None or self.visual.kind != "shape":
            return None
        try:
            params = read_joining(text, self.visual.shape, self.visual.sizes())
        except ShapeError as error:
            raise RequestError(str(error)) from error
        return params and Request("shape", params)

    def other_dimension(self, text: str):
        """ "Make it 3D" and "make it flat", for a shape or a function of x and y."""
        if "height" in getattr(self.visual, "asked", {}) and (m := re.fullmatch(r"\W*(?:now |please |can you |show |make |turn |see |do )*(?:it|that|this)?(?: in| into| as)?(?: a)? ?(3-?d|2-?d|flat|solid)\W*", text.lower())):
            return Request("contour" if m[1][0] in "2f" else "surface", {"height": self.visual.asked["height"]})
        if self.visual is None or self.visual.kind != "shape" or \
                not (m := re.fullmatch(r"\W*(?:now |please |can you |show |make |turn |do )*(?:it|that|this)?(?: in| into)?(?: a)? ?(3-?d|2-?d|flat|solid|three dimensional)(?: shape| version)?\W*", text.lower())):
            return None
        table, shape = ON_PAPER if m[1][0] in "2f" else IN_SPACE, self.visual.shape
        if hasattr(shape, "members"):
            return Request("shape", {"group": [{"shape": table.get(one.name, one.name)} for one in shape.members], "inside": shape.inside})
        name = shape.name
        turned = table.get(name, name)
        return Request("shape", {"shape": turned} | ({"n": round(self.visual.sizes()["sides"])} if name == "polygon" and turned == "prism" else {}))

    def report(self, request, changes):
        if self.debug:
            print(f"{request!r} -> {'; '.join(changes)}", flush=True)

    def derived(self, what: str, given, size=None) -> list:
        """The inverse (shown undoing the original) or transpose of a matrix."""
        if given and len(given) > 1:
            raise RequestError(f"I can show the {what} of one matrix at a time.")
        if given:
            m = np.array(given[0])
        elif size is None and self.visual and self.visual.kind == "matrix":
            m = self.visual.total()
        elif size and size[0] != size[1]:
            m = np.array(matrix_examples(size)[0])
        else:
            n = size[0] if size else 2
            m = np.eye(n) + 2 * np.eye(n, k=1)  # its inverse is whole numbers too
        if what == "transpose":
            return [tuple(map(tuple, m.T.tolist()))]
        if m.shape[0] != m.shape[1]:
            raise RequestError("Only square matrices can have an inverse.")
        if np.linalg.matrix_rank(m, tol=1e-9) < len(m):
            raise RequestError("That matrix has no inverse: its determinant is 0.")
        return [tuple(map(tuple, a.tolist())) for a in (np.linalg.inv(m), m)]

    def show_example(self, kind: str, params: dict, start: int = 0):
        """Fill in whatever a request left out, from the first example that suits it."""
        examples = examples_for(kind, params)
        count = len(examples)
        order = [(start + i) % count for i in range(count)]
        if "at" in params:  # "a limit at infinity" should be about infinity
            order.sort(key=lambda i: examples[i].get("at") != params["at"])
        problem = None
        for i in order:
            try:
                settings = examples[i] | params
                built = visual_for(kind, settings)(settings)
            except RequestError as error:
                problem = problem or error
                continue
            self.show_visual(built)
            self.example, self.chosen = i, False
            return
        raise problem

    def choose_kind(self, wanted) -> str:
        """Work out what a request is about when it doesn't say."""
        current, params = self.visual, wanted.params
        if wanted.kind == "vector" and current and current.kind == "matrix" \
                and [len(v) for v in params.get("vectors", [])] == [current.size[1]] and "operation" not in params and not wanted.fresh:
            return "matrix"  # "vector (1, 2)" sets the vector being transformed
        if wanted.kind == "any":
            kinds = list(VISUALS)
            return kinds[(kinds.index(current.kind) + 1) % len(kinds)] if current else "taylor"
        if wanted.kind:
            return wanted.kind
        if "matrices" in params:
            return "matrix"
        if "vectors" in params and not (current and current.kind in ("vector", "matrix")):
            return "vector"
        if current and "function" in params and current.kind in ("several", "piecewise"):
            return "plot"
        if current and not ("function" in params and not current.uses_function):
            return current.kind
        return "taylor" if wanted.fresh and not params else "plot"

    def show_visual(self, visual, again=False):
        if self.visual:
            self.remove(*self.visual.mobjects)
            if not again:
                self.earlier = [*self.earlier[-9:], self.visual]
        self.visual, self.dragging = visual, None
        self.prepare(visual, again)
        visual.step(0.0)
        self.put_on_scene(visual)
        self.sync()

    def regrow(self, kind, params):
        """A bigger or smaller version of what's on screen, with everything drawn on it and the same view."""
        old = self.visual
        self.show_visual(visual_for(kind, params)(params))
        self.carry_drawings(old)

    def carry_drawings(self, old):
        new = self.visual
        if type(new) is type(old) or old.plane.__class__ is new.plane.__class__ and {old.kind, new.kind} <= {"plot", "several", "implicit"}:
            if old.plane.remember() != old.first_view:
                new.plane.restore(old.plane.remember())
                settle_view(new.plane)
        new.ink.lines, new.ink.changed = list(old.ink.lines), True
        carry_marks(new, encode_marks(old))
        new.dirty = True
        self.sync()

    def prepare(self, visual, again=False):
        """What every visual has besides its picture: marks, ink, and what "undo" and "reset" go back to."""
        if not hasattr(visual, "markup"):
            visual.markup, visual.ink = Marks(visual), Ink(visual.plane)
        visual.first_view = visual.plane.remember()
        if hasattr(visual, "snapshot") and not again:
            visual.past, visual.at_first = [], visual.snapshot()

    def put_on_scene(self, visual):
        # manim draws equal depths in one blended pass, which muddies overlapping
        # fills; distinct depths keep every piece crisp and in the order listed.
        for depth, piece in enumerate(visual.mobjects):
            piece.set_z_index(depth)
            if not any(piece is solid for solid in visual.solids):
                piece.fix_in_frame()
        self.add(*visual.mobjects)
        self.aim_camera()

    def aim_camera(self):
        """Use the visual's 3D camera position, or manim's usual flat one."""
        view = getattr(self.visual.plane, "frame", None)
        if view is None:
            self.frame.to_default_state()
            return
        self.frame.set_points(view.get_points())
        self.frame.set_orientation(view.get_orientation())
        self.frame.set_field_of_view(view.get_field_of_view())

    # -- Frame loop ----------------------------------------------------------

    def update_mobjects(self, dt):
        while True:
            try:
                self.handle(*self.requests.get_nowait())
            except queue.Empty:
                break
        if self.visual:
            self.visual.step(dt)
            self.aim_camera()
            self.visual.markup.step(dt)
        self.board.ink.step()
        self.draw_tabs()
        if self.voice != self.voice_shown:
            self.draw_voice()
        before, self.clock = self.clock, self.clock + dt
        if int(before * 2) != int(self.clock * 2):
            self.draw_caret()
        super().update_mobjects(dt)

    def draw_voice(self):
        self.voice_shown = state, words = self.voice
        right, y = style.SIDE[1], style.TITLE_Y
        says = {"starting": "getting ready to listen", "hearing": "listening", "thinking": "one moment",
                "called": "yes?", "muted": f"muted ({LISTEN_KEY} to listen)", "broken": words}
        codeword = getattr(self.listener, "codeword", "")
        if codeword:  # most speech isn't for us, so only the dot follows it
            says |= dict.fromkeys(("hearing", "thinking"))
        says = says.get(state) or (f"“{words}”" if words else f"say “{codeword}”, then ask" if codeword else "listening")
        line = text(says.replace("$", ""), (right, y), 0.2, align="right", max_width=5.2)
        self.voice_words.draw(line)
        colour = {"hearing": style.GOOD, "called": style.GOOD, "thinking": style.ACCENT, "broken": style.HANDLE}.get(state, style.MUTED)
        self.voice_dot.set_fill(colour)
        self.voice_dot.draw(circle((line[:, 0].min() - 0.2, y + 0.07), 0.065))

    def draw_prompt(self):
        left, _, bottom, _ = style.PROMPT
        base = (left + 0.2, bottom + 0.17)
        shown = self.typed.replace("$", "")
        self.prompt_words.draw(text(shown, base, 0.26, max_width=12.8))
        quiet = not shown
        self.prompt_message.draw(text(self.message if quiet else "", base, 0.26, max_width=12.8))
        self.prompt_hint.draw(text(HINT if quiet and not self.message else "", (base[0] + 0.1, base[1]), 0.26))
        self.draw_caret()

    def draw_caret(self):
        left, _, bottom, top = style.PROMPT
        if int(self.clock * 2) % 2 or (self.message and not self.typed):
            self.caret.draw()
            return
        at = left + 0.24 + min(text_width(self.typed.replace("$", ""), 0.26), 12.8)
        self.caret.draw(rectangle(at, at, bottom + 0.1, top - 0.1)[:3] + [[0, 0, 0]])

    # -- Mouse (replaces manim's camera controls) ----------------------------

    def on_mouse_motion(self, point, d_point):
        self.tools.follow(point)
        if self.window and self.follow_panels(point):
            return
        if self.menu.open:
            self.menu.follow(point)
            if self.menu.covers(point):
                return
        if self.visual:
            plane = self.visual.plane
            self.visual.hover = plane.to_maths(point)[0] if plane.contains(point) else None
            self.visual.pointed = np.array(point) if plane.contains(point) and self.tools.tool == "pointer" else None
            self.visual.dirty = True

    def on_mouse_press(self, point, button, mods):
        if self.window and self.press_panels(point):
            return
        if self.window and (self.menu.open or self.menu.covers(point)):
            self.menu.follow(point)
            if self.menu.open and self.menu.over:
                self.submit(self.menu.over)
            elif not self.menu.open or not self.menu.inside(self.menu.box, point):
                self.show_menu(not self.menu.open)
            return
        if self.window and (tool := self.tools.hit(point)):
            self.use_tool(tool)
            return
        controls = [*self.visual.controls, self.visual.linked] if self.visual else []
        if self.tools.tool != "pointer" and not (point[0] > style.SIDE[0] - 0.2 and any(c.grab(point) for c in controls)):
            self.start_marking(point)
            return
        if not self.visual:
            return
        self.dragging = self.visual.markup.grab(point)
        if self.dragging:
            self.touch()
            self.remember()
            return
        self.dragging = self.visual.grab(point)
        if self.dragging is None:
            self.dragging = next((c for c in controls if c.grab(point)), None)
            if self.dragging:
                if self.dragging is self.visual.linked and hasattr(self.visual, "before_drag"):
                    self.visual.past = [*self.visual.past[-49:], self.visual.before_drag()]
                self.dragging.drag(point)
                self.dragging.draw()
        if self.dragging is not None:
            self.touch()
        elif self.visual.plane.contains(point):
            self.dragging = "plane"
        self.visual.dirty = True

    def start_marking(self, point):
        self.touch()
        ink = self.board.ink
        if self.tools.tool == "marker":
            self.remember()
            ink.begin(point, self.tools.colour)
            self.sync()
        else:
            self.rubbed, self.rubbing = np.array(point), False
            self.rub(point)

    def rub(self, point):
        ink = self.board.ink
        if not self.rubbing and ink.touches(self.rubbed, point):  # one sweep is one thing to undo
            self.remember()
            self.rubbing = True
        ink.rub(self.rubbed, point)
        self.rubbed = np.array(point)

    def on_mouse_drag(self, point, d_point, buttons, modifiers):
        self.tools.follow(point)
        if self.board.ink.drawing is not None:
            self.board.ink.extend(point)
            return
        if self.rubbed is not None:
            self.rub(point)
            return
        if self.dragging is None:
            return
        if self.dragging == "plane":
            self.visual.plane.pan(d_point[0], d_point[1])
            self.touch()
        else:
            self.dragging.drag(point)
        self.visual.hover = None
        self.visual.dirty = True

    def on_mouse_release(self, point, button, mods):
        self.board.ink.finish()
        self.rubbed = None
        if hasattr(self.dragging, "release"):
            self.dragging.release()
        self.dragging = None

    def on_mouse_scroll(self, point, offset, x_pixel_offset, y_pixel_offset):
        if self.box.open:
            self.box.scroll(-int(np.sign(y_pixel_offset)))
            return
        if self.visual and self.visual.plane.contains(point) and not (self.menu.open and self.menu.covers(point)):
            self.visual.plane.zoom(0.88 ** y_pixel_offset, point)
            self.touch()
            self.visual.dirty = True

    # -- Keyboard ------------------------------------------------------------

    def on_text(self, typed: str):
        if self.box.open:
            self.box.type(typed)
        elif self.debug and typed.isprintable():
            self.typed += typed
            self.draw_prompt()

    def on_key_press(self, symbol, modifiers):
        if self.window and self.press_key(symbol, modifiers):
            return
        if symbol == ord("q") and modifiers & MOD_CTRL:
            self.quit_interaction = True
        elif symbol == KEY_F2 or symbol == ord("l") and modifiers & MOD_CTRL:  # a Mac keeps the F keys for itself
            if self.listener:
                self.listener.toggle()
        elif symbol in (KEY_F3, KEY_F4) or symbol in (ord("d"), ord("e")) and modifiers & MOD_CTRL:
            tool = "marker" if symbol in (KEY_F3, ord("d")) else "eraser"
            self.use_tool("pointer" if self.tools.tool == tool else tool)
        elif symbol == ord("g") and modifiers & MOD_CTRL and self.window:
            self.show_menu(not self.menu.open)
        elif symbol == KEY_ESCAPE and self.menu.open:
            self.show_menu(False)
        elif symbol == KEY_ESCAPE and self.tools.tool != "pointer":
            self.use_tool("pointer")
        elif symbol == ord("z") and modifiers & MOD_CTRL:
            self.submit("undo")
        elif not self.debug:
            return
        elif symbol in (KEY_ENTER, KEY_KEYPAD_ENTER):
            if self.typed.strip():
                self.history.append(self.typed)
                self.recall = len(self.history)
                self.submit(self.typed)
                self.typed = ""
        elif symbol == KEY_BACKSPACE:
            self.typed = "" if modifiers & MOD_CTRL else self.typed[:-1]
        elif symbol == KEY_ESCAPE:
            self.typed = self.message = ""
        elif symbol in (KEY_UP, KEY_DOWN) and self.history:
            self.recall = max(0, min(len(self.history), self.recall + (1 if symbol == KEY_DOWN else -1)))
            self.typed = self.history[self.recall] if self.recall < len(self.history) else ""
        else:
            return
        self.draw_prompt()

    def press_key(self, symbol, modifiers) -> bool:
        """Keys for the box that's open, tabs and files."""
        held, shift = modifiers & MOD_CTRL, modifiers & MOD_SHIFT
        if self.box.open and not (held and symbol == ord("q")):
            if symbol in (KEY_ENTER, KEY_KEYPAD_ENTER) and self.box.buttons:
                self.answer(self.box.buttons[0][1])
            elif symbol == KEY_ESCAPE:
                self.dismiss()
            elif symbol == KEY_BACKSPACE:
                self.box.rub(bool(held))
            elif symbol in (KEY_UP, KEY_DOWN):
                self.box.scroll(1 if symbol == KEY_DOWN else -1)
            return True
        if symbol == KEY_ESCAPE and self.bar.open:
            self.bar.show(None)
            return True
        if symbol == KEY_TAB and held:
            self.submit("previous tab" if shift else "next tab")
            return True
        wanted = {("t", False): "new tab", ("t", True): "reopen tab", ("w", False): "close tab", ("s", False): "save", ("s", True): "save as", ("o", False): "open a file", ("n", False): "new file"}
        request = wanted.get((chr(symbol).lower(), bool(shift))) if held and 0x20 < symbol < 0x7F else None
        if request:
            self.submit(request)
        return request is not None

    def on_key_release(self, symbol, modifiers):
        pass
