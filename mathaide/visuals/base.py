"""The base classes every visual is built on."""
from __future__ import annotations

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.edits import Part
from mathaide.analysis import Function, number, x
from mathaide.knobs import Knob
from mathaide.linked import ROW, TIGHT, Linked, Variable
from mathaide.pieces import Fill, Plane, Stroke, circle, corners, formula, text
from mathaide.request import RequestError


class Visual:
    """What every visual shares: a plane, controls, formulas and notes.

    To add a visual, subclass this (or Plot, for one function of x), create the
    controls in `setup`, draw in `redraw`, and list it in visuals/__init__.py.
    Everything drawn should follow from the controls' current values; `redraw`
    runs whenever one of them moves.
    """
    kind = ""
    title = ""
    uses_function = False
    subjects = {"function"}  # the settings that say what the visual is of
    # Shown when a request doesn't say what it's of. The first is the default;
    # asking again moves on to the next.
    examples: list[dict] = [{}]
    formula_size = 0.36
    animated = False  # True redraws every frame, for things that never sit still

    def __new__(cls, params: dict):
        self = super().__new__(cls)
        self.made_from = dict(params)
        return self

    def __init__(self, params: dict):
        self.plane = Plane()
        self.controls: list = []
        self.eased: list = []  # other gliding values, e.g. vector tips
        self.hover: float | None = None
        self.pointed = None  # where the mouse is, on the screen
        self.reveal = 0.0
        self.clock = 0.0
        self.dirty = True
        self.drawings = 0  # how often it has been drawn, so what's marked on it can follow
        self.under, self.over = [], []
        self.solids: list = []  # pieces in 3D space rather than flat on the screen

        self.heading = Fill(style.INK)
        self.formula_main = Fill(style.MAIN)
        self.formula_built = Fill(style.ACCENT)
        self.notes = Fill(style.MUTED)
        self._written = None
        self.linked = Linked(self)
        self.laid_out = None

        self.setup(params)
        self.linked.refresh()
        self.lay_out(0)

    def lay_out(self, lines: int):
        """Place the controls, then the linked sliders, closer together if it takes that to leave room for the notes."""
        own = [control.height for control in self.controls]
        tight = [min(control.height, control.tight) for control in self.controls]
        rows = self.linked.rows()
        now = (own, [len(row) for row in rows], [link.variable.label for link in self.linked.links], max(lines, 3))
        if now == self.laid_out:
            return
        self.laid_out = now
        room = style.SIDE[3] + 3.5 - 0.27 * now[-1]
        most, least = sum(own) + ROW * len(rows), sum(tight) + TIGHT * len(rows)
        self.squeeze = float(np.clip((most - room) / max(most - least, 1e-9), 0, 1)) if rows else 0.0
        top = style.SIDE[3]
        for control, height, least in zip(self.controls, own, tight):
            control.place(top)
            top -= height + self.squeeze * (least - height)
        height = ROW + self.squeeze * (TIGHT - ROW)
        fitting = min(len(rows), max(0, int((top + 3.5 - 0.27 * min(now[-1], 3)) / height + 1e-6)))
        self.linked.place(top, height, fitting)
        self.notes_top = top - height * fitting - 0.15

    # -- For subclasses ------------------------------------------------------

    def setup(self, params: dict):
        raise NotImplementedError

    def update(self, params: dict):
        """Apply a follow-up request such as "degree 9" to this visual."""
        self.accept(params)

    def needs_rebuild(self, params: dict) -> bool:
        """True if a follow-up changes too much to adjust in place."""
        return False

    def carry_over(self) -> dict:
        """Settings a rebuilt version keeps unless the request changes them."""
        return {}

    def remake(self) -> dict:
        """The settings that make this visual again; its snapshot says the rest. For saving."""
        return self.made_from

    def points_to_keep(self) -> list:
        """Gliding values besides the controls and `eased` that a save has to hold."""
        return []

    def grown(self, request: str) -> tuple[dict, str] | None:
        """For "add another set" and "remove the last one": (the settings of the new version, a note),
        or None if the request isn't about that. See growing.py."""
        return None

    def formulas(self) -> tuple:
        """Two pieces of maths for the top line: LaTeX, or lists mixing in matrices."""
        return "", ""

    def readout(self) -> list[str]:
        """Lines of text beneath the controls."""
        return []

    def variables(self) -> list[Variable]:
        """Numbers on the screen that aren't controls, to have small sliders of their own. Those at the end
        are left out if there's no room."""
        return []

    def let_go(self):
        """One of those sliders has been let go of."""

    def grab(self, point):
        """Return something with .drag(point) if the point is on a handle."""
        return None

    def redraw(self):
        raise NotImplementedError

    # -- Shared machinery ----------------------------------------------------

    @property
    def mobjects(self) -> list:
        controls = [m for c in self.controls for m in c.mobjects]
        return [*self.plane.mobjects, *self.under, *self.over,
                self.heading, self.formula_main, self.formula_built, self.notes, *controls, *self.linked.mobjects]

    def accept(self, params: dict, *allowed: str):
        extra = set(params) - set(allowed) - {"function"}
        if extra:
            raise RequestError(f"This visual doesn't have {SETTABLE.get(sorted(extra)[0], "that")} to set.")

    def step(self, dt: float):
        moving = [control.step(dt) for control in self.controls]
        for control, moved in zip(self.controls, moving):
            if moved:
                control.draw()
        moving += [value.step(dt) for value in self.eased]
        if self.linked.refresh():
            self.dirty = True
        moving.append(self.linked.step(dt))
        if self.reveal < 1:
            self.reveal = min(1.0, self.reveal + dt / 0.7)
            self.dirty = True
        self.clock += dt
        if any(moving) or self.dirty or self.animated:
            self.dirty = False
            self.drawings += 1
            self.redraw()
            self._write()

    def _write(self):
        main, built = self.formulas()
        lines = self.readout()
        self.lay_out(len([line for line in lines if line]))
        if self.squeeze:
            lines = [line for line in lines if line]
        if self._written == (main, built, lines):  # typesetting is the slowest part
            return
        self._written = (main, built, lines)
        self.heading.draw(text(self.title, (style.PLOT[0], style.TITLE_Y), 0.32, max_width=4.5))
        after_main = self._formula(self.formula_main, main, style.PLOT[0], 4.6)
        left = after_main + 0.55 if main else after_main
        self._formula(self.formula_built, built, left, style.SIDE[1] - left)
        step = min(0.34, (self.notes_top + 3.9) / max(len(lines), 1))  # all of them on the screen
        self.notes.draw(*(
            text(line, (style.SIDE[0], self.notes_top - step * (i + 1)), 0.23, max_width=3.1)
            for i, line in enumerate(lines)))

    def _formula(self, mobject, maths, left, room) -> float:
        points = formula(maths, (left, style.FORMULA_Y), self.formula_size, max_width=room)
        if len(points):  # columns of numbers are tall: keep them between the title and the tabs
            low, high = style.TABS[3] + 0.06, style.TITLE_Y - 0.1
            points = points.copy()
            shrink = min(1.0, (high - low) / max(np.ptp(points[:, 1]), 1e-9))
            points[:, :2] = [left, 0] + (points[:, :2] - [left, 0]) * shrink
            points[:, 1] += np.clip(0.0, low - points[:, 1].min(), high - points[:, 1].max()) if shrink == 1 else low - points[:, 1].min()
        mobject.draw(points)
        return float(points[:, 0].max()) if len(points) else left


SETTABLE = {
    "at": "a point", "degree": "a degree", "interval": "a range", "count": "rectangles",
    "rule": "left/mid/right", "error": "an error view", "terms": "a number of terms",
    "epsilon": "an epsilon", "h": "a step", "side": "a side", "wave": "a wave", "vectors": "vectors",
    "matrices": "a matrix", "operation": "vector operations", "eigen": "eigenvectors", "size": "a size",
    "shape": "a shape", "n": "a number of sides", "sort": "a kind", "given": "sizes", "measures": "sizes", "solid": "a third dimension",
    "chart": "a chart", "values": "a list of values", "names": "names", "over": "a range", "bins": "bins", "sample": "a sample", "view": "a view", "own": "values",
    "pairs": "points", "r": "a correlation", "fit": "a line of best fit", "name": "a distribution", "settings": "settings", "part": "a part to shade",
    "cumulative": "a running total", "compare": "a normal curve", "total": "a total", "about": "an experiment", "dice": "dice", "trials": "trials", "what": "a population", "p": "a probability", "level": "a confidence level",
    "z": "a test statistic", "alpha": "a significance level", "tails": "tails", "effect": "an effect", "prior": "a prior", "caught": "a true positive rate", "alarm": "a false positive rate",
    "functions": "functions", "show": "a part to show", "path": "a path", "radius": "a radius", "relations": "an equation", "height": "a height", "sheet": "a surface", "field": "a field", "gradient": "a gradient",
    "slope": "a slope", "start": "a starting point", "map": "a complex function", "numbers": "complex numbers", "inequality": "an inequality", "points": "points", "sets": "sets", "region": "a region", "fractal": "a fractal",
    "span": "a range", "more": "functions", "circle": "a circle", "roots": "roots", "c": "a constant", "ranges": "a range",
    "group": "several shapes", "inside": "several shapes", "sizes": "sizes",
}


class Editable:
    """For visuals whose numbers can be changed by naming them; see edits.py."""
    last_named: str | None = None  # what "it" means
    colours: dict[str, str] = {}

    def remember_start(self):
        self.past: list[dict] = []
        self.at_first = {name: np.array(p.get(), float) for name, p in self.parts().items()}

    def parts(self) -> dict[str, Part]:
        raise NotImplementedError

    def column_names(self) -> list[str]:
        """Names of the parts that are columns of a matrix."""
        return []

    def after_edit(self):
        self.fit()
        self.dirty = True

    def let_go(self):
        self.after_edit()

    def before_drag(self):
        return {name: np.array(p.get(), float) for name, p in self.parts().items() if name != "Av"}


class Adjustable:
    """For visuals whose controls can be changed by talking about them; see knobs.py."""
    last_named: str | None = None  # the control "it" means

    def knobs(self) -> list[Knob]:
        """Numbers that can be changed by name; the first is what a bare "more" means."""
        return []

    def switches(self) -> list[tuple]:
        """(words, what they do) for settings that aren't numbers; each returns a note."""
        return []

    def choose(self, choice, value, note):
        def run():
            choice.set(value)
            choice.draw()
            return note
        return run

    def snapshot(self):
        plane = self.plane
        return ([(c, c.target, c.low, c.high) if hasattr(c, "target") else (c, c.value) for c in self.controls],
                plane.remember())

    def before_drag(self):
        """What "undo" goes back to."""
        return self.snapshot()

    def restore(self, saved):
        controls, view = saved
        for control, value, *limits in controls:
            if limits:
                control.target, (control.low, control.high) = value, limits
            else:
                control.value = value
            control.draw()
        self.plane.restore(view)
        self.dirty = True


class Plot(Adjustable, Visual):
    """One function on a plane, with a read-out under the mouse."""
    kind = "plot"
    title = "Graph"
    uses_function = True
    default = sp.sin(x)
    examples = [dict(function=f) for f in (
        sp.sin(x), x**2 / 2, x**3 / 4 - x, sp.exp(-x**2), 1 / x)]

    def __init__(self, params: dict):
        self.f = Function(params.get("function", self.default))
        self.curve = Stroke(style.MAIN, 5)
        self.probe = Stroke(style.MUTED, 1.5)
        self.probe_dots = Fill(style.INK)
        super().__init__(params)

    def setup(self, params: dict):
        self.accept(params, "at", "interval")
        self.frame(params.get("at", 0.0), params.get("interval"))

    def grown(self, request):
        if self.kind != "plot":
            return None
        from mathaide.visuals.curves import grown_functions
        return grown_functions(self, request, [self.f.expr])

    def update(self, params: dict):
        self.accept(params, "interval")
        if "interval" in params:
            self.plane.look_at(params["interval"], y_centre=(self.plane.y0 + self.plane.y1) / 2)

    def formulas(self) -> tuple:
        return f"f(x) = {self.f.latex}", ""

    def readout(self) -> list[str]:
        return self.probe_lines()

    def probe_values(self, at: float) -> list[tuple[str, float]]:
        return [("f(x)", float(self.f(at)[0]))]

    def redraw(self):
        self.draw_curve()

    @property
    def mobjects(self) -> list:
        controls = [m for c in self.controls for m in c.mobjects]
        return [*self.plane.mobjects, *self.under, self.curve, *self.over, self.probe, self.probe_dots,
                self.heading, self.formula_main, self.formula_built, self.notes, *controls, *self.linked.mobjects]

    def frame(self, centre: float, interval=None):
        """Start with equal scales on both axes, centred on the point of interest."""
        xs = interval or (centre - 6.0, centre + 6.0)
        height = self.f(centre)[0]
        self.plane.look_at(xs, y_centre=height if np.isfinite(height) and abs(height) > 2 else 0.0)

    def visible(self, xs) -> np.ndarray:
        """Limit samples to the part already revealed by the opening animation."""
        return xs[: max(2, int(len(xs) * self.reveal))]

    def draw_curve(self):
        xs = self.visible(self.plane.samples())
        step = 0.05 * (self.plane.y1 - self.plane.y0)
        self.curve.draw(*self.plane.curve(*self.f.sampled(xs, step)))

    def _write(self):
        super()._write()
        self._draw_probe()

    def _draw_probe(self):
        if self.hover is None or self.reveal < 1:
            self.probe.draw()
            self.probe_dots.draw()
            return
        plane = self.plane
        sx = plane.to_screen(self.hover, 0)[0, 0]
        self.probe.draw(corners([(sx, plane.bottom), (sx, plane.top)]))
        dots = [circle(plane.to_screen(self.hover, y)[0], 0.06)
                for name, y in self.probe_values(self.hover)
                if name != "error" and plane.shows(self.hover, y)]
        self.probe_dots.draw(*dots)

    def probe_lines(self) -> list[str]:
        if self.hover is None:
            return []
        lines = [f"at $x$ = {number(self.hover)}"]
        for name, value in self.probe_values(self.hover):
            shown = f"${number(value, 4)}$" if np.isfinite(value) else "undefined"
            lines.append(f"   ${name}$ = {shown}" if name != "error" else f"   error = {shown}")
        return lines


class PointHandle:
    """A draggable dot on a curve that drives a slider."""

    def __init__(self, visual: Plot, slider):
        self.visual, self.slider = visual, slider
        self.dot = Fill(style.HANDLE)

    def draw(self, xv, yv):
        plane = self.visual.plane
        self.position = plane.to_screen(xv, yv)[0] if plane.shows(xv, yv) else None
        self.dot.draw(*([circle(self.position, 0.13)] if self.position is not None else []))

    position = None

    def hit(self, point) -> bool:
        return self.position is not None and np.hypot(*(np.asarray(point[:2]) - self.position)) < 0.3

    def drag(self, point):
        self.slider.set(self.visual.plane.to_maths(point)[0])


class TipHandle:
    """A draggable dot at a point in the plane, e.g. the tip of a vector."""

    def __init__(self, visual: Visual, point, snap: float = 0.1):
        self.visual, self.point, self.snap = visual, point, snap
        self.dot = Fill(style.HANDLE)
        self.position = None

    def draw(self, at):
        self.position = self.visual.plane.to_screen(*at)[0] if self.visual.plane.shows(*at) else None
        self.dot.draw(*([circle(self.position, 0.1)] if self.position is not None else []))

    def hit(self, point) -> bool:
        return self.position is not None and np.hypot(*(np.asarray(point[:2]) - self.position)) < 0.28

    def drag(self, point):
        self.point.set(np.round(np.array(self.visual.plane.to_maths(point)) / self.snap) * self.snap)
