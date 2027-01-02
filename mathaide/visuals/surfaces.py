"""Surfaces and curves in three dimensions."""
from __future__ import annotations

import re

import contourpy
import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import number, x
from mathaide.graphs import HEIGHTS, SHEETS, SPACE_CURVES, Many, latex, t, u, v, y
from mathaide.knobs import Knob
from mathaide.linked import Variable, tidy_above
from mathaide.manim import Surface as Skin
from mathaide.pieces import Choice, EasedPoint, Fill, Slider, Stroke, circle
from mathaide.request import RequestError
from mathaide.visuals.base import TipHandle
from mathaide.visuals.curves import Curve
from mathaide.visuals.graphs import Graph, Runner, short
from mathaide.visuals.relations import shades
from mathaide.visuals.shapes import through, turns_view
from mathaide.visuals.spaces import InSpace, SolidArrow

RAMP = np.array([[int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)] for c in shades(32)])


class Sheet(Skin):
    """manim's surface, given all its points at once."""

    def __init__(self, across: int, along: int, opacity=1.0):
        super().__init__(resolution=(across, along), shading=(0.25, 0.15, 0.35), opacity=opacity)
        self.shape_of = (across, along)
        self.every = self.triangle_indices.reshape(-1, 3)

    def place(self, points, tint, shown, ways=None):
        """`points` is (across, along, 3); triangles with a corner not `shown` are left out.
        `ways` are two directions along the surface at each point, if they're known."""
        flat = np.nan_to_num(points.reshape(-1, 3))
        for key, axis in (("du_point", 0), ("dv_point", 1)):
            way = np.nan_to_num((np.gradient(points, axis=axis) if ways is None else ways[axis]).reshape(-1, 3))
            size = np.linalg.norm(way, axis=1, keepdims=True)
            self.data[key][:] = flat + 0.01 * way / np.maximum(size, 1e-9)
        self.data["point"][:] = flat
        self.data["rgba"][:, :3] = RAMP[np.clip(np.nan_to_num(tint).ravel() * (len(RAMP) - 1), 0, len(RAMP) - 1).astype(int)]
        self.triangle_indices = self.every[shown.ravel()[self.every].all(axis=1)].ravel()
        self.note_changed_data()


def runs(good) -> list[np.ndarray]:
    """The stretches where something holds, as arrays of indices."""
    return [run for run in np.split(np.arange(len(good)), np.flatnonzero(np.diff(good)) + 1) if len(run) > 1 and good[run[0]]]


class Squares:
    """c + a x^2 + b y^2, with a and b that can change."""

    def __init__(self, a, b, c=0.0):
        self.a, self.b, self.c = a, b, c

    @classmethod
    def found_in(cls, expr):
        """It, if that's what a formula comes to; otherwise None."""
        expr = sp.expand(expr)
        a, b, c = expr.coeff(x, 2), expr.coeff(y, 2), expr.subs({x: 0, y: 0})
        if (a == 0 and b == 0) or not all(n.is_number and n.is_real and n.is_finite for n in (a, b, c)) or sp.expand(expr - a * x**2 - b * y**2 - c) != 0:
            return None
        return cls(float(a), float(b), float(c))

    @property
    def expr(self):
        return sum((sp.Rational(str(round(n, 6))) * part for n, part in ((self.a, x**2), (self.b, y**2), (self.c, 1))), sp.Integer(0))

    def written(self) -> str:
        out = ""
        for n, part in ((self.a, "x^2"), (self.b, "y^2"), (self.c, "")):
            if abs(n) > 1e-9:
                size = "" if part and abs(abs(n) - 1) < 1e-9 else number(abs(n), 3)
                out += (" - " if n < 0 else " + ") + size + part if out else ("-" if n < 0 else "") + size + part
        return out or "0"

    def __call__(self, across, along):
        return self.c + self.a * np.square(across) + self.b * np.square(along)

    def slopes(self):
        a, b = self.a, self.b
        return (lambda across, along: 2 * a * np.asarray(across)), (lambda across, along: 2 * b * np.asarray(along))


class CutSlider(Slider):
    """Moving it shows what it does."""
    moved = staticmethod(lambda: None)

    def drag(self, point):
        super().drag(point)
        self.moved()


class SurfaceHandle(TipHandle):
    """Drags a point of the floor, but is drawn on the surface above it."""

    def draw(self, at):
        spot = self.visual.plane.to_screen(at) if at is not None and np.isfinite(at).all() else None
        self.position = spot if spot is not None and self.visual.plane.contains(spot) else None
        self.dot.draw(*([circle(spot, 0.1)] if self.position is not None else []))

    def drag(self, point):
        view, at = self.visual.plane, self.visual.within(self.point.target)
        here = self.visual.on_surface(at)
        if not np.isfinite(here).all():
            here = np.append(at, 0.0)
        away = (np.asarray(point[:2]) - view.to_screen(here)) * view.depth(here) * view.scale.value
        across = view.frame.get_inverse_camera_rotation_matrix()[:2, :2]
        half = self.visual.half
        self.point.set(self.visual.within(np.clip(at + np.linalg.pinv(across, rcond=0.3) @ away, -half, half)))


class InSpaceGraph(InSpace, Graph):
    def tidy(self, s):
        return turns_view(s)

    def said(self, s):
        return None

    def nudge(self) -> np.ndarray:
        """A step towards the camera, so lines on a surface aren't half sunk into it."""
        return 0.012 * self.plane.frame.get_inverse_camera_rotation_matrix()[2]


class Surface(InSpaceGraph):
    """z = f(x, y). When that's a x^2 + b y^2, like a paraboloid or a saddle, a and b can be changed."""
    kind = "surface"
    title = "Surface"
    subjects = {"height", "sheet"}
    keeps = ("height", "name", "interval")
    size = 61
    examples = [*({"height": h, "name": name} for _, name, h in (HEIGHTS[i] for i in (1, 3, 2, 0, 5))),
                *({"sheet": s, "name": name, "ranges": [tuple(map(float, a)), tuple(map(float, b))]} for _, name, s, a, b in SHEETS)]

    def setup(self, params):
        self.accept(params, *self.keeps, "at", "start")
        self.f = Many(params["height"], x, y)
        self.squares = Squares.found_in(self.f.expr)
        self.fx, self.fy = self.f.slope(x), self.f.slope(y)
        self.title = params.get("name", self.title)
        self.half = float(max(map(abs, params["interval"]))) if "interval" in params else 3.0
        self.xs = np.linspace(-self.half, self.half, self.size)
        self.grid = np.meshgrid(self.xs, self.xs, indexing="ij")
        self.heights = self.f(*self.grid)
        seen = self.heights[np.isfinite(self.heights)]
        if len(seen) == 0:
            raise RequestError("That surface isn't defined anywhere near the middle.")
        # Poles go on for ever: show what the rest of it needs.
        low, high = np.percentile(seen, [2, 98])
        room = 0.5 * (high - low) + 1e-9
        self.low, self.high = max(float(seen.min()), low - room), min(float(seen.max()), high + room)
        tallest = max(abs(self.low), abs(self.high), 1e-9)
        self.stretch = 1.0 if 0.2 * self.half <= tallest <= 1.4 * self.half else self.half / tallest if tallest > self.half else 0.6 * self.half / tallest
        if self.squares:
            # The room it has is settled once: if it always filled the box, making it steeper would look like nothing.
            self.low, self.high = float(seen.min()), float(seen.max())
            self.limit, self.reach = float(np.abs(self.heights - self.squares.c).max()), max(2.0, 4 * abs(self.squares.a), 4 * abs(self.squares.b))
        self.shown = np.isfinite(self.heights) & (self.heights >= self.low - 1e-9) & (self.heights <= self.high + 1e-9)

        self.build_space()
        self.sheet = Sheet(self.size, self.size)
        self.mesh = Stroke(style.BACKGROUND, 1.2, 0.55)
        self.slice = Stroke(style.INK, 5)
        self.touching = Sheet(2, 2, opacity=0.55)
        self.show = Choice("show", {"surface": "surface", "level curve": "level", "tangent plane": "tangent"}, "surface")
        gap = max(self.high - self.low, 1e-6)
        self.cut = CutSlider("cut at height $z$", (self.low + self.high) / 2 + 0.1 * gap, self.low, self.high, float(f"{gap / 100:.1g}"), short)
        self.cut.moved = self.show_cut
        self.controls = [self.show, self.cut]
        if self.squares:
            self.sizes = [Slider(label, value, -self.reach, self.reach, float(f"{self.reach / 200:.1g}"), short)
                          for label, value in (("$a$, along $x$", self.squares.a), ("$b$, along $y$", self.squares.b))]
            self.controls += self.sizes
            self.shaped = None
        self.at = EasedPoint(params.get("start", (0.35 * self.half, -0.35 * self.half)))
        self.points = [self.at]
        self.eased.append(self.at)
        self.handle = SurfaceHandle(self, self.at)
        self.handles = [self.handle]
        for line in (self.mesh, self.slice, self.floor, self.axes):
            line.apply_depth_test()
        self.solids = [self.floor, self.axes, self.sheet, self.mesh, self.slice, self.touching]
        self.over = [*self.solids, self.plane.mask, self.axis_names, self.handle.dot]
        self.plane.look(1.55 * self.half)
        self.plane.scale.value = self.plane.scale.target
        self.placed = None

    # -- Changing a and b --

    def variables(self):
        """Where the plane touches, while it's on show."""
        if self.show.value != "tangent":
            return []

        def put(i):
            def run(value):
                at = self.at.target
                at[i] = value
                if np.abs(self.within(at) - at).max() > 1e-6 or not np.isfinite(self.f(*at)):
                    raise RequestError("The surface isn't drawn that far out.")
                self.at.set(at)
            return run
        return [Variable(name, lambda i=i: float(self.at.target[i]), put(i), -self.half, self.half, 0.01 * tidy_above(self.half)) for i, name in enumerate(("point $x$", "point $y$"))]

    def wanted(self) -> Squares:
        """What it's on its way to being."""
        return Squares(*(s.target for s in self.sizes), self.squares.c)

    def remembered(self):
        """Keep the height up to date, for showing it as a contour map and so on."""
        if self.squares:
            self.asked["height"] = self.wanted().expr

    def carry_over(self):
        self.remembered()
        return super().carry_over()

    def within(self, at) -> np.ndarray:
        """The nearest place, straight towards the middle, where it isn't too tall to be drawn."""
        at = np.asarray(at, float)
        if not self.squares:
            return at
        tall = np.abs(self.f(at[..., 0], at[..., 1]) - self.squares.c)
        return at * np.sqrt(np.minimum(1, self.limit / np.maximum(tall, 1e-12)))[..., None]

    def reshape(self):
        """Follow the sliders for a and b."""
        self.remembered()
        now = tuple(float(s.value) for s in self.sizes)
        if now == self.shaped:
            return
        self.shaped, self.placed = now, None
        self.f = Squares(*now, self.squares.c)
        self.fx, self.fy = self.f.slopes()
        self.heights = self.f(*self.grid)
        floor = self.within(np.stack(self.grid, axis=-1))
        self.trimmed = np.dstack([floor, self.f(floor[..., 0], floor[..., 1])])
        self.low, self.high = float(self.trimmed[..., 2].min()), float(self.trimmed[..., 2].max())
        self.shown = np.ones_like(self.heights, bool)
        low, high = self.low, max(self.high, self.low + 0.1)
        if (low, high) != (self.cut.low, self.cut.high):
            self.cut.low, self.cut.high = low, high
            self.cut.target, self.cut.value = (float(np.clip(n, low, high)) for n in (self.cut.target, self.cut.value))
            self.cut.draw()

    def on_surface(self, at) -> np.ndarray:
        return np.array([at[0], at[1], self.stretch * float(self.f(*at))])

    def redraw(self):
        self.draw_space()
        if self.squares:
            self.reshape()
        view, mode = self.plane, self.show.value
        rise = self.stretch * (1 - (1 - self.reveal) ** 3)
        places = self.trimmed if self.squares else np.stack([*self.grid, self.heights], axis=-1)
        points = view.world(places * [1, 1, rise])
        key = (view.scale.value, rise)
        if key != self.placed:
            self.placed = key
            ways = None
            if self.squares:  # past the rim the points bunch up, so neighbours don't say which way it slopes
                ways = [np.stack([np.full_like(self.heights, i == 0), np.full_like(self.heights, i == 1), rise * f(places[..., 0], places[..., 1])], axis=-1) for i, f in enumerate((self.fx, self.fy))]
            self.sheet.place(points, (places[..., 2] - self.low) / max(self.high - self.low, 1e-9), self.shown, ways)
        near = self.nudge()
        lines = []
        for k in range(0, self.size, 6):
            for line in [points[k, run] for run in runs(self.shown[k])] + [points[run, k] for run in runs(self.shown[:, k])]:
                apart = np.append(True, np.abs(np.diff(line, axis=0)).max(axis=1) > 1e-6)
                if apart.sum() > 1:
                    lines.append(through(line[apart] + near))
        self.mesh.draw(*lines)
        level = []
        if mode == "level" and self.reveal == 1:
            z = self.cut.value
            for line in contourpy.contour_generator(self.xs, self.xs, np.ma.masked_where(~self.shown.T, np.nan_to_num(self.heights.T))).lines(z):
                level.append(through(view.world(np.column_stack([line, np.full(len(line), rise * z)])) + 2 * near))
        self.slice.draw(*level)
        self.draw_tangent(mode == "tangent" and self.reveal == 1, near)

    def draw_tangent(self, wanted, near):
        at = self.within(self.at.value)
        here = self.on_surface(at)
        slopes = self.stretch * np.array([float(self.fx(*at)), float(self.fy(*at))])
        good = wanted and np.isfinite(here).all() and np.isfinite(slopes).all()
        if good:
            side = 0.35 * self.half
            a, b = np.array([1, 0, slopes[0]]), np.array([0, 1, slopes[1]])
            a, b = side * a / np.linalg.norm(a), side * b / np.linalg.norm(b)
            corners = self.plane.world(np.array([[here - a - b, here - a + b], [here + a - b, here + a + b]])) + near
            self.touching.place(corners, np.full((2, 2), 0.75), np.ones((2, 2), bool))
        else:
            self.touching.place(np.zeros((2, 2, 3)), np.zeros((2, 2)), np.zeros((2, 2), bool))
        self.handle.draw(here if good else None)

    def formulas(self):
        built = ""
        if self.show.value == "tangent":
            a, b = self.within(self.at.target)
            c, p, q = float(self.f(a, b)), float(self.fx(a, b)), float(self.fy(a, b))
            if np.isfinite(c + p + q):
                built = "z = " + f"{short(c, 3)} + {short(p, 3)}(x - {short(a, 3)}) + {short(q, 3)}(y - {short(b, 3)})".replace("+ -", "- ").replace("- -", "+ ")
        elif self.show.value == "level":
            built = f"{self.written()} = {short(self.cut.target, 3)}"
        elif self.squares:
            built = f"z = {self.written()}"
        if self.squares:
            return "z = a x^2 + b y^2" + (f"{self.squares.c:+.3g}".replace("+", " + ").replace("-", " - ") if self.squares.c else ""), built
        return f"z = {self.written()}", built

    def written(self) -> str:
        return self.wanted().written() if self.squares else latex(self.f.expr)

    def readout(self):
        lines = [f"heights {short(self.low, 3)} to {short(self.high, 3)}"]
        if self.stretch != 1:
            lines.append(f"heights drawn {short(self.stretch, 2)} times as tall")
        if self.show.value == "tangent":
            a, b = self.within(self.at.target)
            lines += [f"at ({short(a, 3)}, {short(b, 3)})", f"   slope along $x$ = {short(float(self.fx(a, b)), 3)}", f"   slope along $y$ = {short(float(self.fy(a, b)), 3)}"]
            if self.squares:  # there's less room, under two more sliders
                return [*lines[1:], "drag the red dot"]
        return [*lines, "", "drag the red dot" if self.show.value == "tangent" else "drag the background to turn"]

    def show_cut(self):
        self.show.set("level")
        self.show.draw()

    SHAPES = r"(?:paraboloid|saddle|bowl|shape|curve)"
    MORE, LESS = r"\b(?:steeper|narrower|thinner|pointier)\b", r"\b(?:flatter|shallower|wider|broader|less steep)\b"

    def tidy(self, s):
        s = super().tidy(s)
        if self.squares:
            s = re.sub(rf"\b(?:the|this|that) {self.SHAPES}\b", "it", s)
            way = re.search(r"\b(?:along|in|on)(?: the)? (x|y)(?:[ -]?(?:axis|direction))?\b", s)
            change = re.search(f"{self.MORE}|{self.LESS}", s)
            if way and change:
                s = f" make {'ab'['xy'.index(way[1])]} {change[0]} "
        return s

    def knobs(self):
        def put(value):
            self.show_cut()
            self.cut.set(value)

        def size(i):
            def change(value):
                self.sizes[i].target = value
            letter, axis, place = "ab"[i], "xy"[i], ("first", "second")[i]
            words = (rf"\b(?:the )?(?:value of {letter}|{letter} value|{place} (?:value|number|coefficient)|coefficient of {axis}(?: squared| ?\^ ?2)?|{axis}(?: squared)? coefficient"
                     rf"|{letter}(?= (?:to|equals?|is|by|bigger|smaller|larger|higher|lower|up|down|negative|steeper|narrower|thinner|pointier|flatter|shallower|wider|broader|less)\b| ?=| -?\d*\.?\d+\s*$|\s*$))\b")
            return Knob(letter, words, lambda: self.sizes[i].target, change, -self.reach, self.reach, nudge=None, more=self.MORE, less=self.LESS)

        def steepness():
            return max(abs(s.target) for s in self.sizes)

        def both(value):
            by = value / steepness() if steepness() else None
            for s in self.sizes:
                s.target = s.target * by if by is not None else value
        shape = [Knob("steepness", r"\b(?:the )?(?:steepness|a and b|both(?: values| numbers)?)\b", steepness, both, 0.0, self.reach, nudge=None, more=self.MORE, less=self.LESS), size(0), size(1)] if self.squares else []
        return [*shape[:1], Knob("height", r"\b(?:the )?(?:height|level(?: curve)?|slice|cut|z)\b", lambda: self.cut.target, put, self.low, self.high, nudge=(self.high - self.low) / 8), *shape[1:]]

    def switches(self):
        return [(r"\b(?:hide|no|without|remove)\b.*\b(?:tangent plane|tangent|level curves?|slices?|plane)\b|\b(?:just|only)\b.*\bsurface\b", self.choose(self.show, "surface", "just the surface")),
                (r"\btangent(?: plane)?\b", self.choose(self.show, "tangent", "tangent plane shown")), (r"\b(?:level curves?|slices?|cross[- ]section)\b", self.choose(self.show, "level", "level curve shown"))]


class ParametricSurface(InSpaceGraph):
    """A surface each of whose points depends on two numbers, u and v."""
    kind = "surface"
    title = "Parametric surface"
    subjects = {"height", "sheet"}
    keeps = ("sheet", "name", "ranges")
    detail = (121, 41)

    def setup(self, params):
        self.accept(params, *self.keeps)
        self.components = [Many(part, u, v) for part in params["sheet"]]
        self.title = params.get("name", self.title)
        ranges = params.get("ranges") or [(0.0, 2 * np.pi) if self.turns(symbol) else (-2.0, 2.0) for symbol in (u, v)]
        self.us, self.vs = (np.linspace(*map(float, ends), n) for ends, n in zip(ranges, self.detail))
        self.place = np.stack([part(*np.meshgrid(self.us, self.vs, indexing="ij")) for part in self.components], axis=-1)
        self.shown = np.isfinite(self.place).all(axis=-1)
        if not self.shown.any():
            raise RequestError("That surface isn't defined anywhere in that range.")
        seen = self.place[self.shown]
        self.reach = float(np.percentile(np.linalg.norm(seen, axis=1), 97))
        self.build_space()
        self.lines = Choice("lines", {"on": True, "off": False}, True)
        self.controls = [self.lines]
        self.sheet, self.mesh = Sheet(*self.detail), Stroke(style.BACKGROUND, 1.2, 0.55)
        for line in (self.mesh, self.floor, self.axes):
            line.apply_depth_test()
        self.solids = [self.floor, self.axes, self.sheet, self.mesh]
        self.over = [*self.solids, self.plane.mask, self.axis_names]
        self.plane.look(1.25 * self.reach)
        self.plane.scale.value = self.plane.scale.target
        low, high = seen[:, 2].min(), seen[:, 2].max()
        self.tint = (self.place[..., 2] - low) / max(high - low, 1e-9)
        self.placed = None

    def turns(self, symbol) -> bool:
        return any(part.expr.has(f) and any(a.has(symbol) for a in part.expr.atoms(f)) for part in self.components for f in (sp.sin, sp.cos))

    def redraw(self):
        self.draw_space()
        points = self.plane.world(self.place)
        n = max(2, int(self.detail[0] * self.reveal))  # it sweeps round as it appears
        shown = self.shown & (np.arange(self.detail[0]) < n)[:, None]
        if (key := (self.plane.scale.value, n)) != self.placed:
            self.placed = key
            self.sheet.place(points, self.tint, shown)
        near, lines = self.nudge(), []
        if self.lines.value:
            for side in (near, -near):  # some surfaces are seen from both sides at once
                lines += [through(points[k, run] + side) for k in range(0, self.detail[0], 6) for run in runs(shown[k])]
                lines += [through(points[run, k] + side) for k in range(0, self.detail[1], 5) for run in runs(shown[:, k])]
        self.mesh.draw(*lines)

    def formulas(self):
        return rf"x = {latex(self.components[0].expr)},\ \ y = {latex(self.components[1].expr)}", f"z = {latex(self.components[2].expr)}"

    def readout(self):
        ends = [f"${name}$ from {short(a[0], 3)} to {short(a[-1], 3)}" for name, a in (("u", self.us), ("v", self.vs))]
        return [*ends, "", "drag the background to turn"]

    def switches(self):
        return [(r"\b(?:hide|no|without|remove)\b.*\b(?:lines|mesh|grid)\b", self.choose(self.lines, False, "lines hidden")), (r"\b(?:lines|mesh|grid)\b", self.choose(self.lines, True, "lines shown"))]


class SpaceCurve(InSpaceGraph):
    """A path through space, followed by a point."""
    kind = "spacecurve"
    title = "Curve in space"
    subjects = {"path"}
    keeps = ("path", "span", "name")
    letter = "t"
    examples = [{"path": path, "name": name, "span": tuple(map(float, span))} for _, name, path, span in (SPACE_CURVES[i] for i in (1, 2, 4, 0))]

    def setup(self, params):
        self.accept(params, *self.keeps, "interval")
        self.components = [Many(part, t) for part in params["path"]]
        self.slopes = [part.slope(t) for part in self.components]
        span = params.get("interval") or params.get("span") or ((0.0, 4 * np.pi) if any("sin" in str(p.expr) or "cos" in str(p.expr) for p in self.components) else (-2.0, 2.0))
        self.asked["span"] = span
        self.title = params.get("name", self.title)
        self.ts = np.linspace(*map(float, span), 1200)
        self.spots = np.stack([part(self.ts) for part in self.components], axis=-1)
        good = np.isfinite(self.spots).all(axis=1)
        if not good.any():
            raise RequestError("That curve isn't defined anywhere in that range.")
        self.build_space()
        self.t = Runner("$t$", *map(float, span))
        self.motion, self.arrow = Choice("motion", {"play": True, "pause": False}, True), Choice("velocity", {"off": False, "on": True}, False)
        self.controls = [self.t, self.motion, self.arrow]
        self.whole, self.traced = Stroke(style.MAIN, 4, 0.4), Stroke(style.MAIN, 6)
        self.velocity = SolidArrow(style.GOOD)
        self.dot = Fill(style.HANDLE)
        for line in (self.floor, self.axes, self.whole, self.traced):
            line.apply_depth_test()
        self.solids = [self.floor, self.axes, self.whole, self.traced, self.velocity]
        self.over = [*self.solids, self.plane.mask, self.axis_names, self.dot]
        self.plane.look(max(1.0, 1.2 * float(np.percentile(np.linalg.norm(self.spots[good], axis=1), 98))))
        self.plane.scale.value = self.plane.scale.target

    def step(self, dt):
        self.t.running = self.motion.value and self.reveal == 1
        super().step(dt)

    def redraw(self):
        self.draw_space()
        view, at = self.plane, self.t.value
        points = view.world(self.spots)
        good = np.isfinite(points).all(axis=1)
        n = max(2, int(len(points) * self.reveal))
        self.whole.draw(*(through(points[run]) for run in runs(good & (np.arange(len(points)) < n) & (self.ts >= min(at, self.ts[-2])))))
        self.traced.draw(*(through(points[run]) for run in runs(good & (self.ts <= at))))
        here = np.array([float(part(at)) for part in self.components])
        push = np.array([float(part(at)) for part in self.slopes])
        seen = np.isfinite(here).all() and view.contains(view.to_screen(here))
        self.dot.draw(*([circle(view.to_screen(here), 0.1)] if seen else []))
        on = self.arrow.value and seen and np.isfinite(push).all()
        self.velocity.draw(view.world(push) if on else np.zeros(3))
        if on:
            for part in self.velocity.submobjects:
                part.shift(view.world(here))

    def formulas(self):
        return rf"x = {latex(self.components[0].expr)},\ \ y = {latex(self.components[1].expr)}", f"z = {latex(self.components[2].expr)}"

    def readout(self):
        at = self.t.target
        here = [float(part(at)) for part in self.components]
        speed = np.linalg.norm([float(part(at)) for part in self.slopes])
        lines = [f"at ({', '.join(short(h, 3) for h in here)})"] + ([f"speed = {short(speed, 3)}"] if self.arrow.value and np.isfinite(speed) else [])
        return [*lines, "", "drag the background to turn"]

    knobs, switches = Curve.knobs, Curve.switches

