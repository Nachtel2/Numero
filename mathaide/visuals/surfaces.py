"""Surfaces and curves in three dimensions."""
from __future__ import annotations

import contourpy
import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import x
from mathaide.graphs import HEIGHTS, SHEETS, SPACE_CURVES, Many, latex, t, u, v, y
from mathaide.knobs import Knob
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

    def place(self, points, tint, shown):
        """`points` is (across, along, 3); triangles with a corner not `shown` are left out."""
        flat = np.nan_to_num(points.reshape(-1, 3))
        for key, axis in (("du_point", 0), ("dv_point", 1)):
            way = np.nan_to_num(np.gradient(points, axis=axis).reshape(-1, 3))
            size = np.linalg.norm(way, axis=1, keepdims=True)
            self.data[key][:] = flat + 0.01 * way / np.maximum(size, 1e-9)
        self.data["point"][:] = flat
        self.data["rgba"][:, :3] = RAMP[np.clip(np.nan_to_num(tint).ravel() * (len(RAMP) - 1), 0, len(RAMP) - 1).astype(int)]
        self.triangle_indices = self.every[shown.ravel()[self.every].all(axis=1)].ravel()
        self.note_changed_data()


def runs(good) -> list[np.ndarray]:
    """The stretches where something holds, as arrays of indices."""
    return [run for run in np.split(np.arange(len(good)), np.flatnonzero(np.diff(good)) + 1) if len(run) > 1 and good[run[0]]]


class SurfaceHandle(TipHandle):
    """Drags a point of the floor, but is drawn on the surface above it."""

    def draw(self, at):
        spot = self.visual.plane.to_screen(at) if at is not None and np.isfinite(at).all() else None
        self.position = spot if spot is not None and self.visual.plane.contains(spot) else None
        self.dot.draw(*([circle(spot, 0.1)] if self.position is not None else []))

    def drag(self, point):
        view, at = self.visual.plane, np.asarray(self.point.target)
        here = self.visual.on_surface(at)
        if not np.isfinite(here).all():
            here = np.append(at, 0.0)
        away = (np.asarray(point[:2]) - view.to_screen(here)) * view.depth(here) * view.scale.value
        across = view.frame.get_inverse_camera_rotation_matrix()[:2, :2]
        half = self.visual.half
        self.point.set(np.clip(at + np.linalg.pinv(across, rcond=0.3) @ away, -half, half))


class InSpaceGraph(InSpace, Graph):
    def tidy(self, s):
        return turns_view(s)

    def said(self, s):
        return None

    def nudge(self) -> np.ndarray:
        """A step towards the camera, so lines on a surface aren't half sunk into it."""
        return 0.012 * self.plane.frame.get_inverse_camera_rotation_matrix()[2]


class Surface(InSpaceGraph):
    """z = f(x, y)."""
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
        self.shown = np.isfinite(self.heights) & (self.heights >= self.low - 1e-9) & (self.heights <= self.high + 1e-9)

        self.build_space()
        self.sheet = Sheet(self.size, self.size)
        self.mesh = Stroke(style.BACKGROUND, 1.2, 0.55)
        self.slice = Stroke(style.INK, 5)
        self.touching = Sheet(2, 2, opacity=0.55)
        self.show = Choice("show", {"surface": "surface", "level curve": "level", "tangent plane": "tangent"}, "surface")
        gap = max(self.high - self.low, 1e-6)
        self.cut = Slider("height $z$", (self.low + self.high) / 2 + 0.1 * gap, self.low, self.high, float(f"{gap / 100:.1g}"), short)
        self.controls = [self.show, self.cut]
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

    def on_surface(self, at) -> np.ndarray:
        return np.array([at[0], at[1], self.stretch * float(self.f(*at))])

    def redraw(self):
        self.draw_space()
        view, mode = self.plane, self.show.value
        rise = self.stretch * (1 - (1 - self.reveal) ** 3)
        points = view.world(np.stack([*self.grid, rise * self.heights], axis=-1))
        key = (view.scale.value, rise)
        if key != self.placed:
            self.placed = key
            self.sheet.place(points, (self.heights - self.low) / max(self.high - self.low, 1e-9), self.shown)
        near = self.nudge()
        lines = []
        for k in range(0, self.size, 6):
            lines += [through(points[k, run] + near) for run in runs(self.shown[k])] + [through(points[run, k] + near) for run in runs(self.shown[:, k])]
        self.mesh.draw(*lines)
        level = []
        if mode == "level" and self.reveal == 1:
            z = self.cut.value
            for line in contourpy.contour_generator(self.xs, self.xs, np.ma.masked_where(~self.shown.T, np.nan_to_num(self.heights.T))).lines(z):
                level.append(through(view.world(np.column_stack([line, np.full(len(line), rise * z)])) + 2 * near))
        self.slice.draw(*level)
        self.draw_tangent(mode == "tangent" and self.reveal == 1, near)

    def draw_tangent(self, wanted, near):
        at = self.at.value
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
            a, b = self.at.target
            c, p, q = float(self.f(a, b)), float(self.fx(a, b)), float(self.fy(a, b))
            if np.isfinite(c + p + q):
                built = "z = " + f"{short(c, 3)} + {short(p, 3)}(x - {short(a, 3)}) + {short(q, 3)}(y - {short(b, 3)})".replace("+ -", "- ").replace("- -", "+ ")
        elif self.show.value == "level":
            built = f"{latex(self.f.expr)} = {short(self.cut.target, 3)}"
        return f"z = {latex(self.f.expr)}", built

    def readout(self):
        lines = [f"heights {short(self.low, 3)} to {short(self.high, 3)}"]
        if self.stretch != 1:
            lines.append(f"heights drawn {short(self.stretch, 2)} times as tall")
        if self.show.value == "tangent":
            a, b = self.at.target
            lines += [f"at ({short(a, 3)}, {short(b, 3)})", f"   slope along $x$ = {short(float(self.fx(a, b)), 3)}", f"   slope along $y$ = {short(float(self.fy(a, b)), 3)}"]
        return [*lines, "", "drag the red dot" if self.show.value == "tangent" else "drag the background to turn"]

    def knobs(self):
        def put(value):
            self.show.set("level")
            self.show.draw()
            self.cut.set(value)
        return [Knob("height", r"\b(?:the )?(?:height|level(?: curve)?|slice|cut|z)\b", lambda: self.cut.target, put, self.low, self.high, nudge=(self.high - self.low) / 8)]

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

