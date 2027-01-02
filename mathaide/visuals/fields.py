"""Vector fields and slope fields, with things carried along by them."""
from __future__ import annotations

import math

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import x
from mathaide.graphs import Many, latex, t, y, z
from mathaide.manim import VectorField
from mathaide.pieces import Choice, EasedPoint, Fill, Stroke, corners, ticks
from mathaide.linked import coordinates
from mathaide.visuals.base import TipHandle
from mathaide.visuals.graphs import Graph, short
from mathaide.visuals.spaces import InSpace

FLOATING, TAIL = 170, 14  # things carried by the flow, and how many steps of each are drawn


class Axes:
    """The little that manim's VectorField needs to know about where things go."""

    def __init__(self, place, origin, samples):
        self.place, self.origin, self.samples = place, origin, samples

    def c2p(self, *coords):
        return self.place(np.column_stack(coords))

    def get_origin(self):
        return self.origin()

    def get_x_unit_size(self):
        return 1.0

    def get_all_ranges(self):
        return [(0.0, 1.0, 1.0)] * self.samples().shape[1]


class Arrows(VectorField):
    """manim's vector field, resampled as the view changes."""

    def __init__(self, func, axes: Axes, **looks):
        self.axes = axes
        super().__init__(lambda coords: np.nan_to_num(func(coords)), axes, magnitude_range=(0, 1), max_vect_len=np.inf, **looks)

    def refresh(self, longest: float):
        coords = self.axes.samples()
        if len(coords) != len(self.sample_coords):
            self.sample_coords = coords
            self.set_points(np.zeros((8 * len(coords) - 1, 3)))
            self.init_base_stroke_width_array(len(coords))
            self.set_stroke_width(self.stroke_width)
        self.sample_coords = coords
        self.update_sample_points()
        self.max_displayed_vect_len = longest
        size = np.linalg.norm(self.func(coords), axis=1)
        self.magnitude_range = (0, max(float(np.percentile(size, 95)), 1e-9))
        self.update_vectors()


def flat_points(points) -> np.ndarray:
    return np.column_stack([points, np.zeros(len(points))])


class Flowing(Graph):
    """Arrows on the plane, dots drifting along them, and one path to follow by hand."""
    keeps = ("field", "gradient", "name", "slope", "show")

    def build(self, params, components, start):
        self.components = [Many(sp.sympify(part), x, y, t) for part in components]
        together = sp.lambdify((x, y, t), [part.expr for part in self.components], "math")
        try:
            together(0.31, 0.47, 0.0)
            self.plain = together
        except (ArithmeticError, ValueError):
            self.plain = together
        except (NameError, TypeError):  # something only scipy knows
            self.plain = lambda *at: [float(part(*at)) for part in self.components]
        self.changing = any(part.expr.has(t) for part in self.components)
        self.plane.look_at(params.get("interval") or (-5.0, 5.0))
        self.show = Choice("show", {"arrows": "arrows", "flow": "flow", "both": "both"}, params.get("show", "both"))
        self.controls = [self.show]
        self.axes = Axes(lambda p: flat_points(self.plane.to_screen(*p.T)), lambda: flat_points(self.plane.to_screen(0, 0))[0], self.samples)
        self.arrows = Arrows(self.at_points, self.axes, stroke_width=2.5, stroke_opacity=0.9)
        self.drift = Stroke(style.INK, 2.5, 0.75)
        self.track = Stroke(style.ACCENT, 4.5)
        self.start = EasedPoint(params.get("start", start))
        self.points, self.eased = [self.start], [self.start]
        self.handle = TipHandle(self, self.start)
        self.handles = [self.handle]
        self.over = [self.arrows, self.drift, self.track, self.handle.dot]
        self.rng = np.random.default_rng(3)
        self.floats, self.ages = None, None
        self.seen = self.followed = None

    def variables(self):
        return coordinates(self.start, ["point $x$", "point $y$"])

    def samples(self) -> np.ndarray:
        """A grid that stays put on the plane, about as dense whatever the zoom."""
        plane = self.plane
        xs = np.array(ticks(plane.x0, plane.x1, 20))
        step = xs[1] - xs[0]
        ys = np.arange(np.ceil(plane.y0 / step), np.floor(plane.y1 / step) + 1) * step
        self.gap = step * min(plane.x_scale, plane.y_scale)
        at = np.array(np.meshgrid(xs, ys)).reshape(2, -1).T
        way = np.nan_to_num(self.screen_speed(at))
        tips = plane.to_screen(*at.T) + 0.8 * self.gap * way / np.maximum(np.hypot(*way.T), 1e-12)[:, None]
        inside = (tips[:, 0] > plane.left) & (tips[:, 0] < plane.right) & (tips[:, 1] > plane.bottom) & (tips[:, 1] < plane.top)
        return at[inside] if inside.any() else at[:1]

    def at_points(self, points) -> np.ndarray:
        now = self.clock if self.changing else 0.0
        return np.column_stack([part(*points.T, now) for part in self.components])

    def screen_speed(self, points) -> np.ndarray:
        return self.at_points(points) * [self.plane.x_scale, self.plane.y_scale]

    def step(self, dt):
        self.animated = self.show.value != "arrows" or self.changing
        self.tick = min(dt, 1 / 30)
        super().step(dt)

    tick = 0.0

    def redraw(self):
        plane, view = self.plane, self.plane.remember()
        if view != self.seen or self.changing or self.show.value != self.shown:
            if view != self.seen:
                self.floats = None
            self.seen, self.shown = view, self.show.value
            if self.show.value == "flow":
                self.arrows.set_stroke(opacity=0.0)
            else:
                self.arrows.set_stroke(opacity=0.9)
                self.draw_arrows()
        self.drift.draw(*(self.carried() if self.show.value != "arrows" else []))
        spot = tuple(self.start.value)
        key = spot, round(plane.x_scale, 9), round(plane.y_scale, 9)
        near = self.room is not None and (self.room[0] <= [plane.x0, plane.y0]).all() and (self.room[1] >= [plane.x1, plane.y1]).all()
        if key != self.followed or not near or self.changing:
            self.followed = key
            size = 0.0 if self.changing else 0.4 * np.array([plane.x1 - plane.x0, plane.y1 - plane.y0])
            self.room = np.array([plane.x0, plane.y0]) - size, np.array([plane.x1, plane.y1]) + size  # so panning can reuse it
            self.path = self.path_from(np.array(spot), 0.14, 90) if self.changing else self.path_from(np.array(spot))
        self.track.draw(*(plane.path(*self.path.T) if len(self.path) > 1 else []))
        self.handle.draw(spot)

    shown = room = None

    def draw_arrows(self):
        self.samples()
        self.arrows.refresh(0.8 * self.gap)

    def carried(self) -> list[np.ndarray]:
        """Move the drifting dots on a frame, and draw where each has just been."""
        plane = self.plane
        box = np.array([[plane.x0, plane.y0], [plane.x1, plane.y1]])
        if self.floats is None:
            begin = self.rng.uniform(*box, (FLOATING, 2))
            self.floats, self.ages = np.repeat(begin[None], TAIL, axis=0), self.rng.uniform(0, 3, FLOATING)
        # Faster where the field is stronger, but never too fast to see.
        speed = self.screen_speed(self.floats[-1])
        size = np.hypot(*speed.T)
        typical = max(float(np.nanmedian(size)) if np.isfinite(size).any() else 1.0, 1e-9)
        pace = 1.6 * np.tanh(size / (1.5 * typical)) / np.maximum(size, 1e-12) * self.tick
        middle = self.floats[-1] + 0.5 * pace[:, None] * np.nan_to_num(self.at_points(self.floats[-1]))
        after = self.floats[-1] + pace[:, None] * np.nan_to_num(self.at_points(middle))
        self.floats = np.concatenate([self.floats[1:], after[None]])
        self.ages += self.tick
        gone = (self.ages > 3.5) | ~np.isfinite(after).all(axis=1) | (after < box[0]).any(axis=1) | (after > box[1]).any(axis=1)
        if gone.any():
            self.floats[:, gone] = self.rng.uniform(*box, (int(gone.sum()), 2))
            self.ages[gone] = self.rng.uniform(0, 1.5, int(gone.sum()))
        on_screen = [plane.to_screen(*self.floats[k].T) for k in range(0, TAIL, 3)] + [plane.to_screen(*self.floats[-1].T)]
        tails = np.stack(on_screen, axis=1)
        return [corners(tail) for tail in tails if np.hypot(*(tail[-1] - tail[0])) > 0.01]

    def path_from(self, begin, step=0.1, most=260) -> np.ndarray:
        """The curve through a point that follows the field, forwards and back."""
        low, high = self.room
        if (begin < low).any() or (begin > high).any():
            return np.zeros((0, 2))
        onward, closed = self.follow(*map(float, begin), step, most, low, high)
        back = [] if closed else self.follow(*map(float, begin), -step, most, low, high)[0]
        return np.array([*back[:0:-1], *onward])

    def follow(self, px, py, step, most, low, high) -> tuple[list, bool]:
        """Points along the path one way, and whether it came back to where it began.

        It goes a point at a time, so plain numbers are much quicker here than arrays.
        """
        sx, sy, now = self.plane.x_scale, self.plane.y_scale, self.clock if self.changing else 0.0
        (x0, y0), (x1, y1) = map(float, low), map(float, high)

        def heading(a, b):
            try:
                da, db = self.plain(a, b, now)
                da, db = da * sx, db * sy
                size = math.hypot(da, db)
                return (da / size, db / size) if 0 < size < math.inf else None
            except (ArithmeticError, ValueError, TypeError):  # undefined there
                return None
        begin, trail, last = (px, py), [(px, py)], None
        hx, hy = step / sx, step / sy
        for _ in range(most):
            if (a := heading(px, py)) is None or (b := heading(px + hx / 2 * a[0], py + hy / 2 * a[1])) is None or (c := heading(px + hx * b[0], py + hy * b[1])) is None:
                break
            wx, wy = (a[0] + 2 * b[0] + c[0]) / 4, (a[1] + 2 * b[1] + c[1]) / 4
            size = math.hypot(wx, wy)
            if size < 0.7 or last and wx * last[0] + wy * last[1] <= 0:
                break  # the field turns back on itself: it has arrived, or can't go on
            last = wx / size, wy / size
            px, py = px + hx * last[0], py + hy * last[1]
            trail.append((px, py))
            if not (x0 <= px <= x1 and y0 <= py <= y1):
                break
            if len(trail) > 10 and math.hypot((px - begin[0]) * sx, (py - begin[1]) * sy) < 0.6 * abs(step):
                return [*trail, begin], True
        return trail, False

    def switches(self):
        return [(r"\b(?:both|arrows and (?:the )?flow|everything)\b", self.choose(self.show, "both", "arrows and flow")),
                (r"\b(?:hide|no|without|stop|remove)\b.*\b(?:flow|dots|drift\w*|moving|stream ?lines?|motion|animation|particles)\b|\b(?:only|just)\b.*\barrows\b", self.choose(self.show, "arrows", "arrows only")),
                (r"\b(?:hide|no|without|remove)\b.*\b(?:arrows|vectors)\b|\b(?:flow|stream ?lines?|particles)\b", self.choose(self.show, "flow", "flow only")),
                (r"\b(?:arrows|vectors)\b", self.choose(self.show, "both", "arrows shown"))]


class Field(Flowing):
    kind = "field"
    title = "Vector field"
    subjects = {"field", "gradient"}
    examples = [dict(field=(-y, x)), dict(field=(sp.sin(y), sp.sin(x))), dict(field=(x, -y), name="Saddle"), dict(field=(y, -sp.sin(x)), name="Pendulum"),
                dict(field=(sp.sin(y + t), sp.cos(x + t)), name="A field that changes with time")]

    def setup(self, params):
        self.accept(params, *self.keeps, "interval")
        self.source = params.get("gradient")
        parts = (sp.diff(self.source, x), sp.diff(self.source, y)) if self.source is not None else params["field"]
        self.title = params.get("name", "Gradient field" if self.source is not None else self.title)
        self.build(params, parts, (2.0, 1.0))
        a, b = parts
        self.spread = Many(sp.diff(a, x) + sp.diff(b, y), x, y, t)
        self.twist = Many(sp.diff(b, x) - sp.diff(a, y), x, y, t)

    def formulas(self):
        inside = ",\\ ".join(latex(part.expr) for part in self.components)
        return rf"F(x, y) = (\,{inside}\,)", rf"\nabla (\,{latex(self.source)}\,)" if self.source is not None else ""

    def readout(self):
        at = self.start.target
        now = self.clock if self.changing else 0.0
        if self.changing:
            return ["it changes with time $t$", "", "drag the red dot"]
        here = [float(part(*at, now)) for part in self.components]
        return [f"at ({short(at[0])}, {short(at[1])})", f"   $F$ = ({short(here[0], 3)}, {short(here[1], 3)})", f"   divergence = {short(float(self.spread(*at, now)), 3)}",
                f"   curl = {short(float(self.twist(*at, now)), 3)}", "", "drag the red dot"]


class Slopes(Flowing):
    """dy/dx at every point, and the solution through one of them."""
    kind = "slopes"
    title = "Slope field"
    subjects = {"slope"}
    keeps = ("slope", "start")
    examples = [dict(slope=x - y), dict(slope=-x / y, start=(0.0, 2.0)), dict(slope=y * (1 - y / 3), start=(-1.0, 0.5)), dict(slope=sp.sin(x) - y / 3), dict(slope=x * y / 3, start=(0.0, 1.0))]

    def setup(self, params):
        self.accept(params, *self.keeps, "interval")
        self.build(params, (sp.Integer(1), params["slope"]), (0.0, 1.0))
        self.slope = Many(params["slope"], x, y)
        self.controls = []
        self.show.value = "arrows"
        self.arrows.set_points(np.zeros((0, 3)))
        self.dashes = Stroke(style.MAIN, 2.5, 0.8)
        self.over = [self.dashes, self.track, self.handle.dot]

    def carry_over(self):
        return super().carry_over() | {"start": tuple(self.start.target)}

    def draw_arrows(self):
        plane, at = self.plane, self.samples()
        rise = self.slope(*at.T)
        way = np.column_stack([np.full(len(at), plane.x_scale), rise * plane.y_scale])
        steep = ~np.isfinite(rise)
        way[steep] = [0, 1]
        away = 0.33 * self.gap * way / np.hypot(*way.T)[:, None]
        spots = plane.to_screen(*at.T)
        inside = ~steep | (np.abs(at[:, 1]) < 1e-9)
        self.dashes.draw(*(corners([p - d, p + d]) for p, d, good in zip(spots, away, inside) if good and plane.contains(p - d) and plane.contains(p + d)))

    def formulas(self):
        return rf"\frac{{dy}}{{dx}} = {latex(self.slope.expr)}", ""

    def readout(self):
        a, b = self.start.target
        rise = float(self.slope(a, b))
        return [f"solution through ({short(a)}, {short(b)})", f"slope there = {short(rise, 3)}" if np.isfinite(rise) else "slope undefined there", "", "drag the red dot"]

    def switches(self):
        return []


class SpaceField(InSpace, Graph):
    """An arrow at each point of a block of space."""
    kind = "field"
    title = "Vector field in space"
    subjects = {"field"}
    keeps = ("field", "name")

    def setup(self, params):
        self.accept(params, *self.keeps, "show")
        self.components = [Many(sp.sympify(part), x, y, z) for part in params["field"]]
        self.build_space()
        marks = np.linspace(-3, 3, 6)
        self.spots = np.array(np.meshgrid(marks, marks, marks)).reshape(3, -1).T
        self.arrows = Arrows(lambda p: np.column_stack([part(*p.T) for part in self.components]), Axes(self.plane.world, lambda: np.zeros(3), lambda: self.spots), stroke_width=2.5)
        self.arrows.apply_depth_test()
        self.solids = [self.floor, self.axes, self.arrows]
        self.over = [*self.solids, self.plane.mask, self.axis_names]
        self.plane.look(4.6)
        self.plane.scale.value = self.plane.scale.target

    def redraw(self):
        self.draw_space()
        self.arrows.refresh(max(1.0 / self.plane.scale.value * self.reveal, 1e-3))

    def formulas(self):
        return rf"F(x, y, z) = (\,{', '.join(latex(part.expr) for part in self.components)}\,)", ""

    def readout(self):
        a, b, c = (part.expr for part in self.components)
        spread = sp.simplify(sp.diff(a, x) + sp.diff(b, y) + sp.diff(c, z))
        twist = [sp.simplify(e) for e in (sp.diff(c, y) - sp.diff(b, z), sp.diff(a, z) - sp.diff(c, x), sp.diff(b, x) - sp.diff(a, y))]
        return [f"divergence = ${latex(spread)}$", f"curl = $(\\,{', '.join(latex(e) for e in twist)}\\,)$", "", "drag the background to turn"]
