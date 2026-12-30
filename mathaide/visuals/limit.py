from __future__ import annotations

import signal
import threading
from contextlib import contextmanager

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import number, x
from mathaide.knobs import Knob
from mathaide.pieces import Fill, Slider, Stroke, circle, corners, rectangle
from mathaide.request import RequestError
from mathaide.visuals.base import Plot


class Limit(Plot):
    """A limit by approach from each side, and by epsilon and delta."""
    kind = "limit"
    title = "Limit"
    default = sp.sin(x) / x
    examples = [
        dict(function=sp.sin(x) / x, at=0.0), dict(function=(x**2 - 1) / (x - 1), at=1.0),
        dict(function=(1 + 1 / x)**x, at=np.inf), dict(function=sp.Abs(x) / x, at=0.0),
        dict(function=sp.exp(x), at=-np.inf),
    ]

    def setup(self, params):
        self.accept(params, "at", "side", "epsilon", "interval")
        self.a = float(params.get("at", 0.0))
        self.far = np.isinf(self.a)
        self.side = None if self.far else params.get("side")
        self.left, self.right = one_sided_limits(self.f, self.a)
        if self.far:
            self.left = self.right
        self.value = self._agreed()
        self.epsilon = Slider(r"tolerance $\epsilon$", params.get("epsilon", 0.5), 0.02, 2.0, 0.02)
        self.gap = Slider("how far out" if self.far else "distance from $a$",
                          4.0 if self.far else 1.5, 0.0, 20.0 if self.far else 3.0, 0.02)
        self.controls = [self.gap, self.epsilon]

        self.good_x = Fill(style.GOOD, 0.13)
        self.good_y = Fill(style.ACCENT, 0.13)
        self.edges = Stroke(style.ACCENT, 1.5, 0.7)
        self.under = [self.good_x, self.good_y, self.edges]
        self.target = Stroke(style.MUTED, 1.5)
        self.hole = Fill(style.PANEL)
        self.hole_rim = Stroke(style.MAIN, 3)
        self.walkers = Fill(style.HANDLE)
        self.over = [self.target, self.hole, self.hole_rim, self.walkers]

        level = self.value if self.value is not None and np.isfinite(self.value) else 0.0
        if "interval" in params:
            xs = params["interval"]
        elif self.far:
            xs = (-2.0, 22.0) if self.a > 0 else (-22.0, 2.0)
        else:
            xs = (self.a - 6, self.a + 6)
        self.plane.look_at(xs, y_centre=level if abs(level) > 2 else 0.0)
        if self.far:
            self.plane.look_at(xs, (level - 3.2, level + 3.2))

    def _agreed(self) -> float | None:
        """The limit, or None if it doesn't exist."""
        if self.side:
            return {"left": self.left, "right": self.right}[self.side]
        if self.left is None or self.right is None:
            return None
        same = self.left == self.right or abs(self.left - self.right) < 1e-6 * max(1, abs(self.left))
        return self.left if same else None

    def update(self, params):
        self.accept(params, "epsilon", "interval")
        if "epsilon" in params:
            if not self.epsilon.low <= params["epsilon"] <= self.epsilon.high:
                raise RequestError(f"Epsilon can be {self.epsilon.low:g} to {self.epsilon.high:g} here.")
            self.epsilon.set(params["epsilon"])
        if "interval" in params:
            super().update({"interval": params["interval"]})

    def knobs(self):
        near = r"\b(?:the )?(?:distance|gap|points|dots|(?:point|dot)(?! to -?\d))(?: from (?:a|it|the point|the limit)\b)?"
        return [
            Knob("distance", (r"\b(?:how far out|x)\b|" if self.far else r"\bx\b(?=.*\b(?:closer|nearer|away|further|farther)\b)|") + near, lambda: self.gap.target, self.gap.set,
                 self.gap.low, self.gap.high, nudge=None,
                 more=r"\b(?:further|farther|away|apart|out)\b", less=r"\b(?:closer|nearer|in|together)\b"),
            Knob("epsilon", r"\b(?:the )?(?:epsilon|tolerance|band|error)\b", lambda: self.epsilon.target,
                 lambda v: self.update({"epsilon": v}), self.epsilon.low, self.epsilon.high, nudge=None,
                 more=r"\b(?:loosen|looser|widen|wider|thicker|fatter)\b", less=r"\b(?:tighten|tighter|narrower|stricter|thinner|narrow)\b"),
        ]

    def needs_rebuild(self, params):
        return bool({"at", "side"} & set(params))

    def carry_over(self):
        return {"at": self.a, "epsilon": self.epsilon.target}

    def directions(self):
        if self.far:
            return [np.sign(self.a)]
        return {"left": [-1], "right": [1], None: [-1, 1]}[self.side]

    def reach(self, epsilon) -> float | None:
        """delta (or, at infinity, the cut-off N) that keeps f within epsilon of L."""
        if self.value is None or not np.isfinite(self.value):
            return None
        if self.far:
            d = np.geomspace(1e5, 1e-2, 6000)
            inside = np.abs(self.f(np.sign(self.a) * d) - self.value) < epsilon
        else:
            d = np.geomspace(1e-5, 8.0, 6000)
            inside = np.all([np.abs(self.f(self.a + s * d) - self.value) < epsilon for s in self.directions()], axis=0)
        fails = np.flatnonzero(~inside)
        if len(fails) == 0:
            return float(d[-1])
        return float(d[fails[0] - 1]) if fails[0] > 0 else None

    def redraw(self):
        self.draw_curve()
        plane, eps = self.plane, self.epsilon.value
        self._draw_bands(eps)
        self._draw_hole()
        dots, lines = [], []
        for s in self.directions():
            at = s * self.gap.value if self.far else self.a + s * max(self.gap.value, 1e-6)
            height = self.f(at)[0]
            if plane.shows(at, height):
                spot = plane.to_screen(at, height)[0]
                dots.append(circle(spot, 0.11))
                lines.append(corners([spot, (plane.left if s < 0 else plane.right, spot[1])]))
        self.walkers.draw(*dots)
        self.target.draw(*lines)

    def _draw_bands(self, eps):
        plane = self.plane
        self.good_x.draw()
        self.good_y.draw()
        self.edges.draw()
        if self.value is None or not np.isfinite(self.value):
            return
        low, high = plane.to_screen(0, plane.clamp_y(np.array([self.value - eps, self.value + eps])))[:, 1]
        if high > low:
            self.good_y.draw(rectangle(plane.left, plane.right, low, high))
            self.edges.draw(*(corners([(plane.left, y), (plane.right, y)]) for y in (low, high)))
        reach = self.reach(eps)
        if reach is None:
            return
        if self.far:
            ends = sorted((np.sign(self.a) * reach, np.sign(self.a) * 1e9))
        else:
            ends = [self.a - reach * (-1 in self.directions()), self.a + reach * (1 in self.directions())]
        l, r = plane.to_screen(np.clip(ends, plane.x0, plane.x1), 0)[:, 0]
        if r > l:
            self.good_x.draw(rectangle(l, r, plane.bottom, plane.top))

    def _draw_hole(self):
        spots = []
        if not self.far and self.f.undefined_at(self.a):
            for limit in {self.left, self.right} - {None}:
                if self.plane.shows(self.a, limit):
                    spots.append(self.plane.to_screen(self.a, limit)[0])
        self.hole.draw(*(circle(s, 0.09) for s in spots))
        self.hole_rim.draw(*(circle(s, 0.09) for s in spots))

    def formulas(self):
        where = (r"\infty" if self.a > 0 else r"-\infty") if self.far else number(self.a)
        side = {"left": "^{-}", "right": "^{+}", None: ""}[self.side]
        if self.value is None:
            result = r"\ \mathrm{does\ not\ exist}"
        else:
            result = "= " + show(self.value)
        return super().formulas()[0], rf"\lim_{{x \rightarrow {where}{side}}} f(x) {result}"

    def readout(self):
        lines = []
        for s in self.directions():
            at = s * self.gap.target if self.far else self.a + s * self.gap.target
            if self.gap.target > 0 or self.far:
                lines.append(f"$f({number(at, 4)})$ = ${show(self.f(at)[0])}$")
        if self.value is None and not self.far:
            lines += [f"from the left: ${show(self.left)}$", f"from the right: ${show(self.right)}$"]
        reach = self.reach(self.epsilon.target)
        if reach is not None:
            lines.append(rf"within $\epsilon$ once $|x| > {number(reach)}$" if self.far
                         else rf"$\delta$ = ${number(reach)}$ keeps $f$ within $\epsilon$")
        return [*lines, "", *self.probe_lines()]


def show(value) -> str:
    if value is None:
        return r"\mathrm{never\ settles}"
    if np.isnan(value):
        return r"\mathrm{undefined}"
    if np.isinf(value):
        return r"\infty" if value > 0 else r"-\infty"
    return number(value, 4)


def one_sided_limits(f, a: float) -> tuple[float | None, float | None]:
    """(from the left, from the right); None where the function never settles."""
    if np.isinf(a):
        one = _limit(f, sp.oo if a > 0 else -sp.oo, None)
        return one, one
    exact = sp.nsimplify(a, [sp.pi], tolerance=1e-10)
    return _limit(f, exact, "-"), _limit(f, exact, "+")


def _limit(f, a, side) -> float | None:
    try:
        with time_limit(1.0):
            found = sp.limit(f.expr, x, a, side) if side else sp.limit(f.expr, x, a)
        if found.is_extended_real and found.is_number and not found.has(sp.Limit):
            return float(found)
        if isinstance(found, sp.AccumBounds):
            return None
    except Exception:
        pass  # too slow or too hard for sympy: watch the numbers instead
    d = np.geomspace(1e3, 1e8, 40) if side is None else np.geomspace(1e-2, 1e-7, 40)
    step = float(sp.sign(a)) if side is None else (1 if side == "+" else -1)
    values = f(step * d if side is None else float(a) + step * d)
    tail = values[-12:]
    if not np.isfinite(tail).all():
        return None
    if np.abs(tail).min() > 1e3 and np.all(np.diff(np.abs(tail)) > 0):
        return float(np.sign(tail[-1]) * np.inf)
    return float(tail[-1]) if np.ptp(tail) < 1e-2 * max(1, abs(tail[-1])) else None


@contextmanager
def time_limit(seconds: float):
    """Interrupt a slow calculation, so one hard limit can't freeze the lesson."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def stop(*_):
        raise TimeoutError

    previous = signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
