from __future__ import annotations

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import number, x
from mathaide.knobs import Knob
from mathaide.pieces import Fill, Slider, Stroke, circle, corners
from mathaide.request import RequestError
from mathaide.visuals.base import Plot, PointHandle


class Tangent(Plot):
    """The derivative as a limit: a secant line that becomes the tangent as h -> 0."""
    kind = "tangent"
    title = "Tangent line and derivative"
    examples = [
        dict(function=x**2 / 2, at=1.0), dict(function=sp.sin(x), at=1.0),
        dict(function=x**3 / 4 - x, at=-1.0), dict(function=sp.exp(x / 2), at=0.0),
    ]

    def setup(self, params):
        self.accept(params, "at", "h", "interval")
        at = params.get("at", 1.0)
        self.check(at)
        self.at = Slider("point $a$", at, min(-6, at - 2), max(6, at + 2), 0.05)
        self.h = Slider("step $h$", params.get("h", 0.0), 0.0, 3.0, 0.05)
        self.controls = [self.at, self.h]
        self.line = Stroke(style.ACCENT, 4)
        self.rise = Stroke(style.GOOD, 3)
        self.second = Fill(style.ACCENT)
        self.handle = PointHandle(self, self.at)
        self.over = [self.rise, self.line, self.second, self.handle.dot]
        self.frame(at, params.get("interval"))

    def check(self, at):
        if not np.isfinite(self.f(at)[0]):
            raise RequestError(f"That function isn't defined at x = {at:g}.")

    def update(self, params):
        self.accept(params, "at", "h", "interval")
        if "h" in params:
            self.h.set(params["h"])
        if "at" in params:
            at = params["at"]
            self.check(at)
            self.at.low, self.at.high = min(self.at.low, at - 2), max(self.at.high, at + 2)
            self.at.target = at
            self.at.draw()
        if "interval" in params:
            super().update({"interval": params["interval"]})

    def knobs(self):
        return [
            Knob("step h", r"\b(?:the )?(?:step(?: size)?(?: h)?|h|gap|spacing|distance|second point|other point|secant(?: line)?)\b",
                 lambda: self.h.target, lambda v: self.update({"h": v}), self.h.low, self.h.high, nudge=None,
                 more=r"\b(?:away|apart)\b", less=r"\b(?:closer|nearer)\b"),
            Knob("point", r"\b(?:the |red |tangent )*(?<!second )(?<!other )(?:point(?: a\b| of tangency)?|dot|tangent(?: line)?|x|a(?= (?:to|=|equals?|at|by|left|right)\b))",
                 lambda: self.at.target, lambda v: self.update({"at": v})),
        ][::-1]

    def slope_at(self, a, h):
        if h < 1e-3:
            return float(self.f.slope(a)[0])
        ya, yb = self.f([a, a + h])
        return float((yb - ya) / h)

    def redraw(self):
        self.draw_curve()
        plane, a, h = self.plane, self.at.value, self.h.value
        ya, yb = self.f([a, a + h])
        slope = self.slope_at(a, h)
        self.handle.draw(a, ya)
        self.rise.draw()
        self.second.draw()
        if not np.isfinite([ya, slope]).all():
            self.line.draw()
            return
        xs = self.visible(plane.samples(200))
        self.line.draw(*plane.curve(xs, ya + slope * (xs - a)))
        if h >= 1e-3 and np.isfinite(yb):
            corner = [(a, ya), (a + h, ya), (a + h, yb)]
            px, py = zip(*corner)
            px = np.clip(px, plane.x0, plane.x1)
            self.rise.draw(corners(plane.to_screen(px, plane.clamp_y(np.array(py)))))
            if plane.shows(a + h, yb):
                self.second.draw(circle(plane.to_screen(a + h, yb)[0], 0.1))

    def formulas(self):
        a, h = self.at.target, self.h.target
        slope = self.slope_at(a, h)
        if not np.isfinite(slope):
            return super().formulas()[0], ""
        if h == 0:
            built = rf"f\,'({number(a)}) = {number(slope, 4)}"
        else:
            built = rf"\frac{{f(a+h) - f(a)}}{{h}} = {number(slope, 4)}"
        return super().formulas()[0], built

    def readout(self):
        true = float(self.f.slope(self.at.target)[0])
        first = "not differentiable here" if not np.isfinite(true) else f"tangent slope = ${number(true, 4)}$"
        hint = "raise $h$ to see the secant" if self.h.target == 0 else "lower $h$ to 0 for the tangent"
        return [first, hint, "", *self.probe_lines()]

    def grab(self, point):
        return self.handle if self.handle.hit(point) else None
