from __future__ import annotations

import warnings

import numpy as np
import sympy as sp
from scipy.integrate import quad

from mathaide import style
from mathaide.analysis import number, x
from mathaide.knobs import Knob
from mathaide.pieces import Choice, Fill, Slider, rectangle
from mathaide.request import RequestError
from mathaide.visuals.base import Plot

OFFSET = {"left": 0.0, "mid": 0.5, "right": 1.0}
MAX_COUNT = 100


class Riemann(Plot):
    """Rectangles closing in on the area under a curve."""
    kind = "riemann"
    title = "Riemann sum"
    default = x**2
    examples = [
        dict(function=x**2, interval=(0.0, 3.0)), dict(function=sp.sin(x), interval=(0.0, float(sp.pi))),
        dict(function=x**3 - 2 * x, interval=(-2.0, 2.0)), dict(function=sp.sqrt(x), interval=(0.0, 4.0)),
    ]

    def setup(self, params):
        self.accept(params, "interval", "count", "rule")
        self.check_count(params)
        a, b = params.get("interval") or self.usual_range()
        self.count = Slider("rectangles", params.get("count", 8), 1, MAX_COUNT, 1, lambda v: f"{v:.0f}")
        self.start = Slider("from", a, min(-6, a - 1), max(6, b + 1), 0.1)
        self.end = Slider("to", b, min(-6, a - 1), max(6, b + 1), 0.1)
        self.rule = Choice("height taken at", {"left": "left", "middle": "mid", "right": "right"},
                           params.get("rule", "mid"))
        self.controls = [self.count, self.start, self.end, self.rule]
        self.above = Fill(style.ACCENT, 0.35, outline=1.5)
        self.below = Fill(style.HANDLE, 0.35, outline=1.5)
        self.under = [self.above, self.below]
        self.fit(a, b)

    def usual_range(self):
        """A starting range where the function is defined: ln x and 1/x can't start at 0."""
        ranges = [(0.0, 3.0), (1.0, 4.0), (-1.0, 1.0), (-4.0, -1.0)]
        return next((r for r in ranges if np.isfinite(self.f(np.linspace(*r, 301))).all()), ranges[0])

    @staticmethod
    def check_count(params):
        if not 1 <= params.get("count", 1) <= MAX_COUNT:
            raise RequestError(f"I can draw 1 to {MAX_COUNT} rectangles.")

    def fit(self, a, b):
        """Frame the area itself, always including the x axis."""
        ys = self.f(np.linspace(a, b, 400))
        ys = np.append(ys[np.isfinite(ys)], 0.0)
        low, high = max(ys.min(), -1e3), min(ys.max(), 1e3)
        pad_x, pad_y = 0.2 * (b - a), 0.15 * max(high - low, 0.1)
        self.plane.look_at((a - pad_x, b + pad_x), (low - 1.6 * pad_y, high + pad_y))

    def update(self, params):
        self.accept(params, "interval", "count", "rule")
        self.check_count(params)
        if "count" in params:
            self.count.set(params["count"])
        if "rule" in params:
            self.rule.set(params["rule"])
            self.rule.draw()
        if "interval" in params:
            a, b = params["interval"]
            for slider, value in ((self.start, a), (self.end, b)):
                slider.low, slider.high = min(slider.low, a - 1), max(slider.high, b + 1)
                slider.target = value
                slider.draw()
            self.fit(a, b)

    def _span(self, a, b):
        if b - a < 1e-6:
            raise RequestError("The left end has to stay to the left of the right end.")
        self.update({"interval": (a, b)})

    def knobs(self):
        a, b = (lambda: self.start.target), (lambda: self.end.target)
        ends = r"(?:end(?:[- ]?point)?|side|edge|limit|bound(?:ary)?|point|value)\b"
        both = r"\b(?:the )?(?:whole |entire )?(?:interval|region|range|area|both (?:ends|sides|limits|edges)|everything)\b"
        return [
            Knob("number of rectangles", r"\b(?:the )?(?:(?:number|amount|count) of )?(?:the )?(?:approximation|estimate|fit|rectangles?|rects?|strips?|bars?|boxes|slices?|sub-?intervals?|n\b)",
                 lambda: self.count.target, lambda v: self.update({"count": int(v)}), 1, MAX_COUNT, whole=True,
                 nudge=max(1, self.count.target / 2), more=r"\b(?:thinner|narrower|finer|skinnier|smaller|better|accurate)\b",
                 less=r"\b(?:wider|fatter|thicker|coarser|bigger|larger|worse)\b"),
            Knob("left end", rf"\b(?:the )?(?:left|lower|bottom|starting)(?:[- ]hand)? {ends}|\b(?:the )?(?:start|beginning)\b|\ba(?= (?:to|=|equals?|at|by)\b)",
                 a, lambda v: self._span(v, b()), less=r"\b(?:extend|stretch|expand|widen)\b"),
            Knob("right end", rf"\b(?:the )?(?:right|upper|top|ending)(?:[- ]hand)? {ends}|\b(?:the )?(?:end|finish|stop)\b|\bb\b",
                 b, lambda v: self._span(a(), v)),
            Knob("width", both + r"|\b(?:the )?width\b", lambda: b() - a(), lambda v: self._span(a(), a() + v), nudge=1.0,
                 when=r"\b(?:wider|widen|narrower|narrow|double|triple|halve|wide|long|big|extend|longer|shorter|width|stretch|shrink|bigger|smaller|expand)\b"),
            Knob("interval", both, a, lambda v: self._span(v, v + b() - a())),
        ]

    def switches(self):
        kind = r"(?:[- ]?hand)?[- ]?(?:end ?points?|rule|sums?|corners?|heights?|sides?)\b(?: (?:for|of|as) (?:the |their )?(?:heights?|rectangles?))?"
        return [(rf"\b(?:the )?{word}{kind}", self.choose(self.rule, rule, f"heights from the {name}"))
                for word, rule, name in (("left", "left", "left"), ("right", "right", "right"), ("mid(?:dle)?", "mid", "middle"))] + \
            [(r"\b(?:the )?(?:middle|mid[- ]?points?|cent(?:er|re)s?)\b", self.choose(self.rule, "mid", "heights from the middle"))]

    def rectangles(self, a, b, n):
        width = (b - a) / n
        lefts = a + width * np.arange(n)
        return lefts, width, self.f(lefts + width * OFFSET[self.rule.value])

    def redraw(self):
        self.draw_curve()
        plane = self.plane
        n = max(1, round(self.count.value))
        lefts, width, heights = self.rectangles(self.start.value, self.end.value, n)
        above, below = [], []
        grown = heights * self.reveal
        for left, height in zip(lefts, grown):
            if not np.isfinite(height) or height == 0:
                continue
            l, r = sorted(np.clip([left, left + width], plane.x0, plane.x1))
            lo, hi = plane.clamp_y(np.array(sorted([0.0, height])))
            if r > l and hi > lo:
                (sx0, sy0), (sx1, sy1) = plane.to_screen([l, r], [lo, hi])
                (above if height > 0 else below).append(rectangle(sx0, sx1, sy0, sy1))
        self.above.draw(*above)
        self.below.draw(*below)

    def total(self):
        _, width, heights = self.rectangles(self.start.target, self.end.target, int(self.count.target))
        return float(np.sum(heights) * width)

    def exact(self):
        a, b = self.start.target, self.end.target
        if getattr(self, "_exact_for", None) != (a, b):
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    self._exact = quad(lambda t: self.f(t)[0], a, b)[0]
                except Exception:
                    self._exact = np.nan
            self._exact_for = (a, b)
        return self._exact

    def formulas(self):
        total = self.total()
        shown = number(total, 5) if np.isfinite(total) else r"\mathrm{undefined}"
        return super().formulas()[0], rf"\sum_{{i=1}}^{{{self.count.target:.0f}}} f(x_i)\,\Delta x = {shown}"

    def readout(self):
        exact = self.exact()
        if not np.isfinite(exact):
            return ["the integral doesn't settle", "on a value here", "", *self.probe_lines()]
        lines = [f"exact area = ${number(exact, 5)}$"]
        if np.isfinite(self.total()):
            lines.append(f"off by ${number(abs(self.total() - exact))}$")
        return [*lines, "", *self.probe_lines()]
