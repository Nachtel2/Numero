from __future__ import annotations

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import number, polynomial, series_latex, x
from mathaide.knobs import Knob
from mathaide.pieces import Choice, Fill, Slider, Stroke, corners, rectangle
from mathaide.request import RequestError
from mathaide.visuals.base import Plot, PointHandle

MAX_DEGREE = 20


class Taylor(Plot):
    """A function and its Taylor polynomial, with a live degree and centre."""
    kind = "taylor"
    title = "Taylor series"
    examples = [
        dict(function=sp.sin(x), at=0.0, degree=5), dict(function=sp.exp(x), at=0.0, degree=3),
        dict(function=sp.cos(x), at=0.0, degree=6), dict(function=sp.log(x), at=1.0, degree=5),
        dict(function=1 / (1 + x**2), at=0.0, degree=8),
    ]

    def setup(self, params):
        self.accept(params, "at", "degree", "terms", "error", "interval")
        centre = params.get("at")
        if centre is None:
            # Maclaurin where possible; ln x, 1/x and friends need another centre.
            centre = next((c for c in (0.0, 1.0, 2.0, -1.0) if self.f.taylor(c, 1) is not None), 0.0)
        if self.f.taylor(centre, 1) is None:
            raise RequestError(f"That function has no Taylor series at x = {centre:g}.")
        params = self.count_terms(params, centre)
        self.check_degree(params)
        self.degree = Slider("degree", params.get("degree", 3), 0, MAX_DEGREE, 1, lambda v: f"{v:.0f}")
        self.centre = Slider("centre", centre, min(-6, centre - 2), max(6, centre + 2), 0.1)
        self.centre.set = self._set_centre
        self.error = Choice("shade the error", {"off": False, "on": True}, params.get("error", False))
        self.controls = [self.degree, self.centre, self.error]

        self.band = Fill(style.GOOD, 0.10)
        self.band_edges = Stroke(style.GOOD, 2, 0.6)
        self.gap = Fill(style.HANDLE, 0.30)
        self.under = [self.band, self.band_edges, self.gap]
        self.poly = Stroke(style.ACCENT, 5)
        self.handle = PointHandle(self, self.centre)
        self.over = [self.poly, self.handle.dot]
        self.frame(centre, params.get("interval"))

    @staticmethod
    def check_degree(params):
        if params.get("degree", 0) > MAX_DEGREE:
            raise RequestError(f"I can go up to degree {MAX_DEGREE}.")

    def count_terms(self, params, centre):
        """ "with 5 terms": the degree at which that many have appeared."""
        if "terms" not in params or "degree" in params:
            return params
        used, wanted = self._used(centre), params["terms"]
        if not 1 <= wanted <= max(1, len(used)):
            raise RequestError(f"I can show 1 to {max(1, len(used))} terms of that.")
        return params | {"degree": int(used[wanted - 1])}

    def _set_centre(self, value):
        self.centre.target = float(np.clip(round(value, 1), self.centre.low, self.centre.high))

    def update(self, params):
        self.accept(params, "at", "degree", "terms", "error", "interval")
        params = self.count_terms(params, params.get("at", self.centre.target))
        self.check_degree(params)
        if "at" in params:
            at = params["at"]
            if self.f.taylor(at, 1) is None:
                raise RequestError(f"That function has no Taylor series at x = {at:g}.")
            self.centre.low, self.centre.high = min(self.centre.low, at - 2), max(self.centre.high, at + 2)
            self.centre.target = at  # exactly as asked, not snapped to the slider's grid
            self.centre.draw()
        if "degree" in params:
            self.degree.set(params["degree"])
        if "error" in params:
            self.error.set(params["error"])
            self.error.draw()
        if "interval" in params:
            super().update({"interval": params["interval"]})

    def _used(self, centre=None) -> np.ndarray:
        """Degrees that have a term: sin x only has odd ones."""
        coefs = self.f.taylor(self.centre.target if centre is None else centre, MAX_DEGREE)
        return np.flatnonzero(np.abs(coefs) > 1e-12) if coefs is not None else np.arange(1)

    def knobs(self):
        used = self._used()
        return [
            Knob("degree", r"\b(?:the )?(?:degree|order|polynomial|approximation|fit)\b", lambda: self.degree.target,
                 lambda v: self.update({"degree": int(v)}), 0, MAX_DEGREE, whole=True,
                 more=r"\b(?:better|accurate)\b", less=r"\bworse\b"),
            Knob("number of terms", r"\b(?:the )?(?:number of )?terms?\b",
                 lambda: float(np.sum(used <= self.degree.target)),
                 lambda v: self.update({"degree": int(used[int(v) - 1])}), 1, max(1, len(used)), whole=True),
            Knob("centre", r"\b(?:the |its )?(?:cent(?:er|re)(?: ?point)?|expansion point|point|dot|recent(?:er|re))\b(?: a\b)?",
                 lambda: self.centre.target, lambda v: self.update({"at": v})),
        ]

    def switches(self):
        return [(r"\b(?:hide|no|without|turn off|stop showing) (?:the )?(?:error|shading)\b", self.choose(self.error, False, "error hidden")),
                (r"\b(?:shade|turn on|show)(?: me)? (?:the )?error\b", self.choose(self.error, True, "error shaded"))]

    def coefficients(self):
        """Coefficients at the current centre; the newest term fades in with the degree."""
        coefs = self.f.taylor(self.centre.value, MAX_DEGREE)
        if coefs is None:
            return None
        weight = np.clip(self.degree.value + 1 - np.arange(MAX_DEGREE + 1), 0, 1)
        return coefs * weight

    def redraw(self):
        self.draw_curve()
        plane, centre = self.plane, self.centre.value
        coefs = self.coefs = self.coefficients()
        self.handle.draw(centre, self.f(centre)[0])
        self._draw_band(centre if coefs is not None else None)
        if coefs is None:
            self.poly.draw()
            self.gap.draw()
            return
        xs = self.visible(plane.samples())
        ps = polynomial(coefs, centre, xs)
        self.poly.draw(*plane.curve(xs, ps))
        self.gap.draw(*(self._between(xs, self.f(xs), ps) if self.error.value else []))

    def _between(self, xs, top, bottom):
        ok = np.isfinite(top) & np.isfinite(bottom)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
        for a, b in zip(edges[0::2], edges[1::2]):
            if b - a > 1:
                up = self.plane.to_screen(xs[a:b], self.plane.clamp_y(top[a:b]))
                down = self.plane.to_screen(xs[a:b], self.plane.clamp_y(bottom[a:b]))[::-1]
                yield corners(np.concatenate([up, down, up[:1]]))

    def _draw_band(self, centre):
        plane = self.plane
        radius = self.f.radius(centre) if centre is not None else np.inf
        if not np.isfinite(radius):
            self.band.draw()
            self.band_edges.draw()
            return
        ends = [centre - radius, centre + radius]
        a, b = plane.to_screen(np.clip(ends, plane.x0, plane.x1), 0)[:, 0]
        self.band.draw(*([rectangle(a, b, plane.bottom, plane.top)] if b > a else []))
        self.band_edges.draw(*(
            corners([(s, plane.bottom), (s, plane.top)])
            for e, s in zip(ends, (a, b)) if plane.x0 < e < plane.x1))

    def formulas(self):
        n, a = int(self.degree.target), self.centre.target
        coefs = self.f.taylor(a, MAX_DEGREE)
        built = rf"P_{{{n}}}(x) = {series_latex(coefs[: n + 1], a)}" if coefs is not None else ""
        return super().formulas()[0], built

    def readout(self):
        radius = self.f.radius(self.centre.target)
        if self.coefs is None:
            first = "no series at this centre"
        elif np.isinf(radius):
            first = "converges for every $x$"
        else:
            first = f"converges within {number(radius)} of the centre"
        return [first, "", *self.probe_lines()]

    def probe_values(self, at):
        values = super().probe_values(at)
        if self.coefs is not None:
            p = float(polynomial(self.coefs, self.centre.value, np.array([at]))[0])
            n = int(self.degree.target)
            values += [(f"P_{{{n}}}(x)", p), ("error", abs(p - values[0][1]))]
        return values

    def grab(self, point):
        return self.handle if self.handle.hit(point) else None
