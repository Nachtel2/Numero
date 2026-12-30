from __future__ import annotations

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import Function, exact_latex, number, x
from mathaide.knobs import Knob
from mathaide.pieces import Choice, Fill, Plane, Slider, Stroke, circle, corners, rectangle
from mathaide.request import RequestError
from mathaide.visuals.base import Plot

MAX_TERMS = 50
SAMPLES = 2**16
CIRCLES = (-6.9, -3.0, *style.PLOT[2:])
WAVE = (-2.75, *style.PLOT[1:])

# One period of each named wave, in terms of an angle from -pi to pi.
WAVES = {
    "square": lambda u: sp.sign(u),
    "sawtooth": lambda u: u / sp.pi,
    "triangle": lambda u: 1 - 2 * sp.Abs(u) / sp.pi,
}


class Fourier(Plot):
    """A periodic function built from sine waves, shown as rotating circles."""
    kind = "fourier"
    title = "Fourier series"
    default = None
    subjects = {"function", "wave"}
    examples = [dict(wave="square", terms=5), dict(wave="sawtooth", terms=6), dict(wave="triangle", terms=3),
                dict(function=x**2, interval=(-1.0, 1.0), terms=4)]

    def __init__(self, params):
        params = dict(params)
        self.period = params.get("interval", (-np.pi, np.pi))
        self.wave = params.get("wave")
        if self.wave is None and params.get("function") is None:
            self.wave = "square"
        if self.wave:
            a, b = self.period
            angle = x if np.isclose(b - a, 2 * np.pi) and np.isclose(a + b, 0) else (x - (a + b) / 2) * 2 * sp.pi / (b - a)
            params["function"] = WAVES[self.wave](angle)
        super().__init__(params)

    def setup(self, params):
        self.accept(params, "terms", "degree", "interval", "wave")
        self.a, b = self.period
        self.length = b - self.a
        self._find_coefficients()
        self.terms = Slider("terms", self.wanted_terms(params, 3), 1, MAX_TERMS, 1, lambda v: f"{v:.0f}")
        self.spin = Choice("circles", {"spin": True, "pause": False}, True)
        self.controls = [self.terms, self.spin]
        self.now = 0.0  # progress of the sweep, in periods

        self.circle_box = Fill(style.PANEL).draw(rectangle(*CIRCLES))
        self.rings = Stroke(style.AXIS, 2)
        self.arms = Stroke(style.INK, 2.5)
        self.link = Stroke(style.MUTED, 1.5)
        self.sum = Stroke(style.ACCENT, 4)
        self.pen = Fill(style.HANDLE)
        self.over = [self.circle_box, self.rings, self.arms, self.sum, self.link, self.pen]

        self.plane = Plane(WAVE)
        size = np.nanmax(np.abs(self._one_period[np.isfinite(self._one_period)]))
        biggest = np.hypot(self.cos, self.sin)[1:].max()
        tall, wide = WAVE[3] - WAVE[2], CIRCLES[1] - CIRCLES[0]
        half = max(1.4 * size, 1.25 * biggest * tall / wide, 0.1)
        self.plane.look_at((self.a, self.a + 2 * self.length), (-half, half))

    @staticmethod
    def wanted_terms(params, default=None):
        n = params.get("terms", params.get("degree", default))
        if n is not None and not 1 <= n <= MAX_TERMS:
            raise RequestError(f"I can add up 1 to {MAX_TERMS} terms.")
        return n

    def update(self, params):
        self.accept(params, "terms", "degree")
        if (n := self.wanted_terms(params)) is not None:
            self.terms.set(n)

    def knobs(self):
        return [Knob("number of terms", r"\b(?:the )?(?:number of )?(?:terms?|approximation|fit|harmonics?|circles?|waves?|sines?|frequenc(?:y|ies))\b",
                     lambda: self.terms.target, lambda v: self.update({"terms": int(v)}), 1, MAX_TERMS, whole=True,
                     nudge=max(1, self.terms.target / 2), more=r"\b(?:better|accurate)\b", less=r"\bworse\b")]

    def switches(self):
        what = r"(?: (?:the )?(?:circles?|spinning|spin|animation|motion|moving|it))*"
        return [(rf"\b(?:pause|stop|freeze|hold){what}\b", self.choose(self.spin, False, "paused")),
                (rf"\b(?:resume|unpause|play|spin|start|restart){what}\b", self.choose(self.spin, True, "spinning"))]

    def needs_rebuild(self, params):
        return bool({"interval", "wave"} & set(params))

    def carry_over(self):
        """What a rebuilt version should keep unless told otherwise."""
        kept = {"terms": int(self.terms.target), "interval": self.period}
        return kept | ({"wave": self.wave} if self.wave else {})

    def _find_coefficients(self):
        grid = self.a + self.length * (np.arange(SAMPLES) + 0.5) / SAMPLES
        self._one_period = values = self.f(grid)
        bad = ~np.isfinite(values)
        if bad.mean() > 0.001 or np.abs(values[~bad]).max() > 1e4:
            raise RequestError("That function isn't finite across a whole period. Try another range.")
        spectrum = np.fft.fft(np.where(bad, 0.0, values)) / SAMPLES
        n = np.arange(MAX_TERMS + 1)
        c = spectrum[: MAX_TERMS + 1] * np.exp(-2j * np.pi * n * (self.a / self.length + 0.5 / SAMPLES))
        self.cos, self.sin = 2 * c.real, -2 * c.imag
        self.cos[0] /= 2
        for part in (self.cos, self.sin):
            part[np.abs(part) < 1e-6 * max(np.abs(values[~bad]).max(), 1e-9)] = 0.0

    def periodic(self, xs):
        return self.f((np.asarray(xs) - self.a) % self.length + self.a)

    def weights(self):
        return np.clip(self.terms.value + 1 - np.arange(MAX_TERMS + 1), 0, 1)

    def partial_sum(self, xs):
        xs = np.atleast_1d(xs)
        n = np.arange(int(np.ceil(self.terms.value)) + 1)
        angles = 2 * np.pi * np.outer(xs, n) / self.length
        w = self.weights()[n]
        return np.cos(angles) @ (self.cos[n] * w) + np.sin(angles) @ (self.sin[n] * w)

    @property
    def animated(self):
        return self.spin.value

    def step(self, dt):
        if self.spin.value:
            self.now = (self.now + dt / 7) % 1.0
        super().step(dt)

    def redraw(self):
        plane = self.plane
        xs = self.visible(plane.samples())
        ys = self.periodic(xs)
        # Leave jumps open rather than joining them with a vertical line.
        jumps = np.flatnonzero(np.abs(np.diff(ys)) > 0.08 * (plane.y1 - plane.y0))
        steep = [j for j in jumps if np.abs(np.diff(ys[max(0, j - 3):j + 5])).min() < 0.2 * abs(ys[j + 1] - ys[j])]
        self.curve.draw(*plane.curve(np.insert(xs, np.add(steep, 1).astype(int), xs[steep] if steep else []),
                                     np.insert(ys, np.add(steep, 1).astype(int), np.nan)))
        fine = self.visible(plane.samples(1400))
        self.sum.draw(*plane.curve(fine, self.partial_sum(fine)))
        self._draw_circles()

    def _draw_circles(self):
        plane = self.plane
        at = plane.x0 + self.now * (plane.x1 - plane.x0)
        scale = plane.y_scale
        n = np.arange(1, MAX_TERMS + 1)
        w = self.weights()[1:]
        size = np.hypot(self.cos[1:], self.sin[1:]) * w
        angle = 2 * np.pi * n * at / self.length + np.arctan2(self.cos[1:], self.sin[1:])
        middle = (CIRCLES[0] + CIRCLES[1]) / 2
        point = np.array([middle, plane.to_screen(0, self.cos[0])[0, 1]])
        box = Plane.__new__(Plane)  # borrow the plane's clipping, in screen units
        box.left, box.right, box.bottom, box.top = CIRCLES
        box.x0, box.x1, box.y0, box.y1 = CIRCLES
        rings, arms = [], []
        for radius, theta in zip(size * scale, angle):
            if radius < 1e-3:
                continue
            fits = (CIRCLES[0] <= point[0] - radius and point[0] + radius <= CIRCLES[1]
                    and CIRCLES[2] <= point[1] - radius and point[1] + radius <= CIRCLES[3])
            if fits:
                rings.append(circle(point, radius))
            tip = point + radius * np.array([np.cos(theta), np.sin(theta)])
            arms += box.line(point, tip)
            point = tip
        self.rings.draw(*rings)
        self.arms.draw(*arms)
        pen = plane.to_screen(at, self.partial_sum(at)[0])[0]
        if self.reveal < 1 or not plane.bottom <= pen[1] <= plane.top:
            self.link.draw()
            self.pen.draw()
            return
        self.link.draw(corners([(np.clip(point[0], *CIRCLES[:2]), pen[1]), pen]))
        self.pen.draw(circle(pen, 0.09))

    def formulas(self):
        name = rf"f(x) = \mathrm{{{self.wave}\ wave}}" if self.wave else super().formulas()[0]
        count = int(self.terms.target)
        w0 = 2 * np.pi / self.length
        parts = []
        if self.cos[0]:
            parts.append((self.cos[0], ""))
        for n in range(1, count + 1):
            inside = "x" if np.isclose(n * w0, 1) else f"{exact_multiple(n * w0)}x"
            for size, fn in ((self.cos[n], "cos"), (self.sin[n], "sin")):
                if size:
                    parts.append((size, rf"\{fn}({inside})"))
        if not parts:
            return name, rf"S_{{{count}}}(x) = 0"
        gap = len(parts) > 4
        shown = parts[:3] + parts[-1:] if gap else parts
        out = ""
        for i, (size, wave) in enumerate(shown):
            if gap and i == 3:
                out += r" + \cdots"
            amount = exact_latex(abs(size), 1e-5)
            sign = "-" if size < 0 else "+"
            out += (f" {sign} " if out else ("-" if size < 0 else "")) + ("" if amount == "1" and wave else amount) + wave
        return name, rf"S_{{{count}}}(x) = {out}"

    def readout(self):
        return ["each circle is one wave", "in the sum", "", *self.probe_lines()]

    def probe_values(self, at):
        return [("f(x)", float(self.periodic([at])[0])),
                (f"S_{{{int(self.terms.target)}}}(x)", float(self.partial_sum(at)[0]))]


def exact_multiple(value: float) -> str:
    for symbol, unit in (("", 1.0), (r"\pi ", np.pi)):
        ratio = value / unit
        if abs(ratio - round(ratio)) < 1e-9:
            return ("" if round(ratio) == 1 and symbol else str(round(ratio))) + symbol
    return number(value)
