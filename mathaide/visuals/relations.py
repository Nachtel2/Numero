"""Curves and regions given by equations in x and y, and maps of a surface's heights."""
from __future__ import annotations

import contourpy
import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import x
from mathaide.graphs import Many, latex, y
from mathaide.growing import LIMITS, RULES, colour_index, keep_all_but, read_change, read_function, read_relations, room_for
from mathaide.knobs import Knob
from mathaide.linked import coordinates
from mathaide.pieces import Choice, EasedPoint, Fill, Slider, Stroke, circle, corners, text, text_width, tick_label, ticks
from mathaide.request import RequestError
from mathaide.visuals.base import TipHandle
from mathaide.visuals.graphs import Graph, short

SIGNS = {"=": "=", "<": "<", ">": ">", "<=": r"\leq", ">=": r"\geq"}
GRID = (281, 151)


def lattice(plane, size=GRID):
    return np.linspace(plane.x0, plane.x1, size[0]), np.linspace(plane.y0, plane.y1, size[1])


def solution_near(f, points, level, cell) -> np.ndarray:
    """Whether Newton's method finds f = level close to each point. Beside a pole it runs away."""
    at = points.copy()
    with np.errstate(all="ignore"):
        for _ in range(5):
            a, b = at.T
            rise = np.stack([(f(a + 1e-4 * cell[0], b) - f(a - 1e-4 * cell[0], b)) / 2e-4, (f(a, b + 1e-4 * cell[1]) - f(a, b - 1e-4 * cell[1])) / 2e-4], axis=1)  # for each cell moved
            steep = (rise**2).sum(axis=1, keepdims=True)
            step = (f(a, b) - level)[:, None] * rise / np.where(steep > 0, steep, np.inf)
            at = at - np.nan_to_num(step, nan=1e9, posinf=1e9, neginf=-1e9) * cell
        left = np.abs(f(*at.T) - level) <= 0.2 * np.abs(f(*points.T) - level) + 1e-9
        return left & (np.hypot(*((at - points) / cell).T) < 1.5)


def level_lines(f, xs, ys, heights, level) -> list[np.ndarray]:
    """Where f(x, y) = level, as (n, 2) lines; not the poles, where f only jumps past it."""
    out = []
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    lines = contourpy.contour_generator(xs, ys, np.ma.masked_invalid(heights)).lines(level)
    if not lines:
        return []
    near = np.split(solution_near(f, np.concatenate(lines), level, np.array([dx, dy])), np.cumsum([len(line) for line in lines])[:-1])
    for line, close in zip(lines, near):
        off = np.abs(f(*line.T) - level)
        i = np.clip(((line[:, 0] - xs[0]) / dx).astype(int), 0, len(xs) - 2)
        j = np.clip(((line[:, 1] - ys[0]) / dy).astype(int), 0, len(ys) - 2)
        around = np.abs(np.stack([heights[j, i], heights[j + 1, i], heights[j, i + 1], heights[j + 1, i + 1]]) - level).max(axis=0)
        good = (off <= 0.6 * around + 1e-9) & close
        for run in np.split(np.arange(len(line)), np.flatnonzero(np.diff(good)) + 1):
            if len(run) > 1 and good[run[0]]:
                out.append(line[run])
    return out


class Implicit(Graph):
    """Every point (x, y) that makes an equation or inequality true."""
    kind = "implicit"
    title = "Implicit curve"
    subjects = {"relations"}
    keeps = ("relations", "name")
    examples = [dict(relations=[(x**2 / 4 + y**2, "=", 4.0)]), dict(relations=[(y**2 - x**3 + 2 * x, "=", 1.0)], name="Elliptic curve"), dict(relations=[(x**3 + y**3 - 3 * x * y, "=", 0.0)], name="Folium of Descartes"),
                dict(relations=[(sp.sin(x) + sp.sin(y), "=", 0.5)]), dict(relations=[(y - x**2 / 2, ">", 0.0), (y - x - 3, "<", 0.0)])]

    def setup(self, params):
        self.accept(params, *self.keeps, "interval")
        self.rules = params["relations"]
        self.regions = any(op != "=" for _, op, _ in self.rules)
        self.title = params.get("name", "Region" if self.regions else self.title)
        self.sides = [Many(self.simplest(e, c), x, y) for e, _, c in self.rules]
        lone = len(self.rules) == 1 and self.sides[0].expr.equals(self.rules[0][0]) and self.rules[0][2] != 0
        c = self.rules[0][2]
        self.level = Slider("right side", c, min(0.0, 3 * c), max(4.0, 3 * c), 0.05) if lone else None
        self.controls = [self.level] if lone else []
        self.curves = [Stroke(colour, 5) for colour in style.PALETTE[:len(self.rules)]]
        self.filled = Fill(style.GOOD, 0.35)
        self.under, self.over = [self.filled], self.curves
        self.drawn = None
        self.plane.look_at(params.get("interval") or self.suitable())

    def grown(self, request):
        change = read_change(request, r"(?:equations?|curves?|inequalit(?:y|ies)|relations?|conditions?|graphs?|functions?|regions?)")
        if change is None:
            return None
        rules = [(e, op, self.level.target if self.level else c) for e, op, c in self.rules]
        if change.verb == "count" or not change.rest and not change.named:
            return None
        if change.verb == "remove":
            i = change.nth
            if change.rest and (i := colour_index(change.rest, len(rules))) is None:
                gone = read_relations(change.rest)
                if gone is None:
                    return None
                e, op, c = gone[0]
                i = next((k for k, (f, sign, d) in enumerate(rules) if sign == op and sp.simplify((f - d) - (e - c)) == 0), None)
                if i is None:
                    raise RequestError("That one isn't here.")
            return {"relations": keep_all_but(rules, i, 1, "of them")}, "one removed"
        if change.rest:
            f = read_function(change.rest)
            new = [(y - f, "=", 0.0)] if f is not None else read_relations(change.rest)
            if new is None:
                return None
        else:
            spare = [read_relations(one)[0] for one in (LIMITS if self.regions else RULES)]
            new = [one for one in spare if one not in rules][:change.many]
        room_for(len(rules), len(new), 6, "equations")
        return {"relations": [*rules, *new]}, f"{len(rules) + len(new)} together"

    @staticmethod
    def simplest(e, c):
        """Without squared factors, which touch zero but never cross it."""
        try:
            whole = sp.expand(e - sp.nsimplify(c))
            if whole.is_polynomial(x, y) and whole.free_symbols:
                _, factors = sp.factor_list(whole)
                if any(power > 1 for _, power in factors):
                    return sp.Mul(*(factor for factor, power in factors))
        except (sp.PolynomialError, ValueError):
            pass
        return e

    def levels(self, now=True) -> list[float]:
        if self.level:
            return [self.level.value if now else self.level.target]
        return [c if f.expr.equals(e) else 0.0 for f, (e, _, c) in zip(self.sides, self.rules)]

    def suitable(self):
        """A view that holds the whole curve, if it closes up."""
        for half in (3.0, 6.0, 12.0, 25.0, 60.0):
            self.plane.look_at((-half, half))
            xs, ys = lattice(self.plane)
            lines = [line for f, c in zip(self.sides, self.levels()) for line in level_lines(f, xs, ys, f(*np.meshgrid(xs, ys)), c)]
            if self.regions:  # wide enough to see the edge of every part of it
                if half >= 6 and all(level_lines(f, xs, ys, f(*np.meshgrid(xs, ys)), c) for f, c in zip(self.sides, self.levels())):
                    return -half, half
                continue
            if lines:
                points = np.concatenate(lines)
                size = max(np.abs(points[:, 0]).max() / half, np.abs(points[:, 1]).max() / self.plane.y1)
                if size < 0.9 and size > 0.25:
                    return -half, half
        return -6.0, 6.0

    def redraw(self):
        plane = self.plane
        key = (plane.remember(), tuple(self.levels()), self.reveal)
        if key == self.drawn:
            return
        self.drawn = key
        xs, ys = lattice(plane)
        grid = np.meshgrid(xs, ys)
        inside = None
        for f, c, (_, op, _), stroke in zip(self.sides, self.levels(), self.rules, self.curves):
            heights = f(*grid)
            lines = level_lines(f, xs, ys, heights, c)
            paths = [corners(plane.to_screen(*line.T)) for line in lines]
            if op in "<>":  # the edge isn't included
                paths = [corners(p) for line in lines for p in dashed(plane.to_screen(*line.T))]
            stroke.draw(*(p[:max(3, 2 * int(len(p) * self.reveal / 2) + 1)] for p in paths))
            if op != "=":
                room = (heights - c) * (1 if ">" in op else -1)
                inside = room if inside is None else np.minimum(inside, room)
        shaded = []
        if inside is not None:
            for ring, holes in zip(*contourpy.contour_generator(xs, ys, np.ma.masked_invalid(inside), fill_type="OuterOffset").filled(0.0, np.inf)):
                shaded += [corners(plane.to_screen(*ring[a:b].T)) for a, b in zip(holes, holes[1:]) if b - a > 2]
        self.filled.draw(*shaded)
        self.empty = not shaded if inside is not None else not any(len(s.get_points()) for s in self.curves)

    empty = False

    def formulas(self):
        said = []
        for (e, op, c), now in zip(self.rules, [self.level.target] if self.level else [c for _, _, c in self.rules]):
            rest = sp.expand(e - y)
            if now == 0 and rest.free_symbols <= {x}:  # y > x^2, as it was probably said
                said.append(f"y {SIGNS[op]} {latex(-rest)}")
            else:
                said.append(f"{latex(e)} {SIGNS[op]} {short(now)}")
        return said[0], r",\ \ ".join(said[1:])

    def readout(self):
        lines = []
        if len(self.rules) == 1 and self.rules[0][1] == "=" and (what := self.conic()):
            lines.append(what)
        if self.empty:
            lines.append("nothing here makes it true" if self.regions else "no points on it in view")
        if any(op in "<>" for _, op, _ in self.rules):
            lines.append("dashed edges aren't included")
        return lines

    def conic(self) -> str | None:
        e = sp.expand(self.rules[0][0])
        if not e.is_polynomial(x, y) or sp.Poly(e, x, y).total_degree() != 2:
            return "a straight line" if e.is_polynomial(x, y) and sp.Poly(e, x, y).total_degree() == 1 else None
        p = sp.Poly(e, x, y)
        a, b, c = (float(p.coeff_monomial(m)) for m in (x**2, x * y, y**2))
        spread = b * b - 4 * a * c
        return "a parabola" if abs(spread) < 1e-12 else "a hyperbola" if spread > 0 else "a circle" if a == c and b == 0 else "an ellipse"

    def knobs(self):
        if not self.level:
            return []

        def put(value):
            self.level.low, self.level.high = min(self.level.low, value), max(self.level.high, value)
            self.level.target = value
            self.level.draw()
        return [Knob("right side", r"\b(?:the )?(?:right(?:[- ]hand)? side|constant|level|value)\b", lambda: self.level.target, put)]


def dashed(points, on=0.14, off=0.1) -> list[np.ndarray]:
    """A line along the points, broken into dashes of even length."""
    far = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))]
    out = []
    for start in np.arange(0, far[-1], on + off):
        at = np.r_[start, far[(far > start) & (far < start + on)], min(start + on, far[-1])]
        if at[-1] > at[0]:
            out.append(np.column_stack([np.interp(at, far, points[:, k]) for k in (0, 1)]))
    return out


def shades(count: int) -> list[str]:
    """Colours from low to high."""
    stops = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in ("#3D5A98", style.MAIN, style.GOOD, style.ACCENT, style.HANDLE)], float)
    at = np.linspace(0, len(stops) - 1, max(count, 2))[:count]
    return ["#" + "".join(f"{int(round(np.interp(k, range(len(stops)), stops[:, i]))):02X}" for i in range(3)) for k in at]


class Contour(Graph):
    """A map of f(x, y): each line joins points of the same height."""
    kind = "contour"
    title = "Contour map"
    subjects = {"height"}
    keeps = ("height",)
    most = 14
    examples = [dict(height=h) for h in ((x**2 + y**2) / 4, x * y / 2, sp.sin(x) + sp.cos(y), 3 * sp.exp(-(x**2 + y**2) / 4))]

    def variables(self):
        return coordinates(self.at, ["point $x$", "point $y$"])

    def setup(self, params):
        self.accept(params, *self.keeps, "interval")
        self.f = Many(params["height"], x, y)
        self.fx, self.fy = self.f.slope(x), self.f.slope(y)
        self.lines = [Stroke(style.MAIN, 3.5) for _ in range(self.most)]
        self.backs, self.words = Fill(style.PANEL), Fill(style.INK)
        self.at = EasedPoint(params.get("start", (1.0, 1.0)))
        self.points, self.eased = [self.at], [self.at]
        self.handle = TipHandle(self, self.at)
        self.handles = [self.handle]
        self.uphill = Fill(style.GOOD)
        self.over = [*self.lines, self.backs, self.words, self.uphill, self.handle.dot]
        self.gradient = Choice("gradient", {"off": False, "on": True}, True)
        self.controls = [self.gradient]
        self.drawn = None
        self.plane.look_at(params.get("interval") or (-5.0, 5.0))
        if not np.isfinite(self.f(*np.meshgrid(*lattice(self.plane, (41, 23))))).any():
            raise RequestError("That isn't defined anywhere in view.")

    def redraw(self):
        plane = self.plane
        if (key := (plane.remember(), self.reveal)) != self.drawn:
            self.drawn = key
            self._map()
        at = self.at.value
        self.handle.draw(at)
        up = np.array([float(self.fx(*at)), float(self.fy(*at))])
        self.uphill.draw(*(plane.arrow(at, at + up) if self.gradient.value and np.isfinite(up).all() and plane.shows(*at) else []))

    def _map(self):
        plane = self.plane
        xs, ys = lattice(plane, (201, 109))
        heights = self.f(*np.meshgrid(xs, ys))
        seen = heights[np.isfinite(heights)]
        for line in self.lines:
            line.draw()
        words, backs = [], []
        if len(seen):
            low, high = np.percentile(seen, [1, 97])
            levels = ticks(low, high, 9)[:self.most] if high > low else []
            shown = levels[:max(1, int(np.ceil(len(levels) * self.reveal)))]
            for level, colour, stroke in zip(shown, shades(len(levels)), self.lines):
                stroke.set_stroke(colour)
                lines = [plane.to_screen(*line.T) for line in level_lines(self.f, xs, ys, heights, level)]
                stroke.draw(*(corners(line) for line in lines))
                if lines and self.reveal == 1:
                    longest = max(lines, key=len)
                    spot = next((longest[int(len(longest) * k) % len(longest)] for k in (0.12, 0.37, 0.62, 0.87) if self._room(longest[int(len(longest) * k) % len(longest)], backs)), None)
                    if spot is not None:
                        wide = text_width(tick_label(level), 0.17) / 2 + 0.05
                        backs.append(corners([spot + [-wide, -0.11], spot + [wide, -0.11], spot + [wide, 0.11], spot + [-wide, 0.11], spot + [-wide, -0.11]]))
                        words.append(text(tick_label(level), spot + [0, -0.06], 0.17, "center"))
        self.backs.draw(*backs)
        self.words.draw(*words)

    def _room(self, spot, taken) -> bool:
        plane = self.plane
        return plane.left + 0.4 < spot[0] < plane.right - 0.4 and plane.bottom + 0.3 < spot[1] < plane.top - 0.3 and all(np.hypot(*(spot - back[0, :2])) > 0.55 for back in taken)

    def formulas(self):
        return f"f(x, y) = {latex(self.f.expr)}", ""

    def readout(self):
        a, b = self.at.target
        slope = float(self.fx(a, b)), float(self.fy(a, b))
        lines = [f"at ({short(a)}, {short(b)})", f"   height = {short(float(self.f(a, b)), 4)}" if np.isfinite(self.f(a, b)) else "   undefined"]
        if self.gradient.value and np.isfinite(slope).all():
            lines += [f"   gradient = ({short(slope[0], 3)}, {short(slope[1], 3)})", "it points straight uphill"]
        return [*lines, "", "drag the red dot"]

    def switches(self):
        return [(r"\b(?:hide|no|without|remove)\b.*\bgradients?\b(?: (?:vector|arrow))?", self.choose(self.gradient, False, "gradient hidden")), (r"\bgradients?(?: (?:vector|arrow))?\b", self.choose(self.gradient, True, "gradient shown"))]
