"""The complex plane, number lines, Venn diagrams and fractals."""
from __future__ import annotations

import re
from itertools import combinations, product

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import x
from mathaide.graphs import OPERATIONS, GraphError, latex, letters_in, region_of, w
from mathaide.growing import keep_all_but, numbers_in, parsed, read_change, room_for
from mathaide.knobs import Knob
from mathaide.manim import Difference, Intersection, Mobject, Union
from mathaide.pieces import Choice, Eased, EasedPoint, Fill, Slider, Stroke, circle, corners, rectangle, text, text_width, tick_label, ticks
from mathaide.request import RequestError
from mathaide.venn import FRAME, LETTERS, SHAPES, holds, label_spots, outline
from mathaide.venn import MOST as MOST_SETS
from mathaide.linked import Variable, coordinates, degrees
from mathaide.visuals.base import TipHandle
from mathaide.visuals.graphs import Graph, fit, short


def written(value: complex, digits=3) -> str:
    """A complex number as it's written by hand."""
    a, b = (float(f"{part:.{digits}g}") + 0.0 for part in (value.real, value.imag))
    if b == 0:
        return short(a, digits)
    i = {1.0: "i", -1.0: "-i"}.get(b, f"{short(b, digits)}i")
    return i if a == 0 else f"{short(a, digits)} {'-' if b < 0 else '+'} {i.lstrip('-').lstrip('−')}"


class ComplexMap(Graph):
    """What a function does to the whole complex plane, or some complex numbers on it."""
    kind = "complex"
    title = "Complex plane"
    subjects = {"map", "numbers"}
    keeps = ("map", "numbers", "circle")
    examples = [dict(map=w**2), dict(map=sp.exp(w)), dict(map=1 / w), dict(map=w**3 / 4), dict(map=sp.sin(w)), dict(numbers=[3 + 2j])]

    def setup(self, params):
        self.accept(params, *self.keeps, "interval")
        self.map = params.get("map")
        self.numbers = params.get("numbers", [])
        self.grid = [Stroke(style.MAIN, 2.5, 0.85), Stroke(style.ACCENT, 2.5, 0.85)]
        self.arrows = [Fill(style.PALETTE[k % len(style.PALETTE)]) for k in range(len(self.numbers) or 2)]
        self.arc, self.ring = Stroke(style.GOOD, 3), Stroke(style.GRID, 3)
        self.names = Fill(style.INK)
        if self.map is None:
            self.points = self.eased = [EasedPoint((z.real, z.imag)) for z in self.numbers]
            self.handles = [TipHandle(self, p) for p in self.points]
            self.over = [self.ring, *self.arrows, self.arc, self.names, *(h.dot for h in self.handles)]
            self.round = params.get("circle", False)
            fit(self.plane, [(0, 0), (1.3, 1.3), (-1.3, -1.3), *((z.real, z.imag) for z in self.numbers)], 0.25, 1.5)
            return
        self.title = "Complex function"
        self.run, self.slope = (self._ready(e) for e in (self.map, sp.diff(self.map, w)))
        self.progress = Slider("apply $f$", 1.0, 0.0, 1.0, 0.01, lambda v: f"{v:.0%}")
        self.progress.value, self.progress.speed = 0.0, 2.2
        self.controls = [self.progress]
        self.z = EasedPoint((1.0, 1.0))
        self.points, self.eased = [self.z], [self.z]
        self.handles = [TipHandle(self, self.z)]
        self.image = Fill(style.GOOD)
        self.over = [*self.grid, *self.arrows, self.names, self.image, self.handles[0].dot]
        fine, marks = np.linspace(-3, 3, 241) + 1e-7, np.linspace(-3, 3, 13)
        self.rows = [[fine + 1j * m for m in marks], [m + 1j * fine for m in marks]]
        self.images = []
        for family in self.rows:
            for line in family:
                out = self.run(line)
                middle = (line[1:] + line[:-1]) / 2
                torn = np.abs(np.diff(out)) > 4 * np.abs(self.slope(middle) * np.diff(line)) + 1e-3  # across a branch cut
                self.images.append((line, out, torn))
        self.plane.look_at(params.get("interval") or (-6.0, 6.0))

    def variables(self):
        if len(self.points) == 1:
            return complex_parts(self.points[0], "$z$", polar=True)
        return [v for k, p in enumerate(self.points) for v in complex_parts(p, f"$z_{k + 1}$")]

    def grown(self, request):
        if self.map is not None:
            return None
        change = read_change(request, r"(?:complex )?(?:numbers?|points?|arrows?|vectors?|values?|roots?)")
        if change is None or change.verb == "count":
            return None
        now, i = [complex(*p.target) for p in self.points], change.nth
        said = []
        if change.rest:
            found = parsed(f"complex numbers {change.rest}")
            said = found.params.get("numbers") or [] if found and found.kind == "complex" else []
            if not said:
                return None
        elif not change.named:
            return None
        if change.verb == "remove":
            if said and (i := next((k for k, z in enumerate(now) if abs(z - said[0]) < 0.01), None)) is None:
                raise RequestError(f"{written(said[0])} isn't here.")
            now = keep_all_but(now, i, 1, "numbers")
        else:
            said = said or [z for z in (1 + 2j, -2 + 1j, 2 - 1j, -1 - 2j, 3 + 0j, 0 + 2j, -3 + 2j, 1 - 3j) if z not in now][:change.many]
            room_for(len(now), len(said), 24, "numbers")
            now += said
        return self.asked | {"numbers": now}, f"{len(now)} numbers"

    @staticmethod
    def _ready(expr):
        run = sp.lambdify(w, expr, modules=["scipy", "numpy"])

        def call(values):
            values = np.asarray(values, complex)
            with np.errstate(all="ignore"):
                out = np.broadcast_to(np.asarray(run(values), complex), values.shape).copy()
            out[~np.isfinite(out) | (np.abs(out) > 1e6)] = np.nan
            return out
        return call

    def redraw(self):
        if self.map is None:
            self.draw_numbers()
            return
        plane, s = self.plane, self.progress.value
        each = len(self.images) // 2
        for k, stroke in enumerate(self.grid):
            paths = []
            for line, out, torn in self.images[k * each:(k + 1) * each]:
                now = (1 - s) * line + s * out
                for run in np.split(np.arange(len(now)), np.flatnonzero(torn) + 1):
                    if len(run) > 1:
                        paths += plane.path(now[run].real, now[run].imag, 40.0)
            stroke.draw(*paths)
        at = self.z.value
        z = complex(*at)
        out = self.run(np.array([z]))[0]
        here = (1 - s) * z + s * out
        self.handles[0].draw(at)
        self.arrows[0].draw(*plane.arrow((0, 0), at))
        good = np.isfinite(here)
        self.arrows[1].draw(*(plane.arrow((0, 0), (here.real, here.imag)) if good else []))
        self.image.draw(*([circle(plane.to_screen(here.real, here.imag)[0], 0.09)] if good and plane.shows(here.real, here.imag) else []))
        words = [text("$z$", plane.to_screen(*at)[0] + [0.14, 0.1], 0.28)] if plane.shows(*at) else []
        if good and plane.shows(here.real, here.imag) and abs(here - z) * plane.x_scale > 0.4:
            words.append(text("$f(z)$", plane.to_screen(here.real, here.imag)[0] + [0.14, 0.1], 0.28))
        self.names.draw(*words)

    def draw_numbers(self):
        plane, words = self.plane, []
        for arrow, p, handle in zip(self.arrows, self.points, self.handles):
            at = p.value * self.reveal
            arrow.draw(*plane.arrow((0, 0), at))
            handle.draw(at)
            if plane.shows(*at) and self.reveal == 1 and len(self.numbers) <= 12:
                spot, name = plane.to_screen(*at)[0], f"${written(complex(*p.target))}$"
                away = np.array(at) / max(np.hypot(*at), 1e-9)
                wide = text_width(name, 0.24)
                words.append(text(name, spot + 0.26 * away + [-wide / 2 + away[0] * wide / 2, -0.07], 0.24))
        self.names.draw(*words)
        turn = np.linspace(0, 2 * np.pi, 121)
        self.ring.draw(*(plane.path(np.cos(turn), np.sin(turn)) if self.round else []))
        self.arc.draw()
        if len(self.points) == 1 and np.hypot(*self.points[0].value) > 1e-6:
            angle = np.arctan2(*self.points[0].value[::-1])
            size = min(0.35 * np.hypot(*self.points[0].value), 60 / plane.x_scale / 80)
            sweep = np.linspace(0, angle, 40)
            self.arc.draw(*plane.path(size * np.cos(sweep), size * np.sin(sweep)))

    def formulas(self):
        if self.map is not None:
            z = complex(*self.z.target)
            out = self.run(np.array([z]))[0]
            return f"f(z) = {latex(self.map)}", f"f({written(z)}) = {written(out)}" if np.isfinite(out) else rf"f({written(z)})\ \mathrm{{is\ undefined}}"
        if len(self.points) == 1:
            z = complex(*self.points[0].target)
            return f"z = {written(z)}", rf"= {short(abs(z), 4)}\,e^{{{short(np.angle(z), 3)}\,i}}"
        if len(self.points) == 2:
            a, b = (complex(*p.target) for p in self.points)
            return rf"({written(a)}) + ({written(b)}) = {written(a + b)}", rf"({written(a)})({written(b)}) = {written(a * b)}"
        return "", ""

    def readout(self):
        if self.map is not None:
            size = self.slope(np.array([complex(*self.z.target)]))[0]
            grows = [f"near $z$ it stretches {short(abs(size), 3)} times", f"and turns {np.degrees(np.angle(size)):.0f}°"] if np.isfinite(size) else []
            return [*grows, "", "drag the red dot"]
        if len(self.points) == 1:
            z = complex(*self.points[0].target)
            return [f"size = {short(abs(z), 4)}", f"angle = {np.degrees(np.angle(z)):.1f}°", f"conjugate = ${written(z.conjugate())}$", "", "drag the red dot"]
        total = sum(complex(*p.target) for p in self.points)
        return [*([f"sum = ${written(total)}$"] if 2 < len(self.points) <= 8 else []), "drag a red dot"]

    def knobs(self):
        return [Knob("amount applied", r"\b(?:the )?(?:progress|amount|transformation|function|map)\b", lambda: self.progress.target, lambda v: self.progress.set(v), 0, 1, nudge=0.25)] if self.map is not None else []


class NumberLine(Graph):
    """Numbers and inequalities on a line."""
    kind = "numberline"
    title = "Number line"
    subjects = {"inequality", "points"}
    keeps = ("inequality", "points", "view")
    far = 200.0
    examples = [dict(inequality=[[(sp.Integer(-1), "<", x), (x, "<=", sp.Integer(3))]]), dict(points=[-2.0, 0.5, 3.0]), dict(inequality=[[(x, ">", sp.Integer(2))]]), dict(inequality=[[(x**2, ">=", sp.Integer(4))]])]

    def setup(self, params):
        self.accept(params, *self.keeps, "interval")
        self.rule = params.get("inequality")
        spots = params.get("points", [])
        self.plane.across = self.plane.up = False
        self.stretches = self.solve() if self.rule else []
        self.axis, self.shaded = Stroke(style.INK, 3), Stroke(style.GOOD, 11)
        self.ticks, self.names = Stroke(style.INK, 2.5), Fill(style.INK)
        self.full, self.hollow, self.rim = Fill(style.HANDLE), Fill(style.PANEL), Stroke(style.HANDLE, 4)
        self.points = self.eased = [EasedPoint((v, 0.0)) for v in spots]
        self.handles = [LineHandle(self, p) for p in self.points]
        self.beads = [h.dot for h in self.handles]
        self.over = [self.axis, self.ticks, self.shaded, self.hollow, self.rim, self.full, self.names, *(h.dot for h in self.handles)]
        view = params.get("view") or params.get("interval")
        if view is None:
            ends = [e for a, b, *_ in self.stretches for e in (a, b) if abs(e) < self.far] + list(spots)
            low, high = (min(ends), max(ends)) if ends else (-5.0, 5.0)
            room = max(2.0, 0.4 * (high - low))
            view = (min(low - room, -room if high < 20 else low - room), max(high + room, room if low > -20 else high + room))
        self.plane.look_at(view, (-1.0, 1.0))

    def reword(self, request: str) -> str:
        """A point on a line needs only one coordinate."""
        return re.sub(r"\b(points? (?:at|on)|(?:mark|label|highlight)) (?:x ?= ?)?(-?\d+(?:\.\d+)?)(?![\d.,]| ?,)", lambda m: f"{'add a point at' if 'point' not in m[1] else m[1]} ({m[2]}, 0)", request)

    def grown(self, request):
        change = read_change(request, r"(?:numbers?|points?|dots?|values?|inequalit(?:y|ies)|intervals?|parts?|conditions?)")
        if change is None or change.verb == "count":
            return None
        spots, rule = [float(p.target[0]) for p in self.points], self.rule
        note = "added"
        if change.verb == "remove":
            i, value = change.nth, numbers_in(change.rest)
            if value:
                if (i := next((k for k, v in enumerate(spots) if abs(v - value[0]) < 1e-6), None)) is None:
                    raise RequestError(f"There's no point at {short(value[0])}.")
            elif change.rest or not change.named:
                return None
            spots, note = keep_all_but(spots, i, 0 if rule else 1, "points"), "removed"
        elif new := numbers_in(change.rest):
            room_for(len(spots), len(new), 12, "points")
            spots += new
        elif change.rest:
            found = parsed(f"number line {change.rest}")
            if not found or not found.params.get("inequality"):
                return None
            rule = [*rule, "or", *found.params["inequality"]] if rule else found.params["inequality"]
        elif not change.named:
            return None
        else:
            room_for(len(spots), change.many, 12, "points")
            for _ in range(change.many):
                spots.append(next(v for v in (0.0, *(s * k for k in range(1, 20) for s in (1.0, -1.0))) if all(abs(v - s) > 0.4 for s in spots)))
        return ({"inequality": rule} if rule else {}) | ({"points": spots} if spots or not rule else {}), note

    def variables(self):
        several = len(self.points) > 1
        out = [Variable(f"point {k + 1}" if several else "point", lambda p=p: float(p.target[0]), lambda v, p=p: p.set((v, 0.0)))
               for k, p in enumerate(self.points)]

        def move(i, k, j):
            def run(value):
                before = self.rule
                chain = [list(piece) for piece in before[i]]
                chain[k][j] = sp.nsimplify(round(value, 6))
                self.rule = [*before[:i], [tuple(piece) for piece in chain], *before[i + 1:]]
                stretches = self.solve() if self.in_order() else []
                if not stretches:
                    self.rule = before
                    raise RequestError("Nothing would be left.")
                self.stretches = stretches
                self.asked["inequality"] = self.rule
                self.dirty = True
            return run
        ends = [(i, k, j) for i, chain in enumerate(self.rule or []) if not isinstance(chain, str)
                for k, piece in enumerate(chain) for j in (0, 2) if getattr(piece[j], "is_number", False)]
        return out + [Variable("number" if len(ends) == 1 else f"number {n + 1}", lambda i=i, k=k, j=j: float(self.rule[i][k][j]), move(i, k, j)) for n, (i, k, j) in enumerate(ends)]

    def in_order(self) -> bool:
        """Whether each number is still on its own side of the one after it, as in -1 < x <= 3."""
        pairs = [(a, b) for chain in self.rule if not isinstance(chain, str) for a, b in zip(chain, chain[1:])]
        return not any(a[0].is_number and b[2].is_number and ((a[0] >= b[2]) if a[1] in ("<", "<=") else (a[0] <= b[2])) for a, b in pairs)

    def remake(self):
        return self.made_from | ({"inequality": self.rule} if self.rule else {})

    def snapshot(self):
        return super().snapshot(), self.rule, self.stretches

    def restore(self, saved):
        kept, self.rule, self.stretches = saved
        if self.rule:
            self.asked["inequality"] = self.rule
        super().restore(kept)

    def truth(self, values, slack=0.0):
        """Where the inequality holds; `slack` settles what counts as equal."""
        out, joining = None, None
        for part in self.rule:
            if isinstance(part, str):
                joining = part
                continue
            now = np.ones(np.shape(values), bool)
            for gap, op in part_gaps(part):
                with np.errstate(all="ignore"):
                    size = np.broadcast_to(np.asarray(gap(np.asarray(values, float)), complex), np.shape(values))
                size = np.where(np.abs(size.imag) < 1e-9, size.real, np.nan) * (1 if ">" in op else -1)
                now &= (size >= -slack) if "=" in op else (size > slack)
            out = now if out is None else out | now if joining == "or" else out & now
        return out

    def solve(self) -> list[tuple]:
        """(from, to, whether each end counts) for every stretch that satisfies it."""
        xs = np.linspace(-self.far, self.far, 400001)
        holds = self.truth(xs, 1e-9)
        edges = np.flatnonzero(np.diff(holds.astype(int)))
        ends = [-np.inf] if holds[0] else []
        for k in edges:
            a, b, left = xs[k], xs[k + 1], holds[k]
            for _ in range(40):
                m = (a + b) / 2
                a, b = (m, b) if bool(self.truth(np.array([m]))[0]) == left else (a, m)
            tidy = round((a + b) / 2, 6) + 0.0
            ends.append(tidy)
        ends += [np.inf] if holds[-1] else []
        out = []
        for a, b in zip(ends[0::2], ends[1::2]):
            out.append((max(a, -1e9), min(b, 1e9), *(bool(np.isfinite(e) and self.truth(np.array([e]), 1e-5 * (1 + abs(e)))[0]) for e in (a, b))))
        joined: list[tuple] = []
        for stretch in out:  # x != 2 leaves a hole; two parts that share a closed end are one
            if joined and joined[-1][1] == stretch[0] and joined[-1][3] and stretch[2]:
                joined[-1] = (joined[-1][0], stretch[1], joined[-1][2], stretch[3])
            else:
                joined.append(stretch)
        return joined

    def redraw(self):
        plane = self.plane
        if (plane.y0, plane.y1) != (-1.0, 1.0):
            plane.look_at((plane.x0, plane.x1), (-1.0, 1.0))
        y = plane.to_screen(0, 0)[0, 1]
        self.axis.draw(corners([(plane.left + 0.1, y), (plane.right - 0.1, y)]), corners([(plane.right - 0.28, y + 0.12), (plane.right - 0.1, y), (plane.right - 0.28, y - 0.12)]),
                       corners([(plane.left + 0.28, y + 0.12), (plane.left + 0.1, y), (plane.left + 0.28, y - 0.12)]))
        at = [plane.to_screen(v, 0)[0, 0] for v in ticks(plane.x0, plane.x1, 11)]
        self.ticks.draw(*(corners([(s, y - 0.09), (s, y + 0.09)]) for s in at if plane.left + 0.3 < s < plane.right - 0.3))
        shaded, full, hollow, words = [], [], [], []
        for a, b, with_a, with_b in self.stretches:
            low, high = max(a, plane.x0), min(b, plane.x1)
            if low < high:
                shaded.append(corners([(plane.to_screen(low, 0)[0, 0], y), (plane.to_screen(low + (high - low) * self.reveal, 0)[0, 0], y)]))
            for end, counts in {(a, with_a), (b, with_b)}:
                if plane.x0 <= end <= plane.x1 and self.reveal == 1:
                    (full if counts else hollow).append(circle((plane.to_screen(end, 0)[0, 0], y), 0.13))
                    words.append(text(f"${short(end)}$", (plane.to_screen(end, 0)[0, 0], y + 0.3), 0.27, "center"))
        self.shaded.draw(*shaded)
        words += [text(tick_label(v), (s, y - 0.36), 0.2, "center") for v, s in zip(ticks(plane.x0, plane.x1, 11), at) if plane.left + 0.3 < s < plane.right - 0.3]
        self.full.draw(*full)
        self.hollow.draw(*hollow)
        self.rim.draw(*full, *hollow)
        for p, handle in zip(self.points, self.handles):
            handle.draw((p.value[0], 0.0))
            if plane.x0 <= p.value[0] <= plane.x1:
                words.append(text(f"${short(p.target[0])}$", (plane.to_screen(p.value[0], 0)[0, 0], y + 0.3), 0.27, "center"))
        self.names.draw(*words)

    def formulas(self):
        if not self.rule:
            return "", ""
        signs = {"<=": r"\leq", ">=": r"\geq"}
        said = []
        for part in self.rule:
            if isinstance(part, str):
                said.append(rf"\ \mathrm{{{part}}}\ ")
            else:
                said.append(latex(part[0][0]) + "".join(f" {signs.get(op, op)} {latex(b)}" for _, op, b in part))
        return "".join(said), r"\ \cup\ ".join(self.stretch(*s) for s in self.stretches[:4]) + (r"\ \cup\ \ldots" if len(self.stretches) > 4 else "")

    def stretch(self, a, b, with_a, with_b) -> str:
        if a == b:
            return rf"\{{{short(a)}\}}"
        left, right = r"-\infty" if a <= -1e9 else short(a), r"\infty" if b >= 1e9 else short(b)
        return f"{'[' if with_a else '('}{left},\\ {right}{']' if with_b else ')'}"

    def readout(self):
        if self.rule:
            if not self.stretches:
                return ["no numbers satisfy it"]
            lines = ["filled dot: included", "open dot: not included"]
            return lines if any(abs(e) < 1e9 for a, b, *_ in self.stretches for e in (a, b)) else ["every number satisfies it"]
        values = sorted(p.target[0] for p in self.points)
        return ([f"{short(values[1] - values[0])} apart", ""] if len(values) == 2 else []) + ["drag a dot"] * bool(values)


def part_gaps(part):
    for a, op, b in part:
        yield sp.lambdify(x, sp.sympify(a - b), modules=["scipy", "numpy"]), op


class LineHandle(TipHandle):
    def drag(self, point):
        self.point.set((round(self.visual.plane.to_maths(point)[0] / self.snap) * self.snap, 0.0))


class Venn(Graph):
    """Two to five sets, and the parts of them that a phrase picks out."""
    kind = "venn"
    title = "Venn diagram"
    subjects = {"sets", "region"}
    keeps = ("sets", "region")
    examples = [dict(sets=["A", "B"], region="all"), dict(sets=["A", "B", "C"], region="all"), dict(sets=["A", "B"], region="any"), dict(sets=["A", "B"], region="a minus b"), dict(sets=["A", "B"], region="one"), dict(sets=["A", "B", "C", "D"], region="all")]
    NAMES = {"all": "in all of them", "any": "in at least one", "one": "in exactly one", "two": "in exactly two", "three": "in exactly three", "four": "in exactly four", "neither": "in none of them"}

    def setup(self, params):
        self.accept(params, *self.keeps)
        self.sets = params.get("sets") or list(LETTERS[:max(2, letters_in(params.get("region", "")))])
        n = len(self.sets)
        self.plane.across = self.plane.up = False
        self.plane.look_at((-5.0, 5.0))
        self.spots = SHAPES[n]
        shapes = [Fill(style.INK).draw(corners(outline(spot))) for spot in self.spots]
        frame = Fill(style.INK).draw(rectangle(-FRAME[0], FRAME[0], -FRAME[1], FRAME[1]))
        # manim cuts the outlines into separate pieces, one for each combination of sets.
        self.where, self.outlines = list(product((False, True), repeat=n)), []
        for inside in self.where:
            piece = frame if not any(inside) else shapes[inside.index(True)] if sum(inside) == 1 else Intersection(*(s for s, yes in zip(shapes, inside) if yes))
            away = [s for s, yes in zip(shapes, inside) if not yes]
            if away:
                piece = Difference(piece, Union(*away) if len(away) > 1 else away[0])
            self.outlines.append(piece.get_points().copy())
        self.fills = [Fill(style.GOOD) for _ in self.where]
        self.glow = [Eased(0.0, 10.0) for _ in self.where]
        self.eased = self.glow
        self.rims, self.frame_line = [Stroke(style.PALETTE[k], 5) for k in range(n)], Stroke(style.AXIS, 2.5)
        self.words = [Fill(style.PALETTE[k]) for k in range(n)]
        self.over = [*self.fills, self.frame_line, *self.rims, *self.words]
        self.choose_region(params.get("region", "all"))

    def choose_region(self, said: str):
        try:
            wanted = region_of(said, len(self.sets))
        except GraphError as error:
            raise RequestError(str(error)) from error
        for glow, inside in zip(self.glow, self.where):
            glow.target = float(wanted(*inside))
        self.asked["region"] = said

    def carry_over(self):
        return {"sets": self.sets, "region": self.asked["region"]}

    def needs_rebuild(self, params):
        return "sets" in params or letters_in(params.get("region", "")) > len(self.sets)

    def update(self, params):
        self.accept(params, *self.keeps)
        self.choose_region(params["region"])

    # -- More sets, and fewer --

    def grown(self, request):
        if m := re.fullmatch(r"\W*(?:please )?(?:rename|call|name|label|change) (?:the )?(?:set |circle )?(.+?) (?:to|as|into) (.+?)\W*|\W*(?:please )?(?:call|name|label) (?:the )?set (\w+) (.+?)\W*", request, re.I):
            old, new = (m[1], m[2]) if m[1] else (m[3], m[4])
            if (i := self.which(old)) is not None:
                return {"sets": [*self.sets[:i], capital(new), *self.sets[i + 1:]], "region": self.asked["region"]}, f"set {LETTERS[i]} is now {capital(new)}"
            return None
        change = read_change(request, r"(?:sets?|circles?|groups?|categor(?:y|ies)|ellipses?|ovals?)")
        if change is None:
            return None
        sets = list(self.sets)
        if change.verb == "count":
            if not 2 <= change.many <= MOST_SETS:
                raise RequestError(f"I can draw Venn diagrams of 2 to {MOST_SETS} sets. manim has no way to show every combination of more.")
            sets = [*sets[:change.many], *(self.spare(sets, k) for k in range(len(sets), change.many))]
        elif change.verb == "add":
            names = change.names
            if not change.named and (not names or any(not re.fullmatch(r"[a-z][\w'-]*(?: [\w'-]+){0,2}", n) for n in names)):
                return None
            more = max(change.many, len(names))
            if len(sets) + more > MOST_SETS:
                raise RequestError(f"I can draw up to {MOST_SETS} sets: with more, some combinations would have nowhere to go.")
            for name in names or [None] * more:
                if name and any(name == s.lower() for s in sets):
                    raise RequestError(f"{capital(name)} is already there.")
                sets.append(capital(name) if name else self.spare(sets, len(sets)))
        else:
            i = change.nth
            if change.rest and (i := self.which(change.rest)) is None:
                if change.named:
                    raise RequestError(f"There's no set called “{change.rest}” here.")
                return None
            if not change.named and not change.rest:
                return None
            sets = keep_all_but(sets, i, 2, "sets")
            if all(s in LETTERS for s in sets):
                sets = list(LETTERS[:len(sets)])
        region = self.asked["region"]
        if letters_in(region) and (change.verb == "remove" or letters_in(region) > len(sets)):
            region = "all"  # the letters may mean other sets now
        return {"sets": sets, "region": region}, " | ".join(sets)

    @staticmethod
    def spare(sets, k) -> str:
        return next(letter for letter in LETTERS[k:] + LETTERS if letter not in sets)

    def which(self, said: str) -> int | None:
        said = re.sub(r"^(?:the |set |circle )+", "", said.lower().strip())
        names = [s.lower() for s in self.sets]
        return names.index(said) if said in names else LETTERS.lower().index(said) if len(said) == 1 and said in LETTERS.lower()[:len(names)] else None

    def chosen(self) -> tuple:
        return tuple(bool(glow.target) for glow in self.glow)

    def snapshot(self):
        return super().snapshot(), self.chosen()

    def restore(self, saved):
        kept, chosen = saved
        super().restore(kept)
        for glow, on in zip(self.glow, chosen):
            glow.target = float(on)

    def redraw(self):
        plane = self.plane
        for fill, glow, shape in zip(self.fills, self.glow, self.outlines):
            fill.set_fill(opacity=0.6 * glow.value * self.reveal)
            points = np.zeros_like(shape)
            points[:, :2] = plane.to_screen(*shape[:, :2].T)
            fill.set_points(points if glow.value > 0.01 else points[:0])
        for rim, words, name, spot, (x, y, side) in zip(self.rims, self.words, self.sets, self.spots, label_spots(len(self.sets))):
            rim.draw(*plane.path(*outline(spot, part=max(self.reveal, 0.02)).T))
            at = plane.to_screen(x, y)[0]
            room = (at[0] - plane.left if side == "right" else plane.right - at[0]) - 0.1
            words.draw(text(name.replace("$", ""), at - [0, 0.1], 0.32 if len(self.sets) < 4 else 0.27, side, max_width=min(2.6, room)))
        self.frame_line.draw(*plane.path(*np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]).T * np.array(FRAME)[:, None]))

    def grab(self, point):
        """Clicking a part switches it on or off."""
        at = self.plane.to_maths(point)
        if not self.plane.contains(point) or abs(at[0]) > FRAME[0] or abs(at[1]) > FRAME[1]:
            return None
        glow = self.glow[self.where.index(tuple(bool(holds(spot, *at[:2])) for spot in self.spots))]
        self.past = [*getattr(self, "past", [])[-49:], self.snapshot()]
        glow.target = 1.0 - glow.target
        return Still()

    def meaning(self) -> tuple[str, str]:
        """(symbols, words) for what's coloured in."""
        n = len(self.sets)
        letters, shown = LETTERS[:n], self.chosen()
        table = [("all", r" \cap ".join(letters)), ("any", r" \cup ".join(letters)), ("neither", "(" + r" \cup ".join(letters) + ")'")]
        for c in letters:
            rest = r" \cup ".join(letters.replace(c, ""))
            table += [(c, c), (f"not {c}", f"{c}'"), (f"only {c}", rf"{c} \setminus ({rest})" if n > 2 else rf"{c} \setminus {rest}")]
        for a, b in combinations(letters, 2):
            table += [(f"{a} and {b}", rf"{a} \cap {b}"), (f"{a} or {b}", rf"{a} \cup {b}"), (f"{a} minus {b}", rf"{a} \setminus {b}"), (f"{b} minus {a}", rf"{b} \setminus {a}")]
        table.append(("one", r"A \,\triangle\, B" if n == 2 else ""))
        if n > 2:
            table += [("(a or b) and c", r"(A \cup B) \cap C"), ("(a and b) or c", r"(A \cap B) \cup C"), ("a and (b or c)", r"A \cap (B \cup C)"), ("a or (b and c)", r"A \cup (B \cap C)")]
            table += [(" and ".join(who), r" \cap ".join(who)) for size in range(3, n) for who in combinations(letters, size)] + [(" or ".join(who), r" \cup ".join(who)) for size in range(3, n) for who in combinations(letters, size)]
            table += [(word, "") for word in ("two", "three", "four")[:n - 2]]
        for said, symbols in table:
            wanted = region_of(said.lower(), n)
            if shown == tuple(bool(wanted(*inside)) for inside in self.where):
                return symbols, self.NAMES.get(said, "") if n > 2 or said in ("one", "neither") else {"all": "in both", "any": "in either, or both"}.get(said, "")
        return "", "" if any(shown) else "nothing chosen"

    def formulas(self):
        return self.meaning()[0], ""

    def readout(self):
        plain = [f"${letter}$: {name}" for letter, name in zip(LETTERS, self.sets) if name != letter]
        words = self.meaning()[1]
        return [*plain, *([words] if words else []), "", "click a part to colour it", *(["say: add another set"] if len(self.sets) < MOST_SETS else [])]

    # -- Asking for parts by name --

    def said_first(self, request: str) -> str | None:
        """ "shade only a", "highlight the intersection", "a and not b"."""
        s = re.sub(r"[^\w()' ∪∩-]", " ", request.lower())
        for k, name in enumerate(self.sets):
            if name.lower() not in LETTERS.lower():
                s = re.sub(rf"\b{re.escape(name.lower())}\b", LETTERS[k].lower(), s)
        s = s.replace("∪", " or ").replace("∩", " and ").replace("'", " ")
        for digit, word in enumerate(("one", "two", "three", "four", "five"), 1):
            s = re.sub(rf"\b{word}\b", str(digit), s)
        s = re.sub(r"^\s*(?:(?:please|now|can you|just show|show(?: me)?|shade|highlight|colou?r(?: in)?|fill(?: in)?|mark|what is|what about|the (?:part|region|area|things?|elements?)(?: that (?:is|are))?|in|of|set|sets) )+", "", s + " ").strip()
        s = re.sub(r"^(?:the|part|parts|region|things|elements|inside|in|which are|that are) (?=.)", "", re.sub(r"^the ", "", s)).strip()
        n = len(self.sets)
        for words, name in OPERATIONS:
            if re.fullmatch(rf"(?:the )?(?:{words})(?: of (?:them|the sets|both|all \d|the 2|a and b(?: and c)?|a b and c))?", s):
                if name in ("three", "four") and n < ("three", "four").index(name) + 3:
                    raise RequestError(f"There are only {n} sets here. Try: add a set")
                self.choose_region(name)
                return self.NAMES[name]
        if s and re.fullmatch(r"(?:[a-e()]|and|or|not|only|just|union|intersect(?:ion|s|ed)?|of|minus|without|but|the|complement|symmetric|difference|neither|nor|both|-|\s)+", s) and re.search(r"\b[a-e]\b", s):
            if letters_in(s) > n:
                if re.search(r"\b(?:and|or|not|minus|union|intersect\w*|without)\b", s) and letters_in(s) == n + 1:
                    return None  # a new diagram of all of them
                raise RequestError(f"There are only {n} sets here. Try: add a set")
            self.choose_region(re.sub(r"\bbut\b", "and", re.sub(r"\bthe\b", " ", s)).replace("and and", "and"))
            return f"{s} coloured in"
        return None


def capital(name: str) -> str:
    name = name.strip(" \"'“”")
    return name[:1].upper() + name[1:]


class Still:
    """What's held after a click that has nothing to drag."""

    def drag(self, point):
        pass


class Pixels(Mobject):
    """A rectangle whose colours are worked out on the graphics card by manim's own shaders."""

    data_dtype = np.dtype([("point", np.float32, (3,))])  # all those shaders take

    def init_colors(self):
        pass

    def __init__(self, folder: str, box, **uniforms):
        self.shader_folder = folder
        super().__init__(shading=(0.0, 0.0, 0.0))
        left, right, bottom, top = box
        self.set_points([[left, top, 0], [left, bottom, 0], [right, top, 0], [right, bottom, 0]])
        self.set_uniform(**uniforms)


def rgb(colour: str, alpha=False):
    out = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return np.array([*out, 1.0] if alpha else out)


SKY = ("#0B1030", "#1D3C78", "#2E7FB8", "#58C4DD", "#CDEFF5", "#FFE7A8", "#FFD166", "#E8743B", "#4A1530")


def complex_parts(point, name, polar=False) -> list[Variable]:
    """Sliders for a complex number's two parts, and perhaps its size and angle."""
    out = coordinates(point, [f"{name} real", f"{name} imaginary"])
    if not polar:
        return out

    def put(size=None, turn=None):
        z = complex(*point.target)
        z = (abs(z) if size is None else size) * np.exp(1j * (np.angle(z) if turn is None else np.radians(turn)))
        point.set((z.real, z.imag))
    return [*out, Variable(f"size of {name}", lambda: abs(complex(*point.target)), lambda v: put(size=v), signed=False),
            Variable("angle", lambda: float(np.degrees(np.angle(complex(*point.target)))), lambda v: put(turn=v), -180.0, 180.0, 1.0, show=degrees)]


class Fractal(Graph):
    """The Mandelbrot set, Julia sets, and which root Newton's method finds."""
    kind = "fractal"
    title = "Mandelbrot set"
    subjects = {"fractal"}
    keeps = ("fractal", "c", "roots")
    TITLES = {"mandelbrot": "Mandelbrot set", "julia": "Julia set", "newton": "Newton's fractal"}
    examples = [dict(fractal="mandelbrot"), dict(fractal="julia"), dict(fractal="newton")]

    def setup(self, params):
        self.accept(params, *self.keeps)
        self.which = which = params["fractal"]
        self.title = self.TITLES[which]
        starts = {"mandelbrot": [(-0.4, 0.55)], "julia": [(-0.8, 0.156)], "newton": [(1.0, 0.0), (-0.5, 0.866), (-0.5, -0.866)]}[which]
        if which == "julia" and "c" in params:
            starts = [(params["c"].real, params["c"].imag)]
        if which == "newton" and "roots" in params:
            starts = [(r.real, r.imag) for r in params["roots"]]
        self.points = self.eased = [EasedPoint(p) for p in starts]
        self.handles = [TipHandle(self, p, 0.001 if which != "newton" else 0.05) for p in self.points]
        self.detail = Slider("steps", 30 if which == "newton" else 120, 1, 60 if which == "newton" else 400, 1, lambda v: f"{v:.0f}")
        self.controls = [self.detail]
        self.orbit, self.stops = Stroke(style.INK, 2), Fill(style.INK)
        self.rims = Stroke(style.INK, 2.5)
        looks = {f"color{k}": rgb(c) for k, c in enumerate(SKY)}
        if which == "newton":
            looks = {f"color{k}": rgb(c, True) for k, c in enumerate((style.MAIN, style.ACCENT, style.GOOD, style.HANDLE, style.THIRD))}
            looks |= dict(saturation_factor=0.0, black_for_cycles=0.0, is_parameter_space=0.0, julia_highlight=0.0, n_roots=float(len(starts)))
            looks |= {f"{name}{k}": np.zeros(2) for name, count in (("coef", 6), ("root", 5)) for k in range(count)}
        else:
            looks |= dict(parameter=np.zeros(2), opacity=1.0, mandelbrot=float(which == "mandelbrot"))
        self.pixels = Pixels(f"{'newton' if which == 'newton' else 'mandelbrot'}_fractal", style.PLOT, scale_factor=1.0, offset=np.zeros(3), n_steps=1.0, **looks)
        self.under, self.over = [self.pixels], [self.orbit, self.stops, self.rims, *(h.dot for h in self.handles)]
        self.plane.look_at((-2.9, 1.7) if which == "mandelbrot" else (-2.6, 2.6))

    def redraw(self):
        plane = self.plane
        spots = [p.value for p in self.points]
        steps = max(1.0, round(self.detail.value * min(1.0, 0.05 + self.reveal)))
        looks = dict(scale_factor=float(plane.x_scale), n_steps=float(steps),
                     offset=np.array([plane.left - plane.x0 * plane.x_scale, plane.bottom - plane.y0 * plane.y_scale, 0.0]))
        if self.which == "newton":
            coefs = np.poly([complex(*p) for p in spots])[::-1]
            looks |= {f"coef{k}": np.array([c.real, c.imag]) for k, c in enumerate(coefs.astype(complex))} | {f"root{k}": np.array(p) for k, p in enumerate(spots)}
        elif self.which == "julia":
            looks["parameter"] = np.array(spots[0])
        self.pixels.set_uniform(**looks)
        for handle, spot in zip(self.handles, spots):
            handle.draw(spot)
        self.rims.draw(*(circle(h.position, 0.12) for h in self.handles if h.position is not None))
        path = self.steps_from(complex(*spots[0])) if self.which == "mandelbrot" else []
        self.orbit.draw(*(plane.path(np.real(path), np.imag(path)) if len(path) > 1 else []))
        self.stops.draw(*(circle(plane.to_screen(z.real, z.imag)[0], 0.035) for z in path if plane.shows(z.real, z.imag)))

    @staticmethod
    def steps_from(c, most=60) -> list[complex]:
        z, out = 0j, [0j]
        for _ in range(most):
            z = z * z + c
            out.append(z)
            if abs(z) > 4:
                break
        return out

    def formulas(self):
        if self.which == "newton":
            coefs = np.round(np.poly([complex(*p.target) for p in self.points]), 3)
            n = len(coefs) - 1
            terms = []
            for k, c in enumerate(coefs.astype(complex)):
                if abs(c) > 1e-9:
                    power = {0: "", 1: "z"}.get(n - k, f"z^{n - k}")
                    size = written(c)
                    terms.append(power if size == "1" and power else f"-{power}" if size in ("-1", "−1") and power else f"({size}){power}" if " " in size else size + power)
            return "p(z) = " + " + ".join(terms).replace("+ -", "- ").replace("+ −", "- "), r"z \rightarrow z - \frac{p(z)}{p\,'(z)}"
        return r"z \rightarrow z^2 + c", f"c = {written(complex(*self.points[0].target), 4)}"

    def readout(self):
        wide = f"{short(self.plane.x1 - self.plane.x0, 3)} units across"
        if self.which == "newton":
            return ["each colour ends at one root", wide, "", "drag the roots, scroll to zoom"]
        if self.which == "julia":
            inside = abs(self.steps_from(complex(*self.points[0].target), 400)[-1]) <= 4
            return ["in one piece" if inside else "scattered dust", wide, "", "drag the dot to change $c$"]
        escape = self.steps_from(complex(*self.points[0].target), 400)
        said = "never escapes: in the set" if abs(escape[-1]) <= 4 else f"escapes after {len(escape) - 1} steps"
        return [said, wide, "", "drag the dot, scroll to zoom"]

    def variables(self):
        if self.which == "newton":
            return [v for k, p in enumerate(self.points) for v in coordinates(p, [f"root {k + 1} real", "imaginary"])]
        return coordinates(self.points[0], ["$c$ real", "$c$ imaginary"], -2.0, 2.0, 0.005, across=1)

    def carry_over(self):
        spots = [complex(*p.target) for p in self.points]
        return {"fractal": self.which} | ({"c": spots[0]} if self.which == "julia" else {"roots": spots} if self.which == "newton" else {})

    def knobs(self):
        def put(value):
            self.detail.target = value
        return [Knob("steps", r"\b(?:the )?(?:number of )?(?:steps|iterations|detail|depth)\b", lambda: self.detail.target, put, 1, self.detail.high, whole=True, nudge=None)]
