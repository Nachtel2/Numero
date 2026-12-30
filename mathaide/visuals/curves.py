"""Several functions at once, functions in pieces, and curves traced out by a moving point."""
from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import Function, x
from mathaide.graphs import MOST_CURVES, Many, latex, t, theta, y
from mathaide.growing import FUNCTIONS, colour_index, keep_all_but, parsed, read_change, read_function, read_relations, room_for
from mathaide.knobs import Knob
from mathaide.pieces import Choice, Fill, PolarPlane, Slider, Stroke, circle, text
from mathaide.request import RequestError
from mathaide.visuals.base import Plot
from mathaide.visuals.graphs import Graph, Runner, fit, short

OTHERS = (style.THIRD, "#F4A9C0", "#5CD0B3", "#C98A4B")  # the colours of curves beside the first
OTHER_COLOURS = ("purple", "pink", "teal", "brown")
NAMES = "fghpqruv"


class Several(Plot):
    """Functions on the same axes: where they cross, and the area between them."""
    kind = "several"
    title = "Several functions"
    subjects = {"functions"}
    examples = [dict(functions=f) for f in ([sp.sin(x), sp.cos(x)], [x, x**2 / 2, x**3 / 4], [x**2 / 2, x + 1], [sp.exp(x), sp.log(x), x])]

    def __init__(self, params):
        self.all = [Function(f) for f in params["functions"]]
        super().__init__({k: v for k, v in params.items() if k != "functions"} | {"function": params["functions"][0]})

    def setup(self, params):
        self.accept(params, "at", "interval", "show")
        self.others = [Stroke(colour, 5) for colour in style.PALETTE[1:len(self.all)]]
        self.words = [Fill(colour) for colour in style.PALETTE[:len(self.all)]]
        self.shaded, self.spots = Fill(style.GOOD, 0.35), Fill(style.HANDLE)
        if self.all[0].expr.is_number or any(f.expr.has(sp.exp, sp.log) for f in self.all) or "interval" in params:
            self.frame(params.get("at", 0.0), params.get("interval"))
        else:
            self.plane.look_at((-6.0, 6.0))
        self.meet = self.crossings(-12.0, 12.0) if "interval" not in params else self.crossings(*params["interval"])
        ends = params.get("interval") or self.enclosed()
        self.show = Choice("show", {"curves": "curves", "crossings": "crossings", "area": "area"}, params.get("show", "crossings"))
        low, high = min(-10.0, ends[0]), max(10.0, ends[1])
        self.start, self.end = Slider("area from", ends[0], low, high, 0.05, short), Slider("area to", ends[1], low, high, 0.05, short)
        self.controls = [self.show, self.start, self.end]
        self.under, self.over = [self.shaded], [*self.others, *self.words, self.spots]
        if self.show.value == "area" and "interval" not in params:
            room = max(1.0, 0.6 * (ends[1] - ends[0]))
            middle = (ends[0] + ends[1]) / 2
            heights = np.concatenate([f(np.linspace(*ends, 60)) for f in self.all[:2]])
            self.plane.look_at((ends[0] - room, ends[1] + room), y_centre=float(np.nanmean(heights)) if np.isfinite(heights).any() else middle)

    def grown(self, request):
        return grown_functions(self, request, [f.expr for f in self.all])

    def enclosed(self) -> tuple[float, float]:
        """Between the two crossings nearest the middle, where there's an area to speak of."""
        at = sorted({round(a, 9) for a, _, pair in self.meet if pair == (0, 1)})
        if len(at) < 2:
            return 0.0, 1.0
        return min(zip(at, at[1:]), key=lambda ends: (round(abs(sum(ends)), 6), -ends[0]))

    def crossings(self, low, high) -> list[tuple]:
        """(x, y, which two functions) wherever two of them meet."""
        xs = np.linspace(low, high, 4801)
        heights = [f(xs) for f in self.all]
        out = []
        for i, j in combinations(range(len(self.all)), 2):
            gap = heights[i] - heights[j]
            with np.errstate(all="ignore"):
                touching = np.flatnonzero(np.abs(gap) < 1e-9)
                changes = np.flatnonzero(gap[:-1] * gap[1:] < 0)
            if len(touching) > 200:
                continue  # the same function twice
            found = [float(xs[k]) for k in touching]
            for k in changes:
                a, b, fa = xs[k], xs[k + 1], gap[k]
                for _ in range(45):
                    m = (a + b) / 2
                    fm = float(self.all[i](m)[0] - self.all[j](m)[0])
                    a, b, fa = (m, b, fm) if fm * fa > 0 else (a, m, fa)
                if abs(fm) < 1e-6 * max(1.0, abs(heights[i][k])):  # otherwise it jumped across
                    found.append(float((a + b) / 2))
            out += [(round(a, 9) + 0.0, float(self.all[i](a)[0]), (i, j)) for a in found]
        return sorted(out)

    def carry_over(self):
        return {"functions": [f.expr for f in self.all], "show": self.show.value}

    def needs_rebuild(self, params):
        return "functions" in params

    def update(self, params):
        self.accept(params, "interval", "show")
        if "show" in params:
            self.show.set(params["show"])
            self.show.draw()
        if "interval" in params:
            if self.show.value == "area":
                self.start.target, self.end.target = params["interval"]
            else:
                super().update({"interval": params["interval"]})

    def knobs(self):
        return [Knob("start of the area", r"\b(?:the )?(?:area )?(?:start|left end|lower limit|from)\b", lambda: self.start.target, lambda v: self.start.set(v), -1e4, 1e4),
                Knob("end of the area", r"\b(?:the )?(?:area )?(?:end|right end|upper limit|to(?! ))\b", lambda: self.end.target, lambda v: self.end.set(v), -1e4, 1e4)]

    def switches(self):
        return [(r"\b(?:just|only) (?:the )?(?:curves|functions|graphs|lines)\b|\b(?:hide|no|without)\b.*\b(?:crossings?|intersections?|area|shading|points)\b", self.choose(self.show, "curves", "just the curves")),
                (r"\b(?:area|region|shade|shading|space)\b(?: between)?(?: (?:them|the curves|the functions|the 2))?", self.choose(self.show, "area", "area between them")),
                (r"\b(?:crossings?|intersections?|intersection points?|where they (?:cross|meet|intersect)|points of intersection)\b", self.choose(self.show, "crossings", "crossings shown"))]

    def redraw(self):
        self.draw_curve()
        plane = self.plane
        xs = self.visible(plane.samples())
        step = 0.05 * (plane.y1 - plane.y0)
        for f, stroke in zip(self.all[1:], self.others):
            stroke.draw(*plane.curve(*f.sampled(xs, step)))
        self.shaded.draw(*(self.between() if self.show.value == "area" else []))
        shown = [(a, b) for a, b, _ in self.meet if plane.shows(a, b)] if self.show.value == "crossings" and self.reveal == 1 else []
        self.spots.draw(*(circle(plane.to_screen(a, b)[0], 0.085) for a, b in shown))
        self.label()

    def between(self):
        a, b = sorted((self.start.value, self.end.value))
        if b - a < 1e-9:
            return []
        xs = np.unique(np.r_[np.linspace(a, b, 300), [m for m, _, pair in self.meet if pair == (0, 1) and a < m < b]])
        f, g = self.all[0](xs), self.all[1](xs)
        same = np.flatnonzero((np.abs(f - g) < 1e-9) | ~np.isfinite(f - g))
        out = []
        for run in np.split(np.arange(len(xs)), same):
            run = np.append(run, run[-1] + 1) if len(run) and run[-1] + 1 < len(xs) else run
            run = run[np.isfinite(f[run]) & np.isfinite(g[run])] if len(run) else run
            if len(run) > 1:
                out += self.plane.polygon(np.concatenate([np.column_stack([xs[run], f[run]]), np.column_stack([xs[run], g[run]])[::-1]]))
        return out

    def area(self) -> float:
        a, b = sorted((self.start.target, self.end.target))
        xs = np.linspace(a, b, 4001)
        return float(np.trapezoid(np.abs(self.all[0](xs) - self.all[1](xs)), xs))

    def label(self):
        """Each function's name beside its curve, clear of the other names."""
        plane, taken = self.plane, []
        for k, (f, words) in enumerate(zip(self.all, self.words)):
            best = None
            for at in np.linspace(plane.x1 - 0.07 * (plane.x1 - plane.x0), plane.x0 + 0.1 * (plane.x1 - plane.x0), 30):
                height = float(f(at)[0])
                if not np.isfinite(height) or not plane.shows(at, height):
                    continue
                spot = plane.to_screen(at, height)[0] + [-0.12, 0.16]
                if spot[1] > plane.top - 0.25:
                    continue
                room = min((np.hypot(*(spot - other)) for other in taken), default=9.0)
                if best is None or room > best[0] + 0.3:
                    best = (room, spot)
                if room > 0.9:
                    break
            words.draw(*([text(f"${NAMES[k]}$", best[1], 0.3, "right")] if best and self.reveal == 1 else []))
            if best:
                taken.append(best[1])

    def formulas(self):
        first = f"f(x) = {latex(self.all[0].expr)}"
        return first, f"g(x) = {latex(self.all[1].expr)}" if len(self.all) > 1 else ""

    def probe_values(self, at):
        return [(f"{NAMES[k]}(x)", float(f(at)[0])) for k, f in enumerate(self.all)]

    def readout(self):
        lines = [f"${NAMES[k]}(x) = {latex(f.expr)}$" for k, f in enumerate(self.all) if k > 1]
        if self.show.value == "area":
            size = self.area()
            lines.append(f"area between $f$ and $g$ = {short(size, 5)}" if np.isfinite(size) else "no area there")
        elif self.show.value == "crossings":
            plane = self.plane
            spots: dict = {}
            for a, b, pair in self.meet:
                if plane.x0 <= a <= plane.x1:
                    spots.setdefault((round(a, 6), round(b, 6)), set()).update(pair)
            shown = list(spots.items())
            room = max(1, 7 - len(lines))
            lines += [f"${' = '.join(NAMES[i] for i in sorted(who))}$ at ({short(a)}, {short(b)})" for (a, b), who in shown[:room]]
            lines += [f"and {len(shown) - room} more crossings"] if len(shown) > room else [] if shown else ["they don't cross here"]
        return [*lines, "", *self.probe_lines()]


def grown_functions(visual, request, shown):
    """More or fewer functions on the same axes; or equations beside them."""
    s = re.sub(r"^\W*and (?=\S)(?!add|then|now)", "add ", request.strip(), flags=re.I)
    change = read_change(s, r"(?:functions?|curves?|graphs?|plots?|equations?)")
    if change is None:
        return None
    kept = {"show": visual.show.value} if visual.kind == "several" else {}

    def of(functions, note):
        return ({"kind": "several", "functions": functions} | kept if len(functions) > 1 else {"kind": "plot", "function": functions[0]}), note
    if change.verb == "remove":
        i = change.nth
        if change.rest:
            i = colour_index(change.rest, len(shown))
            if i is None and change.rest in NAMES[:len(shown)]:
                i = NAMES.index(change.rest)
            if i is None and (gone := read_function(change.rest)) is not None:
                i = next((k for k, f in enumerate(shown) if f == gone or sp.simplify(f - gone) == 0), None)
                if i is None:
                    raise RequestError("That function isn't on the graph.")
            if i is None:
                return None
        elif not change.named:
            return None
        return of(keep_all_but(shown, i, 1, "functions"), "one removed")
    many = change.many - len(shown) if change.verb == "count" else change.many
    if change.verb == "count" and not 1 <= change.many <= MOST_CURVES:
        raise RequestError(f"I can plot up to {MOST_CURVES} functions together.")
    if many < 0:
        return of(shown[:many], f"{change.many} functions")
    if change.rest:
        one = read_function(change.rest)
        if one is not None and s != request.strip():  # "and x^2"
            room_for(len(shown), 1, MOST_CURVES, "functions")
            return of([*shown, one], "added")
        new = None if one is not None else read_relations(change.rest)
        if new is None:
            return None  # other functions are read as they always were
        rules = [*((y - f, "=", 0.0) for f in shown), *new]
        room_for(len(shown), len(new), 6, "equations")
        return {"kind": "implicit", "relations": rules}, "equation added"
    if not change.named:
        return None
    room_for(len(shown), many, MOST_CURVES, "functions")
    spare = [f for f in map(read_function, FUNCTIONS) if f not in shown]
    return of([*shown, *spare[:many]], "added " + ", ".join(map(str, spare[:many])))


def another_curve(visual, request, nouns, read, spare, settings):
    """The same for curves traced by a point: the first moves, and the others are drawn beside it."""
    change = read_change(request, nouns)
    if change is None or change.verb == "count" and not 1 <= change.many <= 5:
        return None
    others = list(visual.others)
    if change.verb == "remove":
        if change.rest or not change.named:
            return None
        whole = keep_all_but([None, *others], change.nth, 1, "curves")
        others = whole if whole[0] is not None else whole[1:]
        first = {settings: others.pop(0)} if whole[0] is not None else {}
        return visual.carry_over() | ({"name": visual.plain_title, "span": None} if first else {}) | first | {"others": others}, "one removed"
    if change.rest:
        new = read(change.rest)
        if new is None:
            return None
        new = [new]
    elif not change.named:
        return None
    else:
        many = change.many - len(others) - 1 if change.verb == "count" else change.many
        new = [one for one in spare if one not in others][:many] if many > 0 else []
        others = others[:change.many - 1] if change.verb == "count" else others
    room_for(len(others) + 1, len(new), 5, "curves")
    return visual.carry_over() | {"others": [*others, *new]}, f"{len(others) + len(new) + 1} curves"


class Pieces(Plot):
    """A function with different rules in different places."""
    kind = "piecewise"
    title = "Piecewise function"
    examples = [dict(function=sp.Piecewise((x**2, x < 1), (3 - x, True), evaluate=False)), dict(function=sp.Piecewise((-x, x < 0), (x, True), evaluate=False)),
                dict(function=sp.Piecewise((x + 2, x < -1), (x**2, x < 2), (1, True), evaluate=False)), dict(function=sp.Piecewise((-1, x < 0), (1, True), evaluate=False))]

    def setup(self, params):
        super().setup(params)
        self.full, self.rim = Fill(style.MAIN), Stroke(style.MAIN, 3)
        self.over = [self.full, self.rim]
        rows = self.f.expr.args if isinstance(self.f.expr, sp.Piecewise) else []
        self.breaks = sorted({float(b) for _, condition in rows for one in condition.atoms(sp.core.relational.Relational)
                              for b in (one.lhs, one.rhs) if b.is_number})
        self.rows = rows

    def ends(self, at) -> tuple[float, float, float]:
        """Just left of a break, exactly on it, and just right."""
        e = 1e-7 * max(1.0, abs(at))
        exact = np.asarray(self.f._real(np.array([at])), float)[0]
        return float(self.f._real(np.array([at - e]))[0]), float(exact), float(self.f._real(np.array([at + e]))[0])

    def redraw(self):
        self.draw_curve()
        full, open_ = [], []
        for at in self.breaks if self.reveal == 1 else []:
            left, exact, right = self.ends(at)
            if np.isclose(left, right, atol=1e-5) and np.isclose(left, exact, atol=1e-5):
                continue
            for height in {round(h, 5) for h in (left, exact, right) if np.isfinite(h)}:
                if self.plane.shows(at, height):
                    (full if np.isclose(height, exact, atol=1e-4) else open_).append(circle(self.plane.to_screen(at, height)[0], 0.09))
        self.full.draw(*full)
        self.rim.draw(*open_)

    def formulas(self):
        return f"f(x) = {latex(self.f.expr)}", ""

    def readout(self):
        lines = []
        for at in self.breaks:
            left, exact, right = self.ends(at)
            smooth = np.isclose(left, right, atol=1e-5) and np.isclose(left, exact, atol=1e-5)
            lines.append(f"{'joined up' if smooth else 'jumps' if np.isfinite(left + right) and not np.isclose(left, right, atol=1e-5) else 'a gap'} at $x$ = {short(at)}")
        return [*lines, "", *self.probe_lines()]


class Curve(Graph):
    """A curve traced by a point whose x and y both depend on t."""
    kind = "parametric"
    title = "Parametric curve"
    subjects = {"path"}
    keeps = ("path", "span", "name", "others")
    letter = "t"
    plain_title = "Parametric curve"
    examples = [dict(path=(3 * sp.sin(3 * t), 2 * sp.sin(2 * t)), name="Lissajous curve"), dict(path=(t - sp.sin(t), 1 - sp.cos(t)), span=(0.0, 4 * np.pi), name="Cycloid"),
                dict(path=(3 * sp.cos(t), 2 * sp.sin(t))), dict(path=(t**2 - 2, t**3 / 2 - 3 * t / 2), span=(-2.3, 2.3)), dict(path=(t * sp.cos(t) / 4, t * sp.sin(t) / 4), span=(0.0, 6 * np.pi))]

    def expressions(self, params) -> tuple:
        return params["path"]

    def grown(self, request):
        def read(text):
            found = parsed(f"parametric {text}")
            return found.params.get("path") if found and found.kind == "parametric" else None
        spare = [(2 * sp.cos(t), 2 * sp.sin(t)), (3 * sp.cos(t), sp.sin(t)), (t / 2, sp.sin(t)), (sp.cos(t), 3 * sp.sin(t))]
        return another_curve(self, request, r"(?:parametric |polar )?(?:curves?|graphs?|paths?|equations?|functions?)", read, spare, "path")

    def beside(self, other) -> tuple:
        """Points along one of the other curves."""
        fx, fy = Many(other[0], t), Many(other[1], t)
        ts = np.linspace(*self.span_for({}, fx, fy), 2001)
        return fx(ts), fy(ts)

    def span_for(self, params, fx=None, fy=None):
        """How far t has to go to draw it all."""
        fx, fy = fx or self.x, fy or self.y
        if not (fx.expr.has(sp.sin, sp.cos) or fy.expr.has(sp.sin, sp.cos)):
            return -3.0, 3.0
        at = np.array([0.3, 1.1, 2.7])
        for turns in range(1, 13):
            later = at + 2 * np.pi * turns
            if np.allclose(fx(at), fx(later), equal_nan=True) and np.allclose(fy(at), fy(later), equal_nan=True):
                return 0.0, 2 * np.pi * turns
        return 0.0, 6 * np.pi

    def setup(self, params):
        self.accept(params, *self.keeps, "interval", "radius")
        px, py = self.expressions(params)
        self.x, self.y = Many(px, t), Many(py, t)
        span = params.get("interval") or params.get("span") or self.span_for(params)
        self.asked["span"] = span
        self.title = params.get("name", self.title)
        self.ts = np.linspace(*span, 3001)
        self.xs, self.ys = self.x(self.ts), self.y(self.ts)
        if not np.isfinite(self.xs + self.ys).any():
            raise RequestError("That curve isn't defined anywhere in that range.")
        self.dx, self.dy = self.x.slope(t), self.y.slope(t)
        self.others = list(params.get("others") or [])
        self.rest = [self.beside(other) for other in self.others]
        fit(self.plane, np.concatenate([np.column_stack(both) for both in [(self.xs, self.ys), *self.rest]]))
        self.t = Runner(f"${self.letter}$", *map(float, span))
        self.motion = Choice("motion", {"play": True, "pause": False}, True)
        self.arrow = Choice("velocity", {"off": False, "on": True}, False)
        self.controls = [self.t, self.motion, self.arrow]
        self.whole, self.traced = Stroke(style.MAIN, 4, 0.45), Stroke(style.MAIN, 5)
        self.helper = Stroke(style.ACCENT, 2.5)
        self.velocity, self.dot = Fill(style.GOOD), Fill(style.HANDLE)
        self.beside_drawn = None
        self.besides = [Stroke(colour, 4) for colour in OTHERS[:len(self.others)]]
        self.over = [*self.besides, self.whole, self.traced, self.helper, self.velocity, self.dot]

    def step(self, dt):
        self.t.running = self.motion.value and self.reveal == 1
        super().step(dt)

    def spot(self, at):
        return float(self.x(at)), float(self.y(at))

    def redraw(self):
        plane, at = self.plane, self.t.value
        jump = 4.0
        n = max(2, int(len(self.ts) * self.reveal))
        self.whole.draw(*plane.path(self.xs[:n], self.ys[:n], jump))
        view = plane.remember(), self.reveal
        for stroke, (xs, ys) in zip(self.besides, self.rest) if view != self.beside_drawn else ():
            m = max(2, int(len(xs) * self.reveal))
            stroke.draw(*plane.path(xs[:m], ys[:m], jump))
        self.beside_drawn = view
        so_far = self.ts <= at
        self.traced.draw(*plane.path(np.r_[self.xs[so_far], self.x(at)], np.r_[self.ys[so_far], self.y(at)], jump))
        here = self.spot(at)
        seen = np.isfinite(here).all() and plane.shows(*here)
        self.dot.draw(*([circle(plane.to_screen(*here)[0], 0.11)] if seen else []))
        push = np.array([float(self.dx(at)), float(self.dy(at))])
        self.velocity.draw(*(plane.arrow(here, here + push) if self.arrow.value and seen and np.isfinite(push).all() else []))
        self.draw_helper(at, here, seen)

    def draw_helper(self, at, here, seen):
        self.helper.draw()

    def formulas(self):
        return f"x = {latex(self.x.expr)}", f"y = {latex(self.y.expr)}"

    def readout(self):
        at = self.t.target
        here, push = self.spot(at), np.hypot(float(self.dx(at)), float(self.dy(at)))
        lines = [f"at ({short(here[0], 3)}, {short(here[1], 3)})" if np.isfinite(here).all() else "undefined here"]
        if self.arrow.value and np.isfinite(push):
            lines.append(f"speed = {short(push, 3)}")
        length = np.nansum(np.where(np.hypot(np.diff(self.xs), np.diff(self.ys)) < 5, np.hypot(np.diff(self.xs), np.diff(self.ys)), np.nan))
        return [*lines, f"whole length = {short(length, 4)}", *self.named_others()]

    def named_others(self):
        return [f"{name}: $({latex(a)},\\ {latex(b)})$" for name, (a, b) in zip(OTHER_COLOURS, self.others)]

    def knobs(self):
        def put(value):
            self.motion.set(False)
            self.motion.draw()
            self.t.running, self.t.target = False, float(np.clip(value, self.t.low, self.t.high))
        words = r"\b(?:the )?(?:t|time|parameter|dot|point)\b" if self.letter == "t" else r"\b(?:the )?(?:theta|angle|t|dot|point)\b"
        return [Knob("theta" if self.letter != "t" else "t", words, lambda: self.t.target, put, self.t.low, self.t.high, nudge=(self.t.high - self.t.low) / 12)]

    def switches(self):
        return [(r"\b(?:pause|stop|freeze|hold)\b(?: (?:the )?(?:motion|moving|animation|dot|point|it|there))?", self.choose(self.motion, False, "paused")),
                (r"\b(?:play|resume|start|go|animate|trace)\b(?: (?:the )?(?:motion|moving|animation|dot|point|curve|it|again))*", self.choose(self.motion, True, "playing")),
                (r"\b(?:hide|no|without|remove)\b.*\b(?:velocity|speed|arrow)\b(?: (?:vector|arrow))?", self.choose(self.arrow, False, "velocity hidden")),
                (r"\b(?:velocity|speed|direction)(?: (?:vector|arrow))?\b", self.choose(self.arrow, True, "velocity shown"))]


class Polar(Curve):
    """The distance from the middle depends on the angle."""
    kind = "polar"
    title = "Polar graph"
    subjects = {"radius"}
    keeps = ("radius", "span", "name", "others")
    letter = r"\theta"
    plain_title = "Polar graph"
    examples = [dict(radius=2 - 2 * sp.cos(theta), name="Cardioid"), dict(radius=3 * sp.cos(5 * theta), name="Rose with 5 petals"), dict(radius=theta / 4, span=(0.0, 6 * np.pi), name="Archimedean spiral"),
                dict(radius=1 + 2 * sp.cos(theta), name="Limaçon"), dict(radius=3 * sp.cos(4 * theta), name="Rose with 8 petals")]

    def expressions(self, params):
        self.radius = sp.sympify(params["radius"])
        r = self.radius.subs(theta, t)
        return r * sp.cos(t), r * sp.sin(t)

    def setup(self, params):
        self.plane = PolarPlane()
        super().setup(params)
        self.r = Many(self.radius, theta)

    def grown(self, request):
        def read(text):
            found = parsed(f"polar {text if '=' in text or not re.search(r'[0-9(]', text) else f'r = {text}'}")
            return found.params.get("radius") if found and found.kind == "polar" else None
        spare = [sp.Integer(2), 2 * sp.sin(theta), 3 * sp.cos(2 * theta), 1 + sp.sin(theta)]
        return another_curve(self, request, r"(?:parametric |polar )?(?:curves?|graphs?|equations?|functions?)", read, spare, "radius")

    def beside(self, other):
        r = sp.sympify(other).subs(theta, t)
        fx, fy = Many(r * sp.cos(t), t), Many(r * sp.sin(t), t)
        ts = np.linspace(0, 6 * np.pi, 3001) if r.free_symbols and not r.has(sp.sin, sp.cos, sp.tan) else np.linspace(*Curve.span_for(self, {}, fx, fy), 2001)
        return fx(ts), fy(ts)

    def named_others(self):
        return [f"{name}: $r = {latex(sp.sympify(r))}$" for name, r in zip(OTHER_COLOURS, self.others)]

    def span_for(self, params, fx=None, fy=None):
        if not self.radius.has(sp.sin, sp.cos, sp.tan) and self.radius.free_symbols:
            return 0.0, 6 * np.pi
        return super().span_for(params, fx, fy)

    def draw_helper(self, at, here, seen):
        self.helper.draw(*(self.plane.line((0, 0), here) if np.isfinite(here).all() else []))

    def formulas(self):
        return rf"r = {latex(self.radius)}", ""

    def readout(self):
        at = self.t.target
        r = float(self.r(at))
        return [f"$r$ = {short(r, 3)} at {np.degrees(at):.0f}°" if np.isfinite(r) else "no point at this angle", *super().readout()]
