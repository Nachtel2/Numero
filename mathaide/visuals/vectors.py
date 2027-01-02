from __future__ import annotations

import numpy as np

from mathaide import style
from mathaide.analysis import number
from mathaide.edits import Part
from mathaide.growing import keep_all_but, numbers_in, read_change, room_for
from mathaide.pieces import Choice, EasedPoint, Fill, Slider, Stroke, text
from mathaide.linked import Variable, coordinates, degrees
from mathaide.request import RequestError
from mathaide.visuals.base import Editable, TipHandle, Visual

ORIGIN = np.zeros(2)
LETTERS, SCALES = "uvwp", "abcd"
COLOURS = (style.MAIN, style.ACCENT, style.THIRD, "#F4A9C0")
MOST = len(LETTERS)


class Vectors(Editable, Visual):
    """One to four draggable vectors: combining them, or the dot product of two."""
    kind = "vector"
    title = "Vectors"
    subjects = {"vectors"}
    examples = [dict(vectors=v) for v in (
        [(3.0, 1.0), (1.0, 2.0)], [(2.0, -1.0), (1.0, 3.0)], [(4.0, 1.0), (-2.0, 2.0)])]

    dims = 2
    modes = {"combine": "combine", "dot product": "dot"}
    partner = (1.0, 2.0)  # joins a single vector when an operation needs two

    def load(self, params):
        self.accept(params, "vectors", "operation", "size")
        given = params["vectors"]
        self.check(given)
        if len(given) == 1 and params.get("operation"):
            given = [*given, self.partner]
        if len(given) > 2 and params.get("operation", "combine") != "combine":
            given = given[:2]  # products are of two
        self.tips = [EasedPoint(v) for v in given]
        self.eased = list(self.tips)
        self.pair, self.many = len(self.tips) == 2, len(self.tips) > 2
        self.mode = Choice("show", self.modes, params.get("operation", "combine"))
        self.scales = [Slider(f"scale ${letter}$", 1, -3, 3, 0.1) for letter in SCALES[:max(2, len(self.tips))]]
        self.controls = [self.mode, *self.scales] if self.pair else self.scales if self.many else [self.scales[0]]
        self.handles = [self.handle_type(self, tip) for tip in self.tips]

        self.remember_start()

    handle_type = TipHandle
    colours = {"blue": "u", "yellow": "v", "purple": "w", "pink": "p"}

    def grown(self, request):
        change = read_change(request, r"(?:vectors?|arrows?)")
        if change is None:
            return None
        now, i = [tuple(map(float, t.target)) for t in self.tips], change.nth
        numbers = numbers_in(change.rest)
        if change.verb == "remove":
            if change.rest:
                if change.rest in LETTERS[:len(now)]:
                    i = LETTERS.index(change.rest)
                elif change.rest in self.colours:
                    i = LETTERS.index(self.colours[change.rest])
                elif not numbers or (i := next((k for k, v in enumerate(now) if np.allclose(v, numbers)), None) if len(numbers) == self.dims else None) is None:
                    return None
            elif not change.named:
                return None
            now = keep_all_but(now, i, 1, "vectors")
        else:
            many = change.many - len(now) if change.verb == "count" else change.many
            if change.rest:
                if not numbers or "(" not in change.rest and not change.named and len(numbers) != self.dims:
                    return None
                if len(numbers) % self.dims:
                    raise RequestError(f"These vectors have {self.dims} numbers each. Try: add ({', '.join('123'[:self.dims])})")
                new = [tuple(numbers[k:k + self.dims]) for k in range(0, len(numbers), self.dims)]
            elif not change.named:
                return None
            elif many < 0 and change.many > 0:
                now, new = now[:change.many], []
            else:
                new = [v for v in self.spare if not any(np.linalg.norm(np.cross([*v, 0][:3], [*w, 0][:3])) < 1e-6 for w in now)][:many]
            room_for(len(now), max(len(new), many), MOST, "vectors")
            now += new
        return {"vectors": now} | ({"operation": self.mode.value} if self.pair and len(now) == 2 else {}), f"{len(now)} vector{'s' * (len(now) != 1)}"

    spare = [(-2.0, 1.0), (1.0, -2.0), (1.0, 2.0), (3.0, 1.0), (-1.0, -2.0), (2.0, 3.0)]

    def parts(self):
        parts = {name: Part(name, lambda t=t: t.target, t.set) for name, t in zip(LETTERS, self.tips)}
        for letter, slider in zip(SCALES[:len(self.tips)], self.scales):
            def move(value, slider=slider, letter=letter):
                if not slider.low <= value[0] <= slider.high:
                    raise RequestError(f"The scale {letter} goes from {slider.low:g} to {slider.high:g}.")
                slider.set(value[0])
            parts[f"scale {letter}"] = Part(f"scale {letter}", lambda slider=slider: np.array([slider.target]), move)
        return parts

    def variables(self):
        if not self.tips:
            return []
        names = LETTERS[:len(self.tips)]
        out = [v for name, tip in zip(names, self.tips) for v in coordinates(tip, [f"${name}_{axis}$" for axis in "xyz"[:self.dims]], across=self.dims)]

        def stretch(tip):
            def run(length):
                now = tip.target
                if not np.linalg.norm(now):
                    now[0] = 1.0
                tip.set(now * length / np.linalg.norm(now))
            return run
        if len(self.tips) <= 2:
            out += [Variable(f"length $|{name}|$", lambda t=tip: float(np.linalg.norm(t.target)), stretch(tip), signed=False) for name, tip in zip(names, self.tips)]
        if self.pair:
            out.append(Variable("angle between", self.angle, self.open_to, 0.0, 180.0, 1.0, 1, show=degrees))
        return out

    def angle(self) -> float:
        u, v = (t.target for t in self.tips)
        size = np.linalg.norm(u) * np.linalg.norm(v)
        return float(np.degrees(np.arccos(np.clip(u @ v / size, -1, 1)))) if size else 0.0

    def open_to(self, wanted):
        """Turn v, in the plane the two are in, until it's this far from u."""
        u, v = (t.target for t in self.tips)
        if not np.linalg.norm(u) or not np.linalg.norm(v):
            raise RequestError("A zero vector has no direction to turn.")
        along = u / np.linalg.norm(u)
        aside = v - (v @ along) * along
        if np.linalg.norm(aside) < 1e-3 * np.linalg.norm(v):  # in line, so any way round will do: keep to the last
            aside = self.last_aside if self.last_aside is not None else np.array([-along[1], along[0], *[0.0] * (self.dims - 2)])
            aside = aside - (aside @ along) * along
            if np.linalg.norm(aside) < 1e-6:
                aside = np.eye(self.dims)[int(np.argmin(np.abs(along)))]
                aside = aside - (aside @ along) * along
        aside = self.last_aside = aside / np.linalg.norm(aside)
        t = np.radians(wanted)
        self.tips[1].set(np.linalg.norm(v) * (np.cos(t) * along + np.sin(t) * aside))

    last_aside = None

    def check(self, vectors):
        if any(len(v) != self.dims for v in vectors):
            raise RequestError("Vectors shown together need the same number of entries, two or three.")

    def setup(self, params):
        self.load(params)
        self.shape = Fill(style.GOOD, 0.12)
        self.helpers = Stroke(style.MUTED, 2)
        self.ghosts = [Fill(colour, 0.45) for colour in COLOURS[:max(2, len(self.tips))]]
        self.arrows = [Fill(colour) for colour in COLOURS[:max(2, len(self.tips))]]
        self.result = Fill(style.GOOD)
        self.names = Fill(style.INK)
        self.over = [self.shape, self.helpers, *self.ghosts, *self.arrows, self.result, self.names,
                     *(h.dot for h in self.handles)]
        self.fit()

    def fit(self):
        points = [t.target for t in self.tips]
        if len(points) > 1:
            points += list(np.cumsum(points, axis=0))
        half = max(5.0, 1.25 * max(max(abs(p[0]), abs(p[1]) * 1.9) for p in points))
        self.plane.look_at((-half, half))

    def update(self, params):
        self.accept(params, "vectors", "operation", "size")
        if "operation" in params and self.pair:
            self.mode.set(params["operation"])
            self.mode.draw()
        if "vectors" in params:
            self.check(params["vectors"])
            for tip, value in zip(self.tips, params["vectors"]):
                tip.set(value)
            self.fit()

    def needs_rebuild(self, params):
        given = params.get("vectors", [t.target for t in self.tips])
        return len(given) != len(self.tips) or len(given[0]) != self.dims or ("operation" in params and not self.pair)

    def carry_over(self):
        return {"vectors": [tuple(t.target) for t in self.tips]}

    def hide_scales(self, hidden):
        for slider in self.scales:
            if slider.hidden != hidden:
                slider.hidden = hidden
                slider.draw()

    def redraw(self):
        if self.many:
            self.draw_many()
            return
        plane, grow = self.plane, self.reveal
        for piece in (self.shape, self.helpers, self.result, *self.ghosts):
            piece.draw()
        u = self.tips[0].value
        v = self.tips[1].value if self.pair else None
        a, b = self.scales[0].value, self.scales[1].value
        names = []
        dotting = self.pair and self.mode.value == "dot"
        self.hide_scales(dotting)
        for arrow, tip, name in zip(self.arrows, (u, v), "uv"):
            if tip is not None:
                arrow.draw(*plane.arrow(ORIGIN, tip * grow))
                names += self._name(rf"\mathbf{{{name}}}", tip)
        if dotting:
            along = u @ v / max(u @ u, 1e-12) * u
            self.helpers.draw(*plane.line(v, along), *plane.line(-20 * u, 20 * u))
            self.result.draw(*plane.arrow(ORIGIN, along * grow))
        elif self.pair:
            total = a * u + b * v
            self.ghosts[0].draw(*(plane.arrow(ORIGIN, a * u * grow) if abs(a - 1) > 1e-3 else []))
            self.ghosts[1].draw(*plane.arrow(a * u * grow, total * grow))
            self.shape.draw(*plane.polygon([ORIGIN, a * u, total, b * v]))
            self.result.draw(*plane.arrow(ORIGIN, total * grow))
            names += self._name(r"a\mathbf{u} + b\mathbf{v}", total)
        else:
            self.helpers.draw(*plane.line(ORIGIN, (u[0], 0)), *plane.line((u[0], 0), u))
            if abs(a - 1) > 1e-3:
                self.result.draw(*plane.arrow(ORIGIN, a * u * grow))
                names += self._name(r"a\mathbf{u}", a * u)
        self.names.draw(*names)
        for handle, tip in zip(self.handles, self.tips):
            handle.draw(tip.value)

    def total(self, now=True) -> np.ndarray:
        """Each vector scaled, and all of them added up."""
        return sum((s.value if now else s.target) * (t.value if now else t.target) for s, t in zip(self.scales, self.tips))

    def draw_many(self):
        """Three or more: each from the middle, then tip to tail to where they end up."""
        plane, grow, names, at = self.plane, self.reveal, [], ORIGIN
        for arrow, ghost, handle, tip, scale, letter in zip(self.arrows, self.ghosts, self.handles, self.tips, self.scales, LETTERS):
            v = tip.value
            arrow.draw(*plane.arrow(ORIGIN, v * grow))
            step = scale.value * v * grow
            ghost.draw(*(plane.arrow(at, at + step) if np.hypot(*at) > 1e-6 or abs(scale.value - 1) > 1e-3 else []))
            at = at + step
            handle.draw(v)
            names += self._name(rf"\mathbf{{{letter}}}", v)
        self.result.draw(*plane.arrow(ORIGIN, at))
        self.names.draw(*names, *self._name(r"\mathrm{sum}", at))

    def sum_formula(self) -> tuple[list, list]:
        given = []
        for letter, tip in zip(LETTERS, self.tips):
            given += [rf"{chr(92) + ' ' if given else ''}\mathbf{{{letter}}} =", column(tip.target)]
        terms = " + ".join(rf"{number(s.target)}\,\mathbf{{{letter}}}" for s, letter in zip(self.scales, LETTERS))
        return given, [f"{terms} =".replace("+ -", "- "), column(self.total(False))]

    def _name(self, latex, tip):
        if not self.plane.shows(*tip):
            return []
        spot = self.plane.to_screen(*tip)[0]
        away = tip / max(np.hypot(*tip), 1e-9)
        align = "left" if away[0] >= 0 else "right"
        spot = spot + 0.2 * away + [0, -0.08]
        return [text(f"${latex}$", spot, 0.27, align)] if self.plane.contains(spot) else []

    def formulas(self):
        u = self.tips[0].target
        a, b = self.scales[0].target, self.scales[1].target
        if self.many:
            return self.sum_formula()
        if not self.pair:
            built = [r"|\mathbf{u}| = " + number(np.linalg.norm(u), 4)]
            if a != 1:
                built += [rf"\quad {number(a)}\,\mathbf{{u}} =", column(a * u)]
            return [r"\mathbf{u} =", column(u)], built
        v = self.tips[1].target
        given = [r"\mathbf{u} =", column(u), r"\ \mathbf{v} =", column(v)]
        if self.mode.value == "dot":
            sums = " + ".join(f"({number(p)})({number(q)})" for p, q in zip(u, v))
            return given, [rf"\mathbf{{u}} \cdot \mathbf{{v}} = {sums} = {number(u @ v, 4)}"]
        return given, [rf"{number(a)}\,\mathbf{{u}} + {number(b)}\,\mathbf{{v}} =", column(a * u + b * v)]

    def readout(self):
        u = self.tips[0].target
        if self.many:
            return self.span()
        if not self.pair:
            return [f"direction = {number(np.degrees(np.arctan2(u[1], u[0])))}°"]
        v = self.tips[1].target
        lengths = np.linalg.norm(u), np.linalg.norm(v)
        lines = [rf"$|\mathbf{{u}}|$ = {number(lengths[0])},  $|\mathbf{{v}}|$ = {number(lengths[1])}"]
        if min(lengths) > 0:
            angle = np.degrees(np.arccos(np.clip(u @ v / lengths[0] / lengths[1], -1, 1)))
            lines.append(f"angle between = {number(angle)}°")
        if self.mode.value == "dot":
            lines.append(r"green: $\mathbf{v}$ projected on $\mathbf{u}$")
        elif np.linalg.matrix_rank([u, v], tol=1e-9) < 2:
            lines.append("in line: they only span a line")
        else:
            lines.append("together they span " + ("the plane" if self.dims == 2 else "a plane"))
        return lines

    def span(self) -> list[str]:
        """What three or more of them reach between them."""
        tips = [t.target for t in self.tips]
        rank = np.linalg.matrix_rank(tips, tol=1e-9)
        lines = ["green: all of them, tip to tail", "together they span " + ("nothing", "a line", "the plane" if self.dims == 2 else "a plane", "all of space")[rank]]
        return [*lines, "one more than needed: dependent" if rank == len(tips) - 1 else f"{len(tips) - rank} more than needed: dependent"] if rank < len(tips) else [*lines, "independent: none is wasted"]

    def grab(self, point):
        return next((h for h in self.handles if h.hit(point)), None)


def column(v) -> list[list[str]]:
    return [[number(c + 0.0)] for c in np.round(v, 6)]
