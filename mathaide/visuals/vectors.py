from __future__ import annotations

import numpy as np

from mathaide import style
from mathaide.analysis import number
from mathaide.edits import Part
from mathaide.pieces import Choice, EasedPoint, Fill, Slider, Stroke, text
from mathaide.request import RequestError
from mathaide.visuals.base import Editable, TipHandle, Visual

ORIGIN = np.zeros(2)


class Vectors(Editable, Visual):
    """One or two draggable vectors: combining them, or their dot product."""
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
        self.tips = [EasedPoint(v) for v in given]
        self.eased = list(self.tips)
        self.pair = len(self.tips) == 2
        self.mode = Choice("show", self.modes, params.get("operation", "combine"))
        self.scales = [Slider("scale $a$", 1, -3, 3, 0.1), Slider("scale $b$", 1, -3, 3, 0.1)]
        self.controls = [self.mode, *self.scales] if self.pair else [self.scales[0]]
        self.handles = [self.handle_type(self, tip) for tip in self.tips]

        self.remember_start()

    handle_type = TipHandle
    colours = {"blue": "u", "yellow": "v"}

    def parts(self):
        parts = {name: Part(name, lambda t=t: t.target, t.set) for name, t in zip("uv", self.tips)}
        for letter, slider in zip("ab" if self.pair else "a", self.scales):
            def move(value, slider=slider, letter=letter):
                if not slider.low <= value[0] <= slider.high:
                    raise RequestError(f"The scale {letter} goes from {slider.low:g} to {slider.high:g}.")
                slider.set(value[0])
            parts[f"scale {letter}"] = Part(f"scale {letter}", lambda slider=slider: np.array([slider.target]), move)
        return parts

    def check(self, vectors):
        if any(len(v) != self.dims for v in vectors):
            raise RequestError("Vectors shown together need the same number of entries, two or three.")

    def setup(self, params):
        self.load(params)
        self.shape = Fill(style.GOOD, 0.12)
        self.helpers = Stroke(style.MUTED, 2)
        self.ghosts = [Fill(style.MAIN, 0.45), Fill(style.ACCENT, 0.45)]
        self.arrows = [Fill(style.MAIN), Fill(style.ACCENT)]
        self.result = Fill(style.GOOD)
        self.names = Fill(style.INK)
        self.over = [self.shape, self.helpers, *self.ghosts, *self.arrows, self.result, self.names,
                     *(h.dot for h in self.handles)]
        self.fit()

    def fit(self):
        points = [t.target for t in self.tips]
        if self.pair:
            points.append(points[0] + points[1])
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

    def grab(self, point):
        return next((h for h in self.handles if h.hit(point)), None)


def column(v) -> list[list[str]]:
    return [[number(c + 0.0)] for c in np.round(v, 6)]
