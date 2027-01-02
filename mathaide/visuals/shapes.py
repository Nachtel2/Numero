"""Flat shapes on the grid and solids in space, with sizes to play with."""
from __future__ import annotations

import re

import numpy as np

from mathaide import manim, style
from mathaide.knobs import Knob
from mathaide.linked import Variable, degrees
from mathaide.pieces import Eased, EasedPoint, Fill, Slider, Stroke, circle, corners, surround, text
from mathaide.request import RequestError
from mathaide.shapes import AMOUNT, BIGGEST, LISTED, MEASURE, MOST_SIDES, NAMES, SHAPES, ShapeError, values
from mathaide.visuals.base import Adjustable, Visual
from mathaide.visuals.spaces import Solid, View

SHAPE_WORDS = "|".join(pattern.replace("?P<pn>", "?:").replace("?P<rn>", "?:").replace("?P<gon>", "?:") for _, pattern in NAMES)
BIGGER, SMALLER = r"\b(?:bigger|larger)\b", r"\b(?:smaller|tinier)\b"
EXAMPLES = [
    dict(shape="triangle"), dict(shape="circle"), dict(shape="rectangle"), dict(shape="cube"), dict(shape="sphere"), dict(shape="cylinder"),
    dict(shape="triangle", sort="right"), dict(shape="cone"), dict(shape="square"), dict(shape="pyramid"), dict(shape="polygon", n=6),
    dict(shape="box"), dict(shape="ellipse"), dict(shape="prism"), dict(shape="parallelogram"), dict(shape="torus"), dict(shape="trapezoid"),
    dict(shape="tetrahedron"), dict(shape="rhombus"), dict(shape="triangle", sort="equilateral"), dict(shape="triangle", sort="isosceles"),
    dict(shape="triangle", sort="obtuse"), dict(shape="circle", given=[3.0]), dict(shape="rectangle", given=[3.0, 4.0]),
    dict(shape="polygon", n=8), dict(shape="polygon", n=5), dict(shape="prism", n=6), dict(shape="pyramid", n=3),
]


def strip_units(s: str) -> str:
    if "rotat" in s or "turn" in s:
        return s
    return re.sub(r"(?<=\d) ?(?:units?|cm|mm|inch(?:es)?|feet|ft|met(?:er|re)s?|degrees?|deg|°)(?= |$)", "", s)


COLOURS = (style.MAIN, style.ACCENT, style.THIRD, "#F4A9C0", "#5CD0B3")


class Shapes(Adjustable, Visual):
    """What flat shapes and solids share: sizes as sliders, and changing them by name."""
    kind = "shape"
    subjects = {"shape"}
    examples = EXAMPLES
    formula_size = 0.3

    def make(self, params) -> dict:
        """Choose the shape, and return its first sizes."""
        self.accept(params, "shape", "n", "sort", "given", "measures", "solid", "sizes")
        n = params.get("n") or 3
        if not 3 <= n <= MOST_SIDES:
            raise ShapeError(f"I can draw 3 to {MOST_SIDES} sides.")
        self.shape = SHAPES[params["shape"]](params.get("n"))
        return self.shape.requested(params)

    def load(self, params):
        try:
            sizes = self.make(params)
        except ShapeError as error:
            raise RequestError(str(error)) from error
        self.sliders = {key: Slider(dim.label, sizes[key], dim.low, dim.high, dim.step,
                                    (lambda v: f"{v:.0f}") if dim.step == 1 else (lambda v: f"{v:.4g}".replace("-", "−")))
                        for key, dim in self.shape.dims.items()}
        self.controls = list(self.sliders.values())
        self.arrange()
        self.settled = sizes
        self.change(sizes)
        for slider in self.controls:
            slider.value = slider.target

    def arrange(self):
        """Lay out the sliders differently, if there are many."""

    def needs_rebuild(self, params):
        return True

    def carry_over(self):
        return {"shape": self.shape.name} | ({"n": self.shape.n} if self.shape.n else {})

    def sizes(self, now=False) -> dict[str, float]:
        """The sizes as drawn this frame (now), or as they will be once settled."""
        d = {key: max(s.value, 1e-3) if self.shape.dims[key].low > 0 else s.value for key, s in self.sliders.items()} if now \
            else {key: s.target for key, s in self.sliders.items()}
        return self.shape.possible(d)  # dragging a slider can't be refused

    def change(self, sizes):
        try:
            sizes = self.shape.settle(self.settled, sizes)
            self.shape.check(sizes)
        except ShapeError as error:
            raise RequestError(str(error)) from error
        for key, wanted in sizes.items():
            slider = self.sliders[key]
            if self.shape.dims[key].length:  # bigger than the slider goes: make room
                slider.high = max(slider.high, float(np.ceil(1.5 * wanted)) if wanted > slider.high else slider.high)
                slider.low = min(slider.low, wanted) if self.shape.dims[key].low > 0 else min(slider.low, float(np.floor(1.5 * wanted)) if wanted < slider.low else slider.low)
            slider.target = round(float(wanted), 9) + 0.0
            slider.draw()
        self.settled = self.sizes()

    # -- Changing it by talking about it --

    def knobs(self):
        def put(key):
            return lambda v: self.change(self.sizes() | {key: v})

        size = Knob("size", r"\b(?:the )?(?:whole |entire )?size\b", lambda: 1.0,
                    lambda v: self.change(self.shape.grown(self.sizes(), v)), 1e-3, BIGGEST, nudge=None, more=BIGGER, less=SMALLER)
        own = [Knob(re.sub(r" \$.*", "", dim.label), rf"(?:\bthe )?(?:{dim.words})", lambda k=key: self.sliders[k].target, put(key),
                    0.01 if dim.length and dim.low > 0 else dim.low if not dim.length else -BIGGEST,
                    BIGGEST if dim.length else MOST_SIDES, whole=not dim.length, nudge=None if dim.length and dim.low > 0 else 1.0, more=dim.more, less=dim.less)
               for key, dim in self.shape.dims.items()]
        worked_out = [Knob(self._word(m), rf"(?:\bthe )?(?:{m.words})", lambda m=m: m.get(self.sizes()), self.setter(m), 1e-3, m.high, nudge=None)
                      for m in self.shape.measures()]
        return [size, *worked_out, *own] if self.shape.name != "polygon" else [size, *own, *worked_out]

    def setter(self, m):
        """Changes the sizes so that a measure becomes a given number."""
        def run(v):
            try:
                self.change(m.put(self.sizes(), v))
            except ShapeError as error:
                raise RequestError(str(error)) from error
        return run

    def variables(self):
        """Angles first and the full width of the panel, then sides, then everything else."""
        found = [(self._word(m) if m.label is None else m.label, m) for m in self.shape.measures() if m.label != ""]
        angle = lambda m: m.high == 180
        out = [Variable(label, lambda m=m: m.get(self.sizes()), self.setter(m), 1.0, 179.0, 1.0, 1, show=degrees) for label, m in found if angle(m)]
        sides = [pair for pair in found if pair[0].startswith("side $")]
        out += [Variable(label, lambda m=m: m.get(self.sizes()), self.setter(m), across=3, signed=False) for label, m in sides]
        return out + [Variable(label, lambda m=m: m.get(self.sizes()), self.setter(m), signed=False) for label, m in found if not angle(m) and (label, m) not in sides]

    @staticmethod
    def _word(m):
        """A plain name for messages, from the words that mean it."""
        return re.sub(r"\\b|\(\?[:!=<]+|\?|\(.*?\)|[()]", "", m.words).split("|")[0].strip()

    def tidy(self, s: str) -> str:
        """Put a request in terms of this shape's own sizes."""
        mine = next(pattern for name, pattern in NAMES if name == self.shape.name)
        if self.shape.name == "polygon":
            mine += r"|\b(?:shape)\b"
        mine = re.sub(r"\?P<\w+>", "?:", mine)
        s = strip_units(s)
        s = re.sub(rf"\bangle ([abc]) (?:to |= ?)?(?:be )?(?:a )?right angle\b|\bangle ([abc]) (?:to )?(?:be )?right\b", lambda m: f"angle {m[1] or m[2]} to 90 ", s)
        s = re.sub(rf"\b(?:of|on|in|for) (?:the|this|that|my) (?:{mine}|shape)|\b(?:the|this|that|my) (?:{mine}|shape)'s", " ", s)
        s = re.sub(rf"\b(?:a|an) (bigger|smaller|larger) (?:{mine})", r"make the size \1", s)
        s = re.sub(rf"\b(?:the|this|that|my|whole|entire) (?:{mine}|shape)(?= )", "it", s)
        s = re.sub(r"\b(scale|enlarge|shrink|grow|expand|stretch) (?:it|this|up|down)?\s*(?=by |$)", r"\1 the size ", s)
        s = re.sub(r"\b(double|triple|halve|shrink|enlarge|grow|quadruple) it\b", r"\1 the size", s) if not self.last_named else s
        s = re.sub(r"\bit (bigger|smaller|larger)\b", r"the size \1", s)
        s = re.sub(r"(\bit\b.*)\bas (tall|wide|long|big|high|deep|thick|large)\b(?: as (?:it is|it was|now|before)*)?",
                   lambda m: f"{m[1].replace(' it ', ' ')}as the {'size' if m[2] in ('large', 'big') else m[2]}", s)
        # Longer sides mean a longer side, or a bigger shape; not a different number of them.
        whole = "the side length" if self.shape.name == "polygon" else "the size"
        s = re.sub(r"(?:\ball )?(?:\bthe )?\b(?:sides|edges)\b(?=.*\b(?:longer|shorter|bigger|smaller|twice|as long)\b)", whole, s)
        if self.shape.name != "polygon":
            s = re.sub(r"\b(double|triple|halve) (?:all )?(?:the )?(?:sides|edges)\b(?! \d)", r"\1 the size", s)
        return s

    def said(self, s: str) -> str | None:
        """Things to do to a shape that aren't one number."""
        if (m := re.search(LISTED, s)) and re.fullmatch(r"(?:\s|it|make|set|to|be|now|the|sides?|sizes?|dimensions?|lengths?|should|legs|angles|size|change|,|please)*",
                                                        s.replace(m[0], " ")) and not re.search(r"[a-z]", re.sub(rf"by|and|{AMOUNT}", "", m[0])):
            numbers = values(m[0])
            if len(numbers) > 1:
                try:
                    kind = "angles" if "angles" in s else "right" if "legs" in s else None
                    self.change(self.shape.given(self.sizes(), numbers, kind))
                except ShapeError as error:
                    raise RequestError(str(error)) from error
                return "sizes set"
        if re.search(r"\b(?:swap|switch|exchange|flip)\b", s) and len(self.shape.dims) > 1:
            both = [key for key, dim in self.shape.dims.items() if re.search(dim.words, s)]
            if len(both) == 2:
                d = self.sizes()
                self.change(d | {both[0]: d[both[1]], both[1]: d[both[0]]})
                return f"{both[0]} and {both[1]} swapped"
        if re.search(r"\b(?:add|remove)\b.*\bsides?\b", s) and self.shape.name != "polygon":
            raise RequestError(f"A {self.shape.name} always has the same number of sides. Try: a pentagon")
        asked = re.search(rf"\b(?:{MEASURE})\b", s)
        if asked and not re.search(SHAPE_WORDS + r"|\b(?:3 ?-?d|parametric) surface\b(?! area)", s) and not any(re.search(k.words, s) for k in self.knobs()):
            has = ", ".join(k.name for k in self.knobs()[1:] if k.name)
            raise RequestError(f"{self.what()} has no {asked[0]} to change. It has: {has}.")
        return None

    def what(self) -> str:
        return f"A {self.shape.name}"

    def formulas(self):
        return self.shape.formulas(self.sizes())

    def grown_in(self) -> float:
        t = self.reveal
        return 1 - (1 - t) ** 3


class CornerHandle:
    """A corner that resizes the shape when dragged."""

    def __init__(self, visual, which):
        self.visual, self.which = visual, which
        self.dot = Fill(style.HANDLE)
        self.position = None

    def draw(self, spot):
        self.position = spot if self.visual.plane.contains(spot) else None
        self.dot.draw(*([circle(spot, 0.1)] if self.position is not None else []))

    def hit(self, point):
        return self.position is not None and np.hypot(*(np.asarray(point[:2]) - self.position)) < 0.28

    def drag(self, point):
        visual = self.visual
        visual.holding = True
        d = visual.sizes()
        p = visual.back(np.round(np.array(visual.plane.to_maths(point)), 1) if not visual.turned() else np.array(visual.plane.to_maths(point)))
        move = visual.shape.handles(d)[self.which][1]
        moved = {k: float(np.clip(np.round(v, 1), -BIGGEST, BIGGEST)) if v != d.get(k) else v for k, v in move(d, *p).items()}
        try:  # an inner shape stops at the edge of the outer one
            visual.change(visual.shape.settle(visual.settled, d | moved, clamp=True))
        except RequestError:
            pass  # not possible there; stay put until the pointer comes back

    def release(self):
        self.visual.holding = False
        self.visual.dirty = True


class FlatShapes(Shapes):
    def setup(self, params):
        self.holding, self.goal = False, None
        self.turn, self.shift = Eased(0.0, 6.0), EasedPoint((0.0, 0.0))
        self.load(params)
        self.eased = [self.turn, self.shift]
        colours = COLOURS[:len(self.shape.each(self.sizes()))]
        self.bodies, self.rims = [Fill(c, 0.22) for c in colours], [Stroke(c, 5) for c in colours]
        self.marks, self.lines = Stroke(style.ACCENT, 3), Stroke(style.GOOD, 3)
        self.names = Fill(style.INK)
        self.mask = Fill(style.BACKGROUND).draw(*surround(style.PLOT))
        self.handles = [CornerHandle(self, i) for i in range(len(self.shape.handles(self.sizes())))]
        self.over = [*self.bodies, self.lines, self.marks, *self.rims, self.names, *(h.dot for h in self.handles), self.mask]
        self.plane.look_at(*self.framing())

    # -- Where it is: turned about its own middle, then moved --

    def middle(self, d):
        low, high = self.shape.bounds(d)
        return (low + high) / 2

    def turned(self):
        return abs(self.turn.target) > 1e-9

    def _spin(self, now):
        t = np.radians(self.turn.value if now else self.turn.target)
        return np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])

    def out(self, points, now=True):
        """From the shape's own coordinates to the grid's."""
        c = self.middle(self.sizes(now))
        return (np.asarray(points, float) - c) @ self._spin(now).T + c + (self.shift.value if now else self.shift.target)

    def back(self, point):
        c = self.middle(self.sizes())
        return (np.asarray(point) - c - self.shift.target) @ self._spin(False) + c

    def framing(self):
        low, high = self.shape.bounds(self.sizes())
        around = self.out([low, high, (low[0], high[1]), (high[0], low[1])], now=False)
        low, high = around.min(axis=0), around.max(axis=0)
        c, size = (low + high) / 2, high - low
        wide = (style.PLOT[1] - style.PLOT[0]) / (style.PLOT[3] - style.PLOT[2])
        half = 0.72 * max(size[0], size[1] * wide)
        return (c[0] - half, c[0] + half), (c[1] - half / wide, c[1] + half / wide)

    def step(self, dt):
        self._reframe(dt)
        super().step(dt)

    def _reframe(self, dt):
        """Glide to a better view once the shape no longer suits this one."""
        plane = self.plane
        wanted = (*self.sizes().values(), self.turn.target, *self.shift.target)
        if wanted != getattr(self, "framed", wanted) and not self.holding:
            (x0, x1), (y0, y1) = self.framing()
            low = self.out([self.shape.bounds(self.sizes())[0]], now=False)
            snug = 0.72 * (x1 - x0)
            if x0 + 0.13 * (x1 - x0) < plane.x0 or x1 - 0.13 * (x1 - x0) > plane.x1 or y0 + 0.13 * (y1 - y0) < plane.y0 \
                    or y1 - 0.13 * (y1 - y0) > plane.y1 or snug < 0.25 * (plane.x1 - plane.x0) or not np.isfinite(low).all():
                self.goal, self.gliding = np.array([x0, x1, y0, y1]), plane.remember()
        if not self.holding:
            self.framed = wanted
        if self.goal is None:
            return
        now = np.array([plane.x0, plane.x1, plane.y0, plane.y1])
        if plane.remember() != self.gliding:  # moved by hand meanwhile
            self.goal = None
            return
        gap = self.goal - now
        done = np.abs(gap).max() < 2e-3 * (self.goal[1] - self.goal[0])
        now = self.goal if done else now + gap * (1 - np.exp(-6 * dt))
        plane.look_at(now[:2], now[2:])
        self.gliding = plane.remember()
        self.goal = None if done else self.goal
        self.dirty = True

    # -- Drawing --

    @staticmethod
    def geometry(shape, d) -> np.ndarray:
        """The outline as one of manim's own shapes, in the shape's coordinates."""
        name = shape.name
        if name == "circle":
            return manim.Circle(radius=d["radius"]).get_points()
        if name == "ellipse":
            return manim.Ellipse(width=2 * d["across"], height=2 * d["up"]).get_points()
        pts = shape.outline(d)
        return manim.Polygon(*np.column_stack([pts, np.zeros(len(pts))])).get_points()

    def on_screen(self, points) -> np.ndarray:
        return self.plane.to_screen(*np.transpose(self.out(points)))

    def place(self, points) -> np.ndarray:
        """From the shape's own coordinates to the screen, as drawn this frame."""
        c = self.middle(self.sizes(now=True))
        return self.on_screen(c + (np.asarray(points, float)[:, :2] - c) * self.grown_in())

    def redraw(self):
        d, place = self.sizes(now=True), self.place
        for (shape, sizes, at), body, rim in zip(self.shape.each(d), self.bodies, self.rims):
            flat = self.geometry(shape, sizes)[:, :2] + at
            outline = np.column_stack([place(flat), np.zeros(len(flat))])
            body.draw(outline)
            rim.draw(outline)
        self.lines.draw(*(corners(place(line)) for line in self.shape.helpers(d)))
        self.marks.draw(*(self._angle(*(place([p])[0] for p in angle)) for angle in self.shape.angles(d)))
        words = []
        if self.reveal > 0.6:
            for latex, at, away in self.shape.labels(d):
                spot = place([at])[0]
                away = (self._spin(True) @ away) / max(np.hypot(*away), 1e-9)
                gap = 0.26 + 0.05 * len(latex) * abs(away[0]) + 0.2 * max(0.0, -away[1])  # clear of the axis numbers
                words.append(text(f"${latex}$", spot + gap * away + [0, -0.08], 0.26, "center"))
        self.names.draw(*words)
        for handle, (at, _) in zip(self.handles, self.shape.handles(d)):
            handle.draw(place([at])[0])

    @staticmethod
    def _angle(at, p, q):
        """An arc between two sides, or the small square that marks a right angle."""
        u, v = p - at, q - at
        room = min(np.hypot(*u), np.hypot(*v))
        if room < 0.2:
            return corners([at, at])
        u, v = u / np.hypot(*u), v / np.hypot(*v)
        size = min(0.32, 0.3 * room)
        if abs(u @ v) < 1e-3:
            return corners([at + 0.75 * size * u, at + 0.75 * size * (u + v), at + 0.75 * size * v])
        start = np.arctan2(u[1], u[0])
        sweep = (np.arctan2(v[1], v[0]) - start + np.pi) % (2 * np.pi) - np.pi
        t = start + sweep * np.linspace(0, 1, 13)
        return corners(at + size * np.column_stack([np.cos(t), np.sin(t)]))

    def readout(self):
        lines = self.shape.notes(self.sizes())
        return [*lines, "", "drag a red corner"] if self.handles else lines

    def grab(self, point):
        return next((h for h in reversed(self.handles) if h.hit(point)), None)

    # -- Turning and moving it --

    def said(self, s):
        if m := re.fullmatch(rf"(?:\s|please|can you|now)*(?:rotate|turn|spin)(?: it)?(?: around)?(?: (?:by|to))? ?(?:(-?{AMOUNT}) ?(?:degrees?|deg|°)?)?"
                             r"(?: (?:to the )?(clockwise|counter-?\s?clockwise|anti-?\s?clockwise|left|right))?(?: around)?\s*", s):
            angle = float(m[1]) if m[1] and "/" not in m[1] else 180.0 if "around" in s else 45.0
            self.turn.target += -angle if m[2] in ("clockwise", "right") else angle
            return f"turned {angle:g} degrees"
        if re.fullmatch(r"(?:\s|please|can you|now)*(?:flip|mirror|reflect|turn) it(?: over| upside down| around| horizontally| vertically| left to right| the other way)*\s*", s):
            mirrored = self.shape.flipped(self.sizes())
            if mirrored is None or re.search(r"upside|vertical|over", s):
                self.turn.target += 180
                return "turned upside down"
            self.change(mirrored)
            return "mirrored"
        if m := re.fullmatch(rf"(?:\s|please|can you|now)*(?:move|shift|slide|push|nudge|drag) it(?: over)?(?: (?:by )?({AMOUNT}))?(?: to the)? (left|right|up|down)"
                             rf"(?: (?:by )?({AMOUNT}))?(a (?:little|bit)| a (?:little|bit))?\s*", s):
            far = float((m[1] or m[3] or ("0.4" if m[4] else "1")).split("/")[0])
            way = {"left": (-1, 0), "right": (1, 0), "up": (0, 1), "down": (0, -1)}[m[2]]
            self.shift.set(self.shift.target + far * np.array(way))
            return f"moved {far:g} {m[2]}"
        if m := re.fullmatch(rf"(?:\s|please|can you|now)*(?:move|put|cent(?:er|re)|place) it (?:to|at|on) (?:the )?(?:0|\(?\s*(-?{AMOUNT})\s*,\s*(-?{AMOUNT})\s*\)?)\s*", s):
            goal = np.array([float(m[1] or 0), float(m[2] or 0)])
            self.shift.set(goal - self.middle(self.sizes()))
            return f"centred on ({goal[0]:g}, {goal[1]:g})"
        return super().said(s)

    def snapshot(self):
        return super().snapshot(), self.turn.target, tuple(self.shift.target)

    def restore(self, saved):
        kept, turn, shift = saved
        self.turn.target = turn
        self.shift.set(shift)
        self.goal = None
        super().restore(kept)
        self.settled = self.sizes()
        self.framed = (*self.sizes().values(), turn, *shift)

    @property
    def title(self):
        return self.shape.title(self.sizes())


def facet(points, **looks):
    """A flat face through three or four corners, from manim's Square3D."""
    face = manim.Square3D(**looks)
    a, b, c = points[0], points[1], points[-1]
    d = points[2] if len(points) == 4 else (np.asarray(b) + c) / 2
    data = np.array([a, b, c, d], float)
    face.data["point"][:] = data
    face.data["du_point"][:] = data + 0.01 * (np.asarray(c) - a)
    face.data["dv_point"][:] = data + 0.01 * (np.asarray(b) - a)
    face.note_changed_data()
    return face


class Built(Solid):
    """A solid made of manim's own surfaces, for sizes of 1 until told otherwise."""

    def __init__(self, shape, colour, opacity):
        self.shape = shape
        super().__init__(*self.surfaces(colour, opacity))

    def surfaces(self, colour, opacity) -> list:
        looks = dict(color=colour, opacity=opacity, shading=(0.25, 0.25, 0.35), depth_test=False)
        name = self.shape.name
        if name in ("cube", "box"):
            looks.pop("depth_test")
            faces = manim.Cube(side_length=1, **looks).shift([0, 0, 0.5]).submobjects
            return [face.deactivate_depth_test() for face in faces]
        if name == "sphere":
            return [manim.Sphere(resolution=(61, 31), **looks)]
        if name in ("cylinder", "cone"):
            lid = manim.Disk3D(resolution=(2, 73), **looks)
            if name == "cone":
                return [manim.Cone(resolution=(73, 7), height=1, **looks), lid]
            return [manim.Cylinder(resolution=(73, 2), height=1, radius=1, **looks).shift([0, 0, 0.5]), lid, lid.copy()]
        if name == "torus":
            # Every point is R * (a point on a circle) + r * (a point on a small circle).
            self.around, self.across = ({k: t.data[k].astype(float) for k in t.pointlike_data_keys}
                                        for t in (manim.Torus(r1=1, r2=0, resolution=(73, 25)), manim.Torus(r1=0, r2=1, resolution=(73, 25))))
            return [manim.Torus(resolution=(73, 25), **looks)]
        points, faces = self.shape.corners()
        out = []
        for face in faces:
            if len(face) <= 4:
                out.append(facet(points[list(face)], resolution=(2, 2), **looks))
            else:
                middle = points[list(face)].mean(axis=0)
                out += [facet([middle, points[i], points[j]], resolution=(2, 2), **looks) for i, j in zip(face, face[1:] + face[:1])]
        return out

    def fill(self, d, scale, floor):
        """Take on the given sizes, standing at `floor`."""
        name, place = self.shape.name, self.place
        if name == "torus":
            surface = self.submobjects[0]
            for key in surface.pointlike_data_keys:
                surface.data[key][:] = (d["ring"] * self.around[key] + d["tube"] * self.across[key] + [0, 0, d["tube"]]) * scale + floor
            surface.note_changed_data()
            return
        if name in ("cube", "box"):
            size = self.shape.whd(d)
        elif name == "sphere":
            size = np.full(3, d["radius"])
            floor = floor + [0, 0, d["radius"] * scale]
        elif name in ("cylinder", "cone"):
            size = np.array([d["radius"], d["radius"], d["height"]])
        else:
            size = np.array([d["side"], d["side"], self.shape.tall(d)])
        for which in range(len(self.submobjects)):
            lifted = name == "cylinder" and which == 2
            place(which, np.diag(size) * scale, floor + ([0, 0, size[2] * scale] if lifted else 0))


class SolidShapes(Shapes):
    def setup(self, params):
        self.load(params)
        self.plane = View()
        self.eased = list(self.plane.angles)
        self.floor = Stroke(style.GRID, 1.5)
        members = self.shape.each(self.sizes())
        # What's inside is drawn first and more solidly, so it shows through.
        self.bodies = [Built(shape, colour, 0.32 if i == 0 or len(members) == 1 else 0.5)
                       for i, ((shape, _, _), colour) in enumerate(zip(members, COLOURS))]
        self.rims = [Stroke(colour, 3, 0.9) for colour, _ in zip(COLOURS, members)]
        self.lines = Stroke(style.ACCENT if len(members) == 1 else style.GOOD, 4)
        self.names = Fill(style.INK)
        self.solids = [self.floor, *reversed(self.bodies), *reversed(self.rims), self.lines]
        self.over = [*self.solids, self.plane.mask, self.names]
        self.plane.look(1.1 * self.shape.reach(self.sizes()))
        self.plane.scale.value = self.plane.scale.target
        self.framed = self.shape.reach(self.sizes())

    @property
    def title(self):
        return self.shape.title(self.sizes())

    def redraw(self):
        view, shape, d = self.plane, self.shape, self.sizes(now=True)
        view.aim()
        grow = self.grown_in()
        down = np.array([0, 0, shape.tall(d) / 2])

        def world(p):
            """The solid is centred in the view, whatever its height."""
            return view.world((np.asarray(p, float) - down) * grow)
        scale = view.scale.value
        unit = float(next((u for u in (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200) if 5 * u > 1.6 * scale), 500))
        marks, far = np.arange(-5, 6) * unit, 5 * unit
        floor = view.world(-down * grow)
        self.floor.draw(*(through(view.world(ends) + floor) for k in marks
                          for ends in (((k, -far, 0), (k, far, 0)), ((-far, k, 0), (far, k, 0)))))
        for (member, sizes, at), body, rim in zip(shape.each(d), self.bodies, self.rims):
            body.fill(sizes, grow / scale, view.world((at - down) * grow))
            rim.draw(*(through(world(edge + at)) for edge in member.edges(sizes)))
        self.lines.draw(*(through(world(line)) for line in shape.helpers(d)))
        words = []
        if self.reveal > 0.6:
            for latex, at, away in shape.labels(d):
                spot = view.to_screen(np.asarray(at) - down)
                out = view.to_screen(np.asarray(at) - down + 0.05 * scale * away) - spot
                out = out / max(np.hypot(*out), 1e-9)
                spot = spot + (0.24 + 0.04 * len(latex) * abs(out[0])) * out + [0, -0.08]
                if view.contains(spot):
                    words.append(text(f"${latex}$", spot, 0.28, "center"))
        self.names.draw(*words)

    def place(self, points) -> np.ndarray:
        """From the solid's own coordinates to the flat screen, as drawn this frame."""
        down = np.array([0, 0, self.shape.tall(self.sizes(now=True)) / 2])
        return np.array([self.plane.to_screen((np.asarray(p, float) - down) * self.grown_in()) for p in points])

    def step(self, dt):
        reach, shown = self.shape.reach(self.sizes()), self.plane.scale.target * 0.44 * (style.PLOT[3] - style.PLOT[2])
        if reach != self.framed:  # zoom only when it no longer suits the view, so growing looks like growing
            self.framed = reach
            if reach > 1.05 * shown or reach < 0.3 * shown:
                self.plane.look(1.1 * reach)
        super().step(dt)

    def restore(self, saved):
        super().restore(saved)
        self.settled = self.sizes()
        self.framed = self.shape.reach(self.sizes())

    def tidy(self, s):
        return turns_view(super().tidy(s))

    def readout(self):
        return [*self.shape.notes(self.sizes()), "", "drag the background to turn"]


def turns_view(s: str) -> str:
    """Turning a solid means looking at it from elsewhere."""
    if re.search(r"\binto\b|\bview\b|\bcamera\b", s):
        return s
    return re.sub(r"\b(rotate|turn|spin|tilt)(?: it)?(?= |$)", r"\1 the view", s)


def through(points) -> np.ndarray:
    """Straight segments through points in space."""
    pts = np.asarray(points, float)
    out = np.zeros((2 * len(pts) - 1, 3))
    out[0::2] = pts
    out[1::2] = (pts[:-1] + pts[1:]) / 2
    return out
