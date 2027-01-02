"""What each shape is: its sizes, formulas, corners, and the words people use for it.

Nothing here draws; see visuals/shapes.py. A shape's sizes are a plain dict such
as {"radius": 2}, and everything else is worked out from them. To add a shape,
subclass Flat or Solid below and list it in FLAT or SOLID.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from mathaide.analysis import number

BIGGEST = 1000.0


class ShapeError(ValueError):
    """Sizes that no such shape can have; the message is shown to the user."""


@dataclass
class Dim:
    """One size with its own slider."""
    label: str
    value: float
    words: str               # how people refer to it
    more: str = r"(?!)"      # words that raise this one in particular...
    less: str = r"(?!)"      # ...and lower it
    low: float = 0.1
    high: float = 10.0
    step: float = 0.1
    length: bool = True      # grows with the shape; False for a count


@dataclass
class Measure:
    """Something worked out from the sizes that can still be asked for: an area, an angle."""
    words: str
    get: object              # sizes -> number
    put: object              # sizes, number -> new sizes
    high: float = np.inf
    label: str | None = None  # on its slider; worked out from the words if not given, and "" for none


def show(value) -> str:
    return number(value, 4)


def in_pi(times: float) -> str:
    """A multiple of pi, exactly and as a decimal."""
    front = "" if np.isclose(times, 1) else show(times)
    return rf"{front}\pi \approx {show(times * np.pi)}"


def dim_height(value, **more):
    return Dim("height $h$", value, r"\b(?:height|tall|high)\b", r"\b(?:taller|higher)\b", r"\b(?:shorter|lower)\b", **more)


def dim_width(label, value, extra="", **more):
    return Dim(label, value, rf"\b(?:width|wide{extra})\b", r"\bwider\b", r"\b(?:narrower|thinner)\b", **more)


def dim_radius(value, label="radius $r$", extra=""):
    return Dim(label, value, rf"\b(?:radius|radii|r{extra})\b", r"\b(?:wider|fatter|thicker)\b", r"\b(?:narrower|thinner|skinnier)\b")


def dim_side(value, label="side $s$"):
    return Dim(label, value, r"\b(?:sides?(?: lengths?)?|edges?(?: lengths?)?|s|length|width|height|wide|tall|long|high)\b",
               r"\b(?:longer|wider|taller)\b", r"\b(?:shorter|narrower)\b")


class Shape:
    name = ""
    solid = False
    rank = 2          # how the headline measure grows: 2 for area, 3 for volume

    def __init__(self, n: int | None = None):
        self.n = n
        self.dims: dict[str, Dim] = self.sizes()

    def title(self, d) -> str:
        return self.name.capitalize()

    def sizes(self) -> dict[str, Dim]:
        raise NotImplementedError

    def given(self, d, numbers, kind) -> dict:
        """Sizes listed without names, as in "a 3 by 4 rectangle"."""
        keys = list(self.dims)
        if len(set(numbers)) == 1:
            numbers = numbers[:len(keys)]  # a 2 by 2 by 2 cube
        if len(numbers) > len(keys):
            raise ShapeError(f"I heard {len(numbers)} sizes, but a {self.name} only has {len(keys)}.")
        return d | dict(zip(keys, numbers))

    def named(self, d, kind) -> dict:
        """Special versions, such as a right triangle."""
        return d

    def check(self, d):
        for key, dim in self.dims.items():
            if dim.length and dim.low > 0 and not 0 < d[key] <= BIGGEST:
                raise ShapeError(f"The {key} has to be more than 0 and at most {BIGGEST:g}.")

    def possible(self, d) -> dict:
        """The nearest sizes that can exist, for sliders that are being dragged."""
        return d

    def settle(self, old, new, clamp=False) -> dict:
        """Adjust whatever else has to follow a change."""
        return new

    def each(self, d) -> list[tuple]:
        """(shape, its sizes, where it stands); more than one for a group."""
        return [(self, d, np.zeros(3 if self.solid else 2))]

    def requested(self, told: dict) -> dict:
        """Sizes from what was said about this shape, filling in the rest."""
        d = {key: dim.value for key, dim in self.dims.items()} | told.get("sizes", {})
        d = self.named(d, told.get("sort"))
        if "given" in told:
            d = self.given(d, told["given"], told.get("sort"))
        self.check(d)
        for word, amount in told.get("measures", []):
            measures = [(m.words, m.put) for m in self.measures()]
            own = [(dim.words, lambda d, v, k=key: d | {k: v}) for key, dim in self.dims.items()]
            put = next((put for words, put in (own + measures if self.name == "polygon" else measures + own) if re.search(words, word)), None)
            if put is None:
                raise ShapeError(f"A {self.name} doesn't have a {word} to set.")
            if amount <= 0:
                raise ShapeError(f"The {word} has to be more than 0.")
            d = put(d, amount)
            self.check(d)
        return d

    def grown(self, d, factor) -> dict:
        return {k: v * factor if self.dims[k].length else v for k, v in d.items()}

    def scaled_to(self, measure, power):
        """Setting an area or volume grows the whole shape until it fits."""
        return lambda d, v: self.grown(d, (v / measure(d)) ** (1 / power))

    def measures(self) -> list[Measure]:
        raise NotImplementedError

    def formulas(self, d) -> tuple[str, str]:
        raise NotImplementedError

    def notes(self, d) -> list[str]:
        return []

    def labels(self, d) -> list[tuple]:
        """(LaTeX, where, which way to nudge it) for everything named on the drawing."""
        return []

    def flipped(self, d) -> dict | None:
        """Mirrored left to right, if that looks any different."""
        return None

    def helpers(self, d) -> list:
        """Lines that aren't part of the shape: a radius, a height."""
        return []


# ---- Flat shapes ------------------------------------------------------------

class Flat(Shape):
    def outline(self, d) -> np.ndarray | None:
        """Corners in order, or None for a round shape."""
        return None

    def bounds(self, d):
        pts = self.outline(d)
        return pts.min(axis=0), pts.max(axis=0)

    def area(self, d) -> float:
        x, y = self.outline(d).T
        return abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2

    def perimeter(self, d) -> float:
        pts = self.outline(d)
        return float(np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1).sum())

    def measures(self):
        return [Measure(r"\barea\b", self.area, self.scaled_to(self.area, 2)),
                Measure(r"\b(?:perimeter|circumference|distance around)\b", self.perimeter, self.scaled_to(self.perimeter, 1),
                        label="circumference" if self.name == "circle" else "perimeter")]

    def handles(self, d) -> list[tuple]:
        """(where, (sizes, x, y) -> new sizes) for each corner that can be dragged."""
        return []

    def angles(self, d) -> list[tuple]:
        """(corner, one neighbour, the other) for each angle to mark."""
        return []


def side_label(text, p, q, middle):
    """Beside the middle of the side pq, away from the inside of the shape."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    out = np.array([q[1] - p[1], p[0] - q[0]])
    spot = (p + q) / 2
    return text, spot, out if out @ (spot - middle) >= 0 else -out


class Triangle(Flat):
    """Kept as a base, a height, and how far along the top corner sits."""
    name = "triangle"

    def sizes(self):
        return {"base": Dim("base $b$", 4.0, r"\b(?:base|width|wide|bottom)\b(?! angle)", r"\bwider\b", r"\b(?:narrower|thinner)\b"),
                "height": dim_height(3.0),
                "top": Dim("top corner across", 1.0, r"\b(?:top(?: corner| point| vertex)?|apex|tip|lean)\b(?! angle)", low=-10.0)}

    def outline(self, d):
        return np.array([(0, 0), (d["base"], 0), (d["top"], d["height"])], float)

    def flipped(self, d):
        return d | {"top": d["base"] - d["top"]}

    def lengths(self, d):
        a, b, c = self.outline(d)
        return np.linalg.norm(b - c), np.linalg.norm(c - a), np.linalg.norm(b - a)

    def corner(self, d, which) -> float:
        a, b, c = self.lengths(d)
        near, far = {"a": ((b, c), a), "b": ((a, c), b), "c": ((a, b), c)}[which]
        return float(np.degrees(np.arccos(np.clip((near[0]**2 + near[1]**2 - far**2) / (2 * near[0] * near[1]), -1, 1))))

    @staticmethod
    def from_sides(a, b, c) -> dict:
        if min(a, b, c) <= 0:
            raise ShapeError("Every side has to be longer than 0.")
        if 2 * max(a, b, c) >= a + b + c - 1e-9:
            short, middle, long = sorted((a, b, c))
            raise ShapeError(f"Sides {show(short)}, {show(middle)} and {show(long)} can't meet: the two short ones must add up to more than {show(long)}.")
        top = (b**2 + c**2 - a**2) / (2 * c)
        return {"base": c, "height": float(np.sqrt(max(b**2 - top**2, 0))), "top": top}

    @staticmethod
    def from_angles(a, b, base) -> dict:
        if a <= 0 or b <= 0 or a + b >= 180:
            raise ShapeError("A triangle's angles have to add up to 180°.")
        ta, tb = np.radians(a), np.radians(b)
        side = base * np.sin(tb) / np.sin(ta + tb)
        return {"base": base, "height": side * np.sin(ta), "top": side * np.cos(ta)}

    def set_side(self, which):
        def put(d, v):
            sides = dict(zip("abc", self.lengths(d))) | {which: v}
            return self.from_sides(**sides)
        return put

    def set_angle(self, which):
        def put(d, v):
            if not 0 < v < 180:
                raise ShapeError("An angle in a triangle is between 0° and 180°.")
            a, b, c = self.lengths(d)
            t = np.radians(v)
            if which == "a":
                return d | {"top": b * np.cos(t), "height": b * np.sin(t)}
            if which == "b":
                return d | {"top": c - a * np.cos(t), "height": a * np.sin(t)}
            return self.from_sides(a, b, float(np.sqrt(a**2 + b**2 - 2 * a * b * np.cos(t))))
        return put

    def measures(self):
        sides = [Measure(rf"\bside {s}\b|\b{where} side\b", lambda d, i=i: self.lengths(d)[i], self.set_side(s), label=f"side ${s}$")
                 for i, (s, where) in enumerate((("a", "right"), ("b", "left"), ("c", "bottom")))]
        corners = [Measure(rf"\bangle (?:at )?{s}\b|\b{where} angle\b", lambda d, s=s: self.corner(d, s), self.set_angle(s), 180, f"angle ${s.upper()}$")
                   for s, where in (("a", "(?:bottom )?left"), ("b", "bottom right"), ("c", "top"))]
        every = Measure(r"\b(?:(?:all )?(?:the |its )?sides?(?: lengths?)?|edges?)\b", lambda d: float(np.mean(self.lengths(d))),
                        lambda d, v: self.from_sides(v, v, v), label="")
        longest = Measure(r"\b(?:hypotenuse|longest side)\b", lambda d: max(self.lengths(d)),
                          lambda d, v: self.grown(d, v / max(self.lengths(d))), label="")
        return [*sides, *corners, longest, *super().measures(), every]

    def given(self, d, numbers, kind):
        if kind == "angles" or (len(numbers) == 3 and np.isclose(sum(numbers), 180) and 2 * max(numbers) >= 180):  # "a 45 45 90 triangle"
            if len(numbers) == 3 and not np.isclose(sum(numbers), 180):
                raise ShapeError(f"A triangle's angles have to add up to 180°, and those make {show(sum(numbers))}°.")
            if len(numbers) == 1:
                return self.set_angle("a")(d, numbers[0])
            first, second = sorted(numbers, key=lambda v: v != 90)[:2]
            return self.from_angles(first, second, d["base"])
        if len(numbers) == 1:
            return self.from_sides(*numbers * 3)
        if len(numbers) == 2:
            top = 0.0 if kind == "right" else numbers[0] / 2 if kind == "isosceles" else numbers[0] / 4
            return {"base": numbers[0], "height": numbers[1], "top": top}
        if len(numbers) > 3:
            raise ShapeError("A triangle only has three sides.")
        # The longest side opposite A puts a right angle, if there is one, in the bottom left.
        short, middle, long = sorted(numbers)
        return self.from_sides(long, short, middle)

    def named(self, d, kind):
        b = d["base"]
        return d | {
            "right": {"top": 0.0}, "isosceles": {"top": b / 2, "height": 4.0 if np.isclose(d["height"], 3) else d["height"]},
            "equilateral": {"top": b / 2, "height": b * np.sqrt(3) / 2}, "obtuse": {"top": -b / 3, "height": 0.75 * d["height"]},
            "acute": {"top": 0.4 * b},
        }.get(kind, {})

    def formulas(self, d):
        a, b, c = self.lengths(d)
        return (rf"\mathrm{{area}} = \frac{{1}}{{2}} b h = {show(self.area(d))}",
                rf"\mathrm{{perimeter}} = {show(a)} + {show(b)} + {show(c)} = {show(a + b + c)}")

    def notes(self, d):
        corners = {s: self.corner(d, s) for s in "abc"}
        sides = sorted(self.lengths(d))
        lines = ["$A$ = {}°, $B$ = {}°, $C$ = {}°".format(*(number(round(v, 1)) for v in corners.values()))]
        same = [np.isclose(sides[0], sides[1]), np.isclose(sides[1], sides[2])]
        sort = "equilateral" if all(same) else "isosceles" if any(same) else "no two sides equal"
        if np.isclose(max(corners.values()), 90, atol=1e-6):
            return [*lines, "right-angled" + (", isosceles" if any(same) else ""),
                    f"${show(sides[0])}^2 + {show(sides[1])}^2 = {show(sides[2])}^2$"]
        return [*lines, sort]

    def labels(self, d):
        pts = self.outline(d)
        middle = pts.mean(axis=0)
        lengths = self.lengths(d)
        names = [(name, p, p - middle) for name, p in zip("ABC", pts)]
        sides = [side_label(show(v), p, q, middle) for v, p, q in zip(lengths, (pts[1], pts[2], pts[0]), (pts[2], pts[0], pts[1]))]
        return names + sides + [("h", np.array([d["top"], d["height"] / 2]), np.array([1.0, 0.0]))]

    def helpers(self, d):
        foot = (d["top"], 0)
        lines = [[(d["top"], d["height"]), foot]]
        if not 0 <= d["top"] <= d["base"]:
            lines.append([(0 if d["top"] < 0 else d["base"], 0), foot])
        return lines

    def handles(self, d):
        return [((d["base"], 0), lambda d, x, y: d | {"base": max(x, 0.1)}),
                ((d["top"], d["height"]), lambda d, x, y: d | {"top": x, "height": max(y, 0.1)})]

    def angles(self, d):
        a, b, c = self.outline(d)
        return [(a, b, c), (b, c, a), (c, a, b)]


class Rectangle(Flat):
    name = "rectangle"

    def sizes(self):
        return {"width": Dim("width $w$", 5.0, r"\b(?:width|wide|base|length|long|horizontal side|top|bottom)\b", r"\b(?:wider|longer)\b",
                             r"\b(?:narrower|thinner)\b"),
                "height": dim_height(3.0)}

    def outline(self, d):
        w, h = d["width"], d["height"]
        return np.array([(0, 0), (w, 0), (w, h), (0, h)], float)

    def measures(self):
        def diagonal(d):
            return float(np.hypot(d["width"], d["height"]))
        return [Measure(r"\bdiagonals?\b", diagonal, self.scaled_to(diagonal, 1), label="diagonal"), *super().measures()]

    def formulas(self, d):
        w, h = d["width"], d["height"]
        return (rf"\mathrm{{area}} = w h = {show(w * h)}", rf"\mathrm{{perimeter}} = 2w + 2h = {show(2 * (w + h))}")

    def notes(self, d):
        w, h = d["width"], d["height"]
        return [rf"diagonal = $\sqrt{{{show(w)}^2 + {show(h)}^2}}$ = {show(np.hypot(w, h))}"] + (["a square"] if np.isclose(w, h) else [])

    def labels(self, d):
        w, h = d["width"], d["height"]
        return [(f"w = {show(w)}", np.array([w / 2, 0]), np.array([0, -1.0])), (f"h = {show(h)}", np.array([w, h / 2]), np.array([1.0, 0]))]

    def helpers(self, d):
        return [[(0, 0), (d["width"], d["height"])]]

    def handles(self, d):
        return [((d["width"], d["height"]), lambda d, x, y: {"width": max(x, 0.1), "height": max(y, 0.1)})]


class Square(Rectangle):
    name = "square"

    def sizes(self):
        return {"side": dim_side(3.0)}

    def outline(self, d):
        return super().outline({"width": d["side"], "height": d["side"]})

    def given(self, d, numbers, kind):
        if len(set(numbers)) > 1:
            raise ShapeError("A square's sides are all the same length. Ask for a rectangle instead.")
        return {"side": numbers[0]}

    def measures(self):
        def diagonal(d):
            return d["side"] * np.sqrt(2)
        return [Measure(r"\bdiagonals?\b", diagonal, self.scaled_to(diagonal, 1), label="diagonal"), *Flat.measures(self)]

    def formulas(self, d):
        s = d["side"]
        return rf"\mathrm{{area}} = s^2 = {show(s * s)}", rf"\mathrm{{perimeter}} = 4s = {show(4 * s)}"

    def notes(self, d):
        return [rf"diagonal = $s\sqrt{{2}}$ = {show(d['side'] * np.sqrt(2))}"]

    def labels(self, d):
        s = d["side"]
        return [(f"s = {show(s)}", np.array([0.3 * s, 0]), np.array([0, -1.0]))]

    def helpers(self, d):
        return [[(0, 0), (d["side"], d["side"])]]

    def handles(self, d):
        return [((d["side"], d["side"]), lambda d, x, y: {"side": max((x + y) / 2, 0.1)})]


class Parallelogram(Flat):
    name = "parallelogram"

    def sizes(self):
        return {"base": Dim("base $b$", 4.0, r"\b(?:base|width|wide|length|long|bottom)\b", r"\b(?:wider|longer)\b", r"\b(?:narrower|thinner)\b"),
                "height": dim_height(3.0), "slant": Dim("slant", 1.5, r"\b(?:slant|lean|skew|tilt)\b", low=-10.0)}

    def outline(self, d):
        b, h, s = d["base"], d["height"], d["slant"]
        return np.array([(0, 0), (b, 0), (b + s, h), (s, h)], float)

    def formulas(self, d):
        return rf"\mathrm{{area}} = b h = {show(d['base'] * d['height'])}", rf"\mathrm{{perimeter}} = {show(self.perimeter(d))}"

    def flipped(self, d):
        return d | {"slant": -d["slant"]}

    def notes(self, d):
        return ["slanting it keeps the area"]

    def labels(self, d):
        b, h, s = d["base"], d["height"], d["slant"]
        return [(f"b = {show(b)}", np.array([b / 2, 0]), np.array([0, -1.0])), (f"h = {show(h)}", np.array([s, h / 2]), np.array([1.0, 0]))]

    def helpers(self, d):
        return [[(d["slant"], d["height"]), (d["slant"], 0)]] + ([[(0, 0), (d["slant"], 0)]] if d["slant"] < 0 else [])

    def handles(self, d):
        return [((d["base"], 0), lambda d, x, y: d | {"base": max(x, 0.1)}),
                ((d["slant"], d["height"]), lambda d, x, y: d | {"slant": x, "height": max(y, 0.1)})]


class Trapezoid(Flat):
    name = "trapezoid"

    def sizes(self):
        return {"bottom": Dim("bottom $a$", 5.0, r"\b(?:bottom|base|width|wide)(?: side| edge)?\b", r"\bwider\b", r"\b(?:narrower|thinner)\b"),
                "top": Dim("top $b$", 3.0, r"\btop(?: side| edge)?\b"), "height": dim_height(3.0)}

    def outline(self, d):
        a, b, h = d["bottom"], d["top"], d["height"]
        return np.array([(0, 0), (a, 0), ((a + b) / 2, h), ((a - b) / 2, h)], float)

    def formulas(self, d):
        return rf"\mathrm{{area}} = \frac{{a + b}}{{2}} h = {show(self.area(d))}", rf"\mathrm{{perimeter}} = {show(self.perimeter(d))}"

    def notes(self, d):
        return [f"average width = {show((d['bottom'] + d['top']) / 2)}"]

    def labels(self, d):
        a, b, h = d["bottom"], d["top"], d["height"]
        return [(f"a = {show(a)}", np.array([a / 2, 0]), np.array([0, -1.0])), (f"b = {show(b)}", np.array([a / 2, h]), np.array([0, 1.0])),
                (f"h = {show(h)}", np.array([a / 2, h / 2]), np.array([1.0, 0]))]

    def helpers(self, d):
        return [[(d["bottom"] / 2, 0), (d["bottom"] / 2, d["height"])]]

    def handles(self, d):
        return [((d["bottom"], 0), lambda d, x, y: d | {"bottom": max(x, 0.1)}),
                (((d["bottom"] + d["top"]) / 2, d["height"]), lambda d, x, y: d | {"top": max(2 * x - d["bottom"], 0.1), "height": max(y, 0.1)})]


class Rhombus(Flat):
    name = "rhombus"

    def sizes(self):
        return {"width": dim_width("width $p$", 5.0), "height": Dim("height $q$", 3.0, r"\b(?:height|tall|high)\b", r"\btaller\b", r"\bshorter\b")}

    def outline(self, d):
        w, h = d["width"], d["height"]
        return np.array([(0, h / 2), (w / 2, 0), (w, h / 2), (w / 2, h)], float)

    def side(self, d):
        return float(np.hypot(d["width"], d["height"]) / 2)

    def measures(self):
        return [*super().measures(), Measure(r"\b(?:sides?(?: lengths?)?|edges?)\b", self.side, self.scaled_to(self.side, 1), label="side")]

    def formulas(self, d):
        return (rf"\mathrm{{area}} = \frac{{1}}{{2}} p q = {show(d['width'] * d['height'] / 2)}",
                rf"\mathrm{{perimeter}} = 4 \times {show(self.side(d))} = {show(4 * self.side(d))}")

    def labels(self, d):
        w, h = d["width"], d["height"]
        return [("p", np.array([0.7 * w, h / 2]), np.array([0, -1.0])), ("q", np.array([w / 2, 0.7 * h]), np.array([1.0, 0]))]

    def helpers(self, d):
        w, h = d["width"], d["height"]
        return [[(0, h / 2), (w, h / 2)], [(w / 2, 0), (w / 2, h)]]

    def handles(self, d):
        return [((d["width"], d["height"] / 2), lambda d, x, y: d | {"width": max(x, 0.1)}),
                ((d["width"] / 2, d["height"]), lambda d, x, y: d | {"height": max(y, 0.1)})]


POLYGONS = {3: "triangle", 4: "square", 5: "pentagon", 6: "hexagon", 7: "heptagon", 8: "octagon", 9: "nonagon", 10: "decagon", 12: "dodecagon"}
MOST_SIDES = 20


class RegularPolygon(Flat):
    name = "polygon"

    def sizes(self):
        return {"sides": Dim("number of sides", float(self.n or 6),
                             r"\b(?:number of )?sides\b(?! length)|(?<=\ba )side\b|(?<=another )side\b|(?<=more )side\b|(?<=1 )side\b|\bcorners?\b|\bsided\b",
                             low=3, high=MOST_SIDES, step=1, length=False),
                "side": Dim("side $s$", 2.0, r"\b(?:side(?: lengths?)?|sides length|edges?(?: lengths?)?|s|length|long)\b", r"\blonger\b", r"\bshorter\b")}

    def title(self, d):
        n = round(d["sides"])
        return f"Regular {POLYGONS.get(n, f'{n}-sided polygon')}"

    def given(self, d, numbers, kind):
        if len(numbers) > 1:
            raise ShapeError("A regular polygon's sides are all the same length.")
        return d | {"side": numbers[0]}

    def check(self, d):
        super().check(d)
        if not 3 <= d["sides"] <= MOST_SIDES:
            raise ShapeError(f"I can draw polygons with 3 to {MOST_SIDES} sides.")

    def reach(self, d):
        return d["side"] / (2 * np.sin(np.pi / round(d["sides"])))

    def outline(self, d):
        n, r = round(d["sides"]), self.reach(d)
        turns = -np.pi / 2 - np.pi / n + 2 * np.pi * np.arange(n) / n
        return r * np.column_stack([np.cos(turns), np.sin(turns)])

    def apothem(self, d):
        return d["side"] / (2 * np.tan(np.pi / round(d["sides"])))

    def measures(self):
        return [*super().measures(), Measure(r"\bapothem\b", self.apothem, self.scaled_to(self.apothem, 1)),
                Measure(r"\bradius\b", self.reach, self.scaled_to(self.reach, 1))]

    def formulas(self, d):
        n = round(d["sides"])
        return (rf"\mathrm{{area}} = \frac{{1}}{{2}} \times \mathrm{{perimeter}} \times r = {show(self.area(d))}",
                rf"\mathrm{{perimeter}} = {n}s = {show(n * d['side'])}")

    def notes(self, d):
        n = round(d["sides"])
        return [f"each angle = {show(180 - 360 / n)}°", f"all angles = {(n - 2) * 180}°", f"$r$ (centre to side) = {show(self.apothem(d))}"]

    def labels(self, d):
        return [(f"s = {show(d['side'])}", np.array([-d["side"] / 4, -self.apothem(d)]), np.array([0, -1.0])),
                ("r", np.array([0, -self.apothem(d) / 2]), np.array([-1.0, 0]))]

    def helpers(self, d):
        return [[(0, 0), (0, -self.apothem(d))]]

    def handles(self, d):
        corner = self.outline(d)[1]
        return [(corner, lambda d, x, y: d | {"side": max(d["side"] * np.hypot(x, y) / self.reach(d), 0.1)})]


class Circle(Flat):
    name = "circle"

    def sizes(self):
        return {"radius": dim_radius(2.0)}

    def bounds(self, d):
        r = d["radius"]
        return np.array([-r, -r]), np.array([r, r])

    def area(self, d):
        return np.pi * d["radius"] ** 2

    def perimeter(self, d):
        return 2 * np.pi * d["radius"]

    def measures(self):
        return [Measure(r"\b(?:diameter|width|wide|across)\b", lambda d: 2 * d["radius"], lambda d, v: {"radius": v / 2}), *super().measures()]

    def formulas(self, d):
        r = d["radius"]
        return rf"\mathrm{{area}} = \pi r^2 = {in_pi(r * r)}", rf"\mathrm{{circumference}} = 2\pi r = {in_pi(2 * r)}"

    def notes(self, d):
        return [f"diameter = {show(2 * d['radius'])}"]

    def labels(self, d):
        r = d["radius"]
        return [(f"r = {show(r)}", np.array([r / 2, 0]), np.array([0, 1.0]))]

    def helpers(self, d):
        return [[(0, 0), (d["radius"], 0)]]

    def handles(self, d):
        return [((d["radius"], 0), lambda d, x, y: {"radius": max(np.hypot(x, y), 0.1)})]


class Ellipse(Flat):
    name = "ellipse"

    def sizes(self):
        return {"across": Dim("half-width $a$", 3.0, r"\b(?:half-?width|a|horizontal radius|semi-?major(?: axis)?)\b", r"\bwider\b", r"\b(?:narrower|thinner)\b"),
                "up": Dim("half-height $b$", 2.0, r"\b(?:half-?height|b|vertical radius|semi-?minor(?: axis)?)\b", r"\b(?:taller|higher)\b", r"\bshorter\b")}

    def bounds(self, d):
        corner = np.array([d["across"], d["up"]])
        return -corner, corner

    def area(self, d):
        return np.pi * d["across"] * d["up"]

    def perimeter(self, d):
        a, b = d["across"], d["up"]
        t = np.linspace(0, 2 * np.pi, 2001)[:-1]
        return float(np.mean(np.hypot(a * np.sin(t), b * np.cos(t))) * 2 * np.pi)

    def measures(self):
        return [Measure(r"\b(?:width|wide)\b", lambda d: 2 * d["across"], lambda d, v: d | {"across": v / 2}),
                Measure(r"\b(?:height|tall|high)\b", lambda d: 2 * d["up"], lambda d, v: d | {"up": v / 2}), *super().measures()]

    def formulas(self, d):
        return rf"\mathrm{{area}} = \pi a b = {in_pi(d['across'] * d['up'])}", rf"\mathrm{{perimeter}} \approx {show(self.perimeter(d))}"

    def notes(self, d):
        a, b = d["across"], d["up"]
        if np.isclose(a, b):
            return ["a circle"]
        return [f"foci {show(np.sqrt(abs(a * a - b * b)))} from the centre"]

    def labels(self, d):
        return [("a", np.array([d["across"] / 2, 0]), np.array([0, -1.0])), ("b", np.array([0, d["up"] / 2]), np.array([-1.0, 0]))]

    def helpers(self, d):
        return [[(0, 0), (d["across"], 0)], [(0, 0), (0, d["up"])]]

    def handles(self, d):
        return [((d["across"], 0), lambda d, x, y: d | {"across": max(abs(x), 0.1)}),
                ((0, d["up"]), lambda d, x, y: d | {"up": max(abs(y), 0.1)})]


# ---- Solids -----------------------------------------------------------------
# Each stands on the floor (z = 0) around the z axis.

def ring(radius, z=0.0, n=72) -> np.ndarray:
    t = np.linspace(0, 2 * np.pi, n + 1)
    return np.column_stack([radius * np.cos(t), radius * np.sin(t), np.full(n + 1, z)])


def base_corners(n) -> np.ndarray:
    """A regular n-gon with sides of length 1, one of them facing the front."""
    turns = -np.pi / 2 - np.pi / n + 2 * np.pi * np.arange(n) / n
    return np.column_stack([np.cos(turns), np.sin(turns), np.zeros(n)]) / (2 * np.sin(np.pi / n))


FRONT, OUT, UP = np.array([0, -1.0, 0]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0])


class Solid(Shape):
    solid = True
    rank = 3

    def volume(self, d) -> float:
        raise NotImplementedError

    def surface(self, d) -> float:
        raise NotImplementedError

    def tall(self, d) -> float:
        return d["height"]

    def reach(self, d) -> float:
        """How far the solid stretches from its middle."""
        raise NotImplementedError

    def edges(self, d) -> list[np.ndarray]:
        raise NotImplementedError

    def measures(self):
        return [Measure(r"\bvolume\b", self.volume, self.scaled_to(self.volume, 3)),
                Measure(r"\b(?:surface(?: area)?|area)\b", self.surface, self.scaled_to(self.surface, 2))]


class Box(Solid):
    name = "box"

    def title(self, d):
        return "Rectangular box"

    def sizes(self):
        return {"width": dim_width("width $w$", 4.0), "depth": Dim("length $l$", 3.0, r"\b(?:depth|deep|length|long)\b", r"\b(?:longer|deeper)\b", r"\bshallower\b"),
                "height": dim_height(2.0)}

    def whd(self, d):
        return np.array([d["width"], d["depth"], d["height"]])

    def tall(self, d):
        return self.whd(d)[2]

    def volume(self, d):
        return float(np.prod(self.whd(d)))

    def surface(self, d):
        w, l, h = self.whd(d)
        return 2 * (w * l + w * h + l * h)

    def reach(self, d):
        return float(np.linalg.norm(self.whd(d)) / 2)

    def measures(self):
        return [Measure(r"\bdiagonals?\b", lambda d: 2 * self.reach(d), self.scaled_to(lambda d: 2 * self.reach(d), 1), label="diagonal"), *super().measures()]

    def edges(self, d):
        size = self.whd(d)
        low = base_corners(4) * [size[0], size[1], 1]
        high = low + size[2] * UP
        return [np.vstack([low, low[:1]]), np.vstack([high, high[:1]]), *(np.array(pair) for pair in zip(low, high))]

    def formulas(self, d):
        return rf"\mathrm{{volume}} = w l h = {show(self.volume(d))}", rf"\mathrm{{surface}} = 2(wl + wh + lh) = {show(self.surface(d))}"

    def notes(self, d):
        return [f"corner to corner = {show(2 * self.reach(d))}"]

    def labels(self, d):
        w, l, h = self.whd(d)
        return [("w", np.array([0, -l / 2, 0]), -UP), ("l", np.array([w / 2, 0, 0]), OUT - UP), ("h", np.array([w / 2, -l / 2, h / 2]), OUT)]


class Cube(Box):
    name = "cube"

    def title(self, d):
        return "Cube"

    def sizes(self):
        return {"side": dim_side(3.0)}

    def whd(self, d):
        return np.full(3, d["side"])

    def given(self, d, numbers, kind):
        if len(set(numbers)) > 1:
            raise ShapeError("A cube's sides are all the same length. Ask for a box instead.")
        return {"side": numbers[0]}

    def formulas(self, d):
        s = d["side"]
        return rf"\mathrm{{volume}} = s^3 = {show(s**3)}", rf"\mathrm{{surface}} = 6s^2 = {show(6 * s * s)}"

    def labels(self, d):
        return [(f"s = {show(d['side'])}", np.array([0, -d["side"] / 2, 0]), -UP)]


class Sphere(Solid):
    name = "sphere"

    def sizes(self):
        return {"radius": dim_radius(2.0)}

    def volume(self, d):
        return 4 / 3 * np.pi * d["radius"] ** 3

    def surface(self, d):
        return 4 * np.pi * d["radius"] ** 2

    def tall(self, d):
        return 2 * d["radius"]

    def reach(self, d):
        return d["radius"]

    def measures(self):
        return [Measure(r"\b(?:diameter|width|height|wide|tall)\b", lambda d: 2 * d["radius"], lambda d, v: {"radius": v / 2}), *super().measures()]

    def edges(self, d):
        r = d["radius"]
        flat = ring(r)
        return [flat + r * UP, *(flat[:, [0, 2, 1]] @ np.array([[np.cos(t), np.sin(t), 0], [-np.sin(t), np.cos(t), 0], [0, 0, 1]]) + r * UP
                                 for t in (0, np.pi / 2))]

    def formulas(self, d):
        r = d["radius"]
        return rf"\mathrm{{volume}} = \frac{{4}}{{3}} \pi r^3 = {in_pi(4 / 3 * r**3)}", rf"\mathrm{{surface}} = 4\pi r^2 = {in_pi(4 * r * r)}"

    def notes(self, d):
        return [f"diameter = {show(2 * d['radius'])}"]

    def labels(self, d):
        r = d["radius"]
        return [(f"r = {show(r)}", np.array([r / 2, 0, r]), UP)]

    def helpers(self, d):
        r = d["radius"]
        return [[(0, 0, r), (r, 0, r)]]


class Cylinder(Solid):
    name = "cylinder"

    def sizes(self):
        return {"radius": dim_radius(1.5), "height": dim_height(3.0)}

    def volume(self, d):
        return np.pi * d["radius"] ** 2 * d["height"]

    def surface(self, d):
        return 2 * np.pi * d["radius"] * (d["radius"] + d["height"])

    def reach(self, d):
        return float(np.hypot(d["radius"], d["height"] / 2))

    def measures(self):
        return [Measure(r"\b(?:diameter|width|wide)\b", lambda d: 2 * d["radius"], lambda d, v: d | {"radius": v / 2}), *super().measures()]

    def edges(self, d):
        return [ring(d["radius"]), ring(d["radius"], d["height"])]

    def formulas(self, d):
        r, h = d["radius"], d["height"]
        return rf"\mathrm{{volume}} = \pi r^2 h = {in_pi(r * r * h)}", rf"\mathrm{{surface}} = 2\pi r^2 + 2\pi r h = {in_pi(2 * r * (r + h))}"

    def labels(self, d):
        r, h = d["radius"], d["height"]
        return [("r", np.array([r / 2, 0, h]), UP), ("h", np.array([0, 0, h / 2]), OUT)]

    def helpers(self, d):
        r, h = d["radius"], d["height"]
        return [[(0, 0, h), (r, 0, h)], [(0, 0, 0), (0, 0, h)]]


class Cone(Cylinder):
    name = "cone"

    def slant(self, d):
        return float(np.hypot(d["radius"], d["height"]))

    def volume(self, d):
        return super().volume(d) / 3

    def surface(self, d):
        return np.pi * d["radius"] * (d["radius"] + self.slant(d))

    def measures(self):
        def put(d, v):
            if v <= d["radius"]:
                raise ShapeError("The slanted side has to be longer than the radius.")
            return d | {"height": float(np.sqrt(v**2 - d["radius"] ** 2))}
        return [Measure(r"\b(?:slant(?: height| length)?|slanted side)\b", self.slant, put, label="slant"), *super().measures()]

    def edges(self, d):
        return [ring(d["radius"])]

    def formulas(self, d):
        r, h = d["radius"], d["height"]
        return (rf"\mathrm{{volume}} = \frac{{1}}{{3}} \pi r^2 h = {in_pi(r * r * h / 3)}",
                rf"\mathrm{{surface}} = \pi r^2 + \pi r s \approx {show(self.surface(d))}")

    def notes(self, d):
        return [rf"slant $s = \sqrt{{r^2 + h^2}}$ = {show(self.slant(d))}", "a third of the cylinder around it"]

    def labels(self, d):
        r, h = d["radius"], d["height"]
        return [("r", np.array([r / 2, 0, 0]), -UP), ("h", np.array([0, 0, h / 2]), -OUT), ("s", np.array([r / 2, 0, h / 2]), OUT + UP)]

    def helpers(self, d):
        r, h = d["radius"], d["height"]
        return [[(0, 0, 0), (r, 0, 0)], [(0, 0, 0), (0, 0, h)]]


class Prism(Solid):
    """A regular base, straight up."""
    name = "prism"
    sharp = False

    def __init__(self, n=None):
        super().__init__(n or 3)

    def title(self, d):
        base = {3: "triangular", 4: "square"}.get(self.n, POLYGONS.get(self.n, f"{self.n}-sided") + ("al" if self.n in POLYGONS else ""))
        return f"{base.capitalize()} {self.name}"

    def sizes(self):
        return {"side": Dim("base side $s$", 3.0 if self.n < 5 else 2.0, r"\b(?:(?:base )?sides?(?: lengths?)?|base|edges?|width|wide|s)\b", r"\bwider\b",
                            r"\b(?:narrower|thinner)\b"), "height": dim_height(3.0)}

    def footprint(self, d):
        return self.n * d["side"] ** 2 / (4 * np.tan(np.pi / self.n))

    def volume(self, d):
        return self.footprint(d) * d["height"]

    def surface(self, d):
        return 2 * self.footprint(d) + self.n * d["side"] * d["height"]

    def reach(self, d):
        return float(np.hypot(d["side"] / (2 * np.sin(np.pi / self.n)), d["height"] / 2))

    def corners(self) -> tuple[np.ndarray, list]:
        """Corners for sizes of 1, and the faces as lists of corners."""
        n, low = self.n, base_corners(self.n)
        points = np.vstack([low, low + UP])
        walls = [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)]
        return points, [tuple(range(n)), tuple(range(n, 2 * n)), *walls]

    def edges(self, d):
        points, faces = self.corners()
        points = points * [d["side"], d["side"], d["height"]]
        return [points[[*face, face[0]]] for face in faces]

    def formulas(self, d):
        return (rf"\mathrm{{volume}} = \mathrm{{base}} \times h = {show(self.volume(d))}",
                rf"\mathrm{{surface}} = 2 \times \mathrm{{base}} + {self.n}sh = {show(self.surface(d))}")

    def notes(self, d):
        return [f"base area = {show(self.footprint(d))}"]

    def labels(self, d):
        low = d["side"] / (2 * np.tan(np.pi / self.n))
        return [("s", np.array([0, -low, 0]), -UP), ("h", np.array([d["side"] / 2, -low, d["height"] / 2]), OUT)]


class Pyramid(Prism):
    name = "pyramid"

    def __init__(self, n=None):
        super().__init__(n or 4)

    def slant(self, d):
        return float(np.hypot(d["height"], d["side"] / (2 * np.tan(np.pi / self.n))))

    def volume(self, d):
        return super().volume(d) / 3

    def surface(self, d):
        return self.footprint(d) + self.n * d["side"] * self.slant(d) / 2

    def measures(self):
        inner = 1 / (2 * np.tan(np.pi / self.n))

        def put(d, v):
            if v <= d["side"] * inner:
                raise ShapeError("The slant height has to reach further than the middle of the base.")
            return d | {"height": float(np.sqrt(v**2 - (d["side"] * inner) ** 2))}
        return [Measure(r"\bslant(?: height)?\b", self.slant, put, label="slant"), *super().measures()]

    def corners(self):
        n = self.n
        return np.vstack([base_corners(n), UP]), [tuple(range(n)), *((i, (i + 1) % n, n) for i in range(n))]

    def formulas(self, d):
        return (rf"\mathrm{{volume}} = \frac{{1}}{{3}} \times \mathrm{{base}} \times h = {show(self.volume(d))}",
                rf"\mathrm{{surface}} = \mathrm{{base}} + \frac{{1}}{{2}} \times {self.n} s \times \mathrm{{slant}} = {show(self.surface(d))}")

    def notes(self, d):
        return [f"base area = {show(self.footprint(d))}", f"slant height = {show(self.slant(d))}", "a third of the prism around it"]

    def labels(self, d):
        low = d["side"] / (2 * np.tan(np.pi / self.n))
        return [("s", np.array([0, -low, 0]), -UP), ("h", np.array([0, 0, d["height"] / 2]), OUT)]

    def helpers(self, d):
        return [[(0, 0, 0), (0, 0, d["height"])]]


class Tetrahedron(Pyramid):
    name = "tetrahedron"
    PEAK = np.sqrt(2 / 3)  # its height, for edges of 1

    def __init__(self, n=None):
        super().__init__(3)

    def title(self, d):
        return "Regular tetrahedron"

    def sizes(self):
        return {"side": dim_side(3.0, "edge $s$")}

    def full(self, d):
        return {"side": d["side"], "height": self.PEAK * d["side"]}

    def tall(self, d):
        return self.PEAK * d["side"]

    def volume(self, d):
        return d["side"] ** 3 / (6 * np.sqrt(2))

    def surface(self, d):
        return np.sqrt(3) * d["side"] ** 2

    def reach(self, d):
        return super().reach(self.full(d))

    def edges(self, d):
        return super().edges(self.full(d))

    def measures(self):
        return Solid.measures(self)

    def formulas(self, d):
        return (rf"\mathrm{{volume}} = \frac{{s^3}}{{6\sqrt{{2}}}} = {show(self.volume(d))}",
                rf"\mathrm{{surface}} = \sqrt{{3}}\,s^2 = {show(self.surface(d))}")

    def notes(self, d):
        return ["four equal triangles", f"height = {show(self.tall(d))}"]

    def labels(self, d):
        return [(f"s = {show(d['side'])}", super().labels(self.full(d))[0][1], -UP)]

    def helpers(self, d):
        return super().helpers(self.full(d))


class Torus(Solid):
    name = "torus"

    def sizes(self):
        return {"ring": Dim("ring radius $R$", 2.0, r"\b(?:(?:ring|big|bigger|outer|main|major) radius|ring|(?<!tube )(?<!small )(?<!smaller )(?<!inner )(?<!minor )radius)\b", r"\bwider\b", r"\bnarrower\b"),
                "tube": Dim("tube radius $r$", 0.7, r"\b(?:(?:tube|small|smaller|inner|minor) radius|tube|thickness|thick)\b", r"\b(?:thicker|fatter)\b",
                            r"\b(?:thinner|skinnier)\b")}

    def check(self, d):
        super().check(d)
        if d["tube"] > d["ring"]:
            raise ShapeError("The tube can't be thicker than the ring it goes around.")

    def possible(self, d):
        return d | {"tube": min(d["tube"], d["ring"])}

    def volume(self, d):
        return 2 * np.pi**2 * d["ring"] * d["tube"] ** 2

    def surface(self, d):
        return 4 * np.pi**2 * d["ring"] * d["tube"]

    def tall(self, d):
        return 2 * d["tube"]

    def reach(self, d):
        return d["ring"] + d["tube"]

    def edges(self, d):
        big, r = d["ring"], d["tube"]
        return [ring(big + r, r), ring(big - r, r)]

    def formulas(self, d):
        return (rf"\mathrm{{volume}} = 2\pi^2 R r^2 = {show(self.volume(d))}", rf"\mathrm{{surface}} = 4\pi^2 R r = {show(self.surface(d))}")

    def notes(self, d):
        return ["a tube of length $2\\pi R$,", "bent into a ring"]

    def labels(self, d):
        big, r = d["ring"], d["tube"]
        return [("R", np.array([big / 2, 0, r]), UP), ("r", np.array([big + r / 2, 0, r]), UP)]

    def helpers(self, d):
        big, r = d["ring"], d["tube"]
        return [[(0, 0, r), (big, 0, r)], [(big, 0, r), (big + r, 0, r)]]


FLAT = {s.name: s for s in (Triangle, Circle, Rectangle, Square, Ellipse, Parallelogram, Trapezoid, Rhombus, RegularPolygon)}
SOLID = {s.name: s for s in (Cube, Sphere, Box, Cylinder, Cone, Pyramid, Prism, Tetrahedron, Torus)}
SHAPES = FLAT | SOLID
# What "make it 3D" and "make it flat" turn each shape into.
IN_SPACE = {"triangle": "prism", "circle": "sphere", "rectangle": "box", "square": "cube", "ellipse": "sphere", "parallelogram": "box",
            "trapezoid": "box", "rhombus": "box", "polygon": "prism"}
ON_PAPER = {"cube": "square", "sphere": "circle", "box": "rectangle", "cylinder": "circle", "cone": "circle", "pyramid": "triangle",
            "prism": "triangle", "tetrahedron": "triangle", "torus": "circle"}


# ---- Reading a request ------------------------------------------------------

BASES = {"triangular": 3, "square": 4, "pentagonal": 5, "hexagonal": 6, "heptagonal": 7, "octagonal": 8}
GONS = {"pentagon": 5, "hexagon": 6, "heptagon": 7, "septagon": 7, "octagon": 8, "nonagon": 9, "decagon": 10, "dodecagon": 12}
NAMES = [  # tried in order, so "square pyramid" is a pyramid
    ("box", r"\b(?:rectangular|right rectangular) (?:prisms?|box(?:es)?|solids?)\b|\bcuboids?\b|\bbox(?:es)?\b"),
    ("pyramid", rf"\b(?:(?P<pn>{'|'.join(BASES)})(?:[- ]based)? )?pyramids?\b"),
    ("prism", rf"\b(?:(?P<rn>{'|'.join(BASES)})(?:[- ]based)? )?prisms?\b"),
    ("tetrahedron", r"\btetrahedr(?:on|ons|a)\b"), ("cube", r"\bcubes?\b(?! (?:root|of))"),
    ("sphere", r"\b(?:spheres?|balls?|globes?)\b"), ("cylinder", r"\b(?:cylinders?|tubes?(?! radius))\b"), ("cone", r"\bcones?\b"),
    ("torus", r"\b(?:torus(?:es)?|tori|do(?:ugh)?nuts?)\b"),
    ("triangle", r"\btriangles?\b|\b(?:equilateral|isosceles|scalene|right[- ]angled)\b"),
    ("rectangle", r"\brectangles?\b"), ("parallelogram", r"\bparallelograms?\b"), ("rhombus", r"\b(?:rhombus(?:es)?|rhombi|diamonds?)\b"),
    ("trapezoid", r"\b(?:trapezoids?|trapeziums?)\b"), ("ellipse", r"\b(?:ellipses?|ovals?)\b"),
    ("polygon", rf"\b(?P<gon>{'|'.join(GONS)})s?\b|\bpolygons?\b|\b\d+[- ]sided (?:shape|figure)\b"),
    ("circle", r"\bcircles?\b"), ("square", r"\bsquares?\b(?! (?:root|of|matri|function|number))"),
]
# Words that mean the request is about something else, whatever shape it mentions.
ELSEWHERE = (r"\b(?:fourier|harmonics?|waves?|series|taylor|maclaurin|matri\w+|eigen\w*|determinants?|vectors?|(?:dot|cross) products?|riemann|integra\w+|"
             r"derivatives?|tangents?|secants?|limits?|under|sums?|sin|cos|tan|ln|sqrt|exp|x|y)\b|\^|=\s*[a-z]")
UNIT = r"(?: ?(?:units?|cm|mm|m|km|in|inch(?:es)?|ft|feet|foot|met(?:er|re)s?|degrees?|deg|°)\b\.?)?"
AMOUNT = r"(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?"
KIND = r"\b(right|isosceles|equilateral|scalene|obtuse|acute)\b"
MEASURE = (r"surface area|slant height|side lengths?|base sides?|(?:ring|tube|big|small|outer|inner|major|minor) radius|half-?width|half-?height|"
           r"angle [abc]|side [abc]|radius|diameter|circumference|perimeter|area|volume|surface|hypotenuse|diagonal|apothem|sides?|edges?|"
           r"base|bottom|top|height|width|length|depth|thickness|slant")
LISTED = rf"{AMOUNT}{UNIT}(?:\s*(?:,\s*and|,|\bby\b|\band\b|\*|\bx\b|-)\s*{AMOUNT}{UNIT}|\s+{AMOUNT}{UNIT})+"


def value(text: str) -> float:
    top, _, bottom = text.partition("/")
    if bottom and float(bottom) == 0:
        raise ShapeError("I can't divide by zero.")
    return float(top) / float(bottom or 1)


def values(text: str) -> list[float]:
    return [value(n) for n in re.findall(AMOUNT, text)]


def read_shape(s: str) -> dict | None:
    """The shape a request asks for and whatever sizes it gives, or None."""
    s = re.sub(r"(?<=\d) ?x ?(?=\d)", " by ", s)
    s = re.sub(r"\b(\d+) and (?:a|1) half\b", r"\1.5", s)
    if re.search(ELSEWHERE, s) or re.search(r"\b\d+ (?:left |right |mid\w* )?(?:rectangles|circles)\b", s):
        return None
    s = s.split(" into ")[-1]  # "turn the circle into a sphere"
    found = next(((name, m) for name, pattern in NAMES if (m := re.search(pattern, s))), None)
    if found is None:
        if re.search(r"\b(?:shapes?|solids?|polyhedr\w+|geometr\w+|3d (?:object|figure))\b", s):
            solid = bool(re.search(r"\b3 ?-?d(?:imensional)?\b|\bsolids?\b|\bpolyhedr", s))
            flat = bool(re.search(r"\b(?:2 ?-?d|flat|plane)\b", s))
            return {"solid": True} if solid else {"solid": False} if flat else {}
        return None
    name, m = found
    out: dict = {"shape": name}
    groups = {k: v for k, v in m.groupdict().items() if v}
    if "gon" in groups:
        out["n"] = GONS[groups["gon"]]
    elif groups:
        out["n"] = BASES[next(iter(groups.values()))]
    s = f"{s[:m.start()]} {m[0] if name == 'triangle' else ''} {s[m.end():]}"
    if n := re.search(rf"\b(\d+)[- ]sided\b|\bwith (\d+) (?:equal )?sides\b", s):
        out["n"] = int(n[1] or n[2])
        s = s.replace(n[0], " ")
        if name == "polygon" and re.search(r"\b\d+[- ]sided", m[0]):
            s = " "
    elif name == "polygon" and (n := re.match(r"(\d+)[- ]sided", m[0])):
        out["n"] = int(n[1])
    if name == "triangle" and (kind := re.search(KIND, s)):
        out["sort"] = kind[1]
    if name == "triangle" and re.search(r"\blegs?\b", s):
        out["sort"] = "right"

    measures = []
    s = re.sub(rf"\b({AMOUNT}){UNIT} (wide|tall|high|long|deep|thick)\b", lambda m: (measures.append((m[2], value(m[1]))), " ")[1], s)
    if listed := re.search(LISTED, s):
        out["given"] = values(listed[0])
        if re.search(r"\bangles?\b|\bdegrees?\b|°", s):
            out["sort"] = "angles"
        s = s.replace(listed[0], " ")
    s = re.sub(rf"\b({MEASURE})(?: length)?(?: (?:of|is|equal to|equals)| ?=| ?:)? ({AMOUNT})(?![\d.]){UNIT}",
               lambda m: (measures.append((m[1], value(m[2]))), " ")[1], s)
    s = re.sub(rf"(?<![\w.])({AMOUNT}){UNIT} ({MEASURE})\b", lambda m: (measures.append((m[2], value(m[1]))), " ")[1], s)
    if re.search(r"\bunit\b", s) and not measures and "given" not in out:
        out["given"] = [1.0]
    if "given" not in out and (alone := re.search(rf"\b(?:of|size|with|side)? ?(?<![\w.])({AMOUNT}){UNIT}(?= |$)", s)) and alone[1] != "1":
        out["given"] = [value(alone[1])]
        if re.search(r"\bdegrees?\b|°", s):
            out["sort"] = "angles"
    if measures:
        out["measures"] = measures
    return out
