"""Several shapes at once: side by side, or one inside another.

A Group is itself a shape, whose sizes are its members' sizes with a letter in
front ("aradius", "bside"), so it gets sliders, dragging, undo and spoken
changes the same way. The one that goes around the others is always first.
"""
from __future__ import annotations

import re
from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull

from mathaide.shapes import (
    ELSEWHERE, NAMES, POLYGONS, SHAPES, SOLID, Dim, Flat, Shape, ShapeError, Solid, base_corners, read_shape, show,
)

MOST = 5
LETTERS = "abcde"
MOST_SLIDERS = 14
SNUG = 1e-5  # how far over a perfect fit still counts as fitting

# Sizes that stretch a shape sideways, and those that stretch it upwards. A shape
# with neither, like a circle, can only grow as a whole.
WIDE = {"rectangle": ("width",), "triangle": ("base", "top"), "parallelogram": ("base", "slant"), "trapezoid": ("bottom", "top"), "rhombus": ("width",),
        "ellipse": ("across",), "box": ("width", "depth"), "cylinder": ("radius",), "cone": ("radius",), "prism": ("side",), "pyramid": ("side",)}
TALL = {"ellipse": "up"}
POINTED = ("cone", "pyramid")


def stretch(shape, d, wide, tall) -> dict:
    if shape.name not in WIDE:
        return d
    high = TALL.get(shape.name, "height")
    return d | {k: d[k] * wide for k in WIDE[shape.name]} | {high: d[high] * tall}


# ---- Fitting one shape inside another ---------------------------------------
# Every shape here (but the torus) bulges outwards everywhere, so it is described
# exactly by flat walls. A shape fits if the point of it furthest towards each
# wall doesn't cross it. That makes the largest fit a small linear programme.

def points_of(shape, d) -> np.ndarray:
    """Corners, or points around the rims of a round shape."""
    if isinstance(shape, Flat):
        pts = shape.outline(d)
        if pts is None:
            t = np.linspace(0, 2 * np.pi, 97)[:-1]
            pts = shape.bounds(d)[1] * np.column_stack([np.cos(t), np.sin(t)])
        return pts
    if shape.name in ("box", "cube"):
        low = base_corners(4) * [*shape.whd(d)[:2], 1]
        return np.vstack([low, low + [0, 0, shape.tall(d)]])
    if hasattr(shape, "corners"):
        return shape.corners()[0] * [d["side"], d["side"], shape.tall(d)]
    t = np.linspace(0, 2 * np.pi, 25)[:-1]
    ring = np.column_stack([np.cos(t), np.sin(t), 0 * t])
    if shape.name == "torus":
        return ring * (d["ring"] + d["tube"]) + [0, 0, d["tube"]]
    if shape.name == "sphere":
        a = np.linspace(0, np.pi, 25)
        return np.column_stack([np.sin(a), 0 * a, 1 - np.cos(a)]) * d["radius"]
    top = [[0, 0, d["height"]]] if shape.name == "cone" else ring * d["radius"] + [0, 0, d["height"]]
    return np.vstack([ring * d["radius"], top])


def furthest(shape, d, normals) -> np.ndarray:
    """How far the shape reaches in each direction, exactly."""
    if shape.name in ("circle", "ellipse"):
        return np.linalg.norm(normals * shape.bounds(d)[1], axis=1)
    if shape.name in ("sphere", "torus", "cylinder", "cone"):
        flat, up = np.linalg.norm(normals[:, :2], axis=1), normals[:, 2]
        if shape.name == "sphere":
            return d["radius"] * (np.linalg.norm(normals, axis=1) + up)
        if shape.name == "torus":
            return d["ring"] * flat + d["tube"] * (np.linalg.norm(normals, axis=1) + up)
        if shape.name == "cylinder":
            return d["radius"] * flat + np.maximum(0, d["height"] * up)
        return np.maximum(d["radius"] * flat, d["height"] * up)
    return (normals @ points_of(shape, d).T).max(axis=1)


def walls_of(shape, d, near) -> tuple[np.ndarray, np.ndarray]:
    """Walls (normal, distance) around the shape. Round ones have endlessly many, so
    this gives the ones that matter to the points in `near`."""
    def unit(v):
        size = np.linalg.norm(v, axis=1, keepdims=True)
        return v[size[:, 0] > 1e-12] / size[size[:, 0] > 1e-12]
    if isinstance(shape, Flat):
        pts = shape.outline(d)
        if pts is None:
            reach = shape.bounds(d)[1]
            n = unit(np.vstack([near / reach**2, points_of(shape, d) / reach**2]))
            return n, furthest(shape, d, n)
        along = np.roll(pts, -1, axis=0) - pts
        n = unit(np.column_stack([along[:, 1], -along[:, 0]]))
        return n, np.sum(n * pts, axis=1)
    if shape.name == "sphere":
        middle = np.array([0, 0, d["radius"]])
        n = unit(np.vstack([near - middle, points_of(shape, d) - middle]))
        return n, furthest(shape, d, n)
    if shape.name in ("cylinder", "cone"):
        around = unit(np.vstack([near, points_of(shape, d)]) * [1, 1, 0])
        if shape.name == "cone":
            around = unit(around * d["height"] + [0, 0, d["radius"]])
        n = np.vstack([around, [0, 0, -1.0], [0, 0, 1.0]])
        return n, furthest(shape, d, n)
    walls = np.unique(np.round(ConvexHull(points_of(shape, d)).equations, 12), axis=0)
    return walls[:, :3], -walls[:, 3]


def _solve(inner, di, outer, do, growing: bool) -> tuple[float, np.ndarray]:
    """The largest scale that fits (growing), or else the most room to spare; and where to put it."""
    solid = isinstance(inner, Solid)
    size = float(np.abs(points_of(outer, do)).max())
    start = 0.5 * (points_of(outer, do).min(axis=0) + points_of(outer, do).max(axis=0))
    if solid:
        start = start * [0, 0, 0]
    points, at, best = points_of(inner, di), start, 1.0
    normals, limits = np.zeros((0, points.shape[1])), np.zeros(0)
    curved = outer.name in ("circle", "ellipse", "sphere")
    pair = (inner.name, inner.n, outer.name, outer.n, growing)
    if curved and not growing and pair in _last:
        at = _last[pair] * size  # while things move, the answer is close to the last one
    for _ in range(25 if curved else 1):
        n, c = walls_of(outer, do, (points * best if growing else points) + at)
        normals, limits = np.vstack([normals, n]), np.append(limits, c)
        reach = furthest(inner, di, normals)
        moves = normals[:, 2:] if solid else normals  # solids stay on the same upright axis
        first = reach if growing else np.ones(len(normals))
        answer = linprog([-1.0] + [0.0] * moves.shape[1], np.column_stack([first, moves]), limits if growing else limits - reach,
                         bounds=[(0, None) if growing else (None, None)] + [(None, None)] * moves.shape[1])
        if answer.x is None:
            return 0.0, start
        new = float(answer.x[0])
        moved = np.array([0, 0, answer.x[1]]) if solid else answer.x[1:]
        settled = abs(new - best) < 1e-10 * max(size, 1) and np.allclose(moved, at, atol=1e-9 * size)
        best, at = new, moved
        if settled:
            break
    if curved and not growing:
        _last[pair] = at / size
    return best, at


_last: dict[tuple, np.ndarray] = {}


def _key(d):
    return tuple(sorted((k, round(float(v), 10)) for k, v in d.items()))


@lru_cache(maxsize=256)
def _cached(inner, di, outer, do, growing):
    return _solve(inner, dict(di), outer, dict(do), growing)


def fit(inner, di, outer, do) -> float:
    """How much bigger the inner shape could get, as a factor, before it touches."""
    if outer.name == "torus":
        raise ShapeError("A torus is a ring, so nothing fits inside it. Try them side by side.")
    return _cached(inner, _key(di), outer, _key(do), True)[0]


def balanced(shape, d) -> bool:
    """The same after half a turn (or for solids, upside down), so centred is roomiest."""
    if shape.solid:
        return shape.name in ("box", "cube", "sphere", "cylinder", "prism", "torus")
    return shape.name in ("circle", "ellipse", "rectangle", "square", "parallelogram", "rhombus") or shape.name == "polygon" and round(d["sides"]) % 2 == 0


def place(inner, di, outer, do) -> np.ndarray:
    """Where the inner shape goes: on the floor for solids, otherwise with even room around it."""
    if isinstance(inner, Solid) and outer.name != "sphere":
        return np.zeros(3)
    low, high = (np.array(f([points_of(outer, do).min(axis=0), points_of(outer, do).max(axis=0)], axis=0)) for f in (np.min, np.max))
    mine = points_of(inner, di)
    middle = (low + high) / 2 - (mine.min(axis=0) + mine.max(axis=0)) / 2
    if isinstance(inner, Solid):
        middle = middle * [0, 0, 1]
    if balanced(inner, di) and balanced(outer, do):
        return middle
    room, at = _cached(inner, _key(di), outer, _key(do), False)
    n, c = walls_of(outer, do, mine + middle)
    if (c - furthest(inner, di, n) - n @ middle).min() > room - 1e-6 * max(1.0, np.abs(high).max()):
        return middle  # just as roomy, and tidier
    return at


def largest(inner, di, outer, do) -> dict:
    """The largest version of a shape inside another, choosing its proportions too."""
    if inner.name in WIDE:
        if isinstance(inner, Solid):
            if inner.name == "box":
                like = outer.whd(do)[:2] if outer.name in ("box", "cube") else np.ones(2)
                di = di | dict(zip(("width", "depth"), like))
            high = outer.tall(do)
            if outer.name == "sphere":
                # Known best heights, and how wide the sphere is there.
                tall = high * (2 / 3 if inner.name in POINTED else 1 / np.sqrt(3))
                across = inner.reach(di | {"height": 0.0})
                wide = (np.sqrt(8) / 3 if inner.name in POINTED else np.sqrt(2 / 3)) * high / 2
                di = stretch(inner, di, wide / across, tall / di["height"])
            else:
                flat = di | {"height": 1e-7 * high}
                wide, tall = fit(inner, di | {"height": flat["height"]}, outer, do), high / di["height"]
                di = stretch(inner, di, wide, tall)
                if outer.name in POINTED + ("tetrahedron",) and inner.name not in POINTED:
                    di = stretch(inner, di, 2 / 3, 1 / 3)
        else:
            low, high = (f(points_of(outer, do), axis=0) for f in (np.min, np.max))
            if inner.name == "triangle":
                di = di | {"top": di["base"] / 2}
            mine = points_of(inner, di)
            share = {("ellipse", "triangle"): (np.sqrt(3) / 2, 3 / 4), ("circle", "triangle"): (np.sqrt(3) / 2, 3 / 4),
                     ("triangle", "ellipse"): (1 / np.sqrt(3), 2 / 3)}.get((outer.name, inner.name), (1, 1))
            span = (high - low) * share / (mine.max(axis=0) - mine.min(axis=0))
            di = stretch(inner, di, *span)
    return inner.grown(di, fit(inner, di, outer, do))


# ---- A group as one shape ---------------------------------------------------

ORDER = ([("left", "first"), ("right", "second")], [("left", "first"), ("middle", "second"), ("right", "third")],
         *([(w, w) for w in ("first", "second", "third", "fourth", "fifth")[:n]] for n in (4, 5)))


class Group(Shape):
    """Built from what a request says about each member; the outer one is first."""

    def __init__(self, members: list[dict], inside: bool):
        self.inside = inside
        self._known: dict[str, tuple] = {}
        self.members = [SHAPES[m["shape"]](m.get("n")) for m in members]
        if len({m.solid for m in self.members}) > 1:
            raise ShapeError("I can't mix flat shapes with solids.")
        if len(self.members) > MOST:
            raise ShapeError(f"I can show up to {MOST} shapes at once.")
        self.solid = self.members[0].solid
        self.rank = self.members[0].rank
        self.told = members
        self.start = self._first_sizes()
        self.names = self._names()
        super().__init__()
        if len(self.dims) > MOST_SLIDERS:
            raise ShapeError("Those have too many sizes to show at once. Try fewer shapes.")

    @property
    def name(self):
        return self.title({})[:1].lower() + self.title({})[1:]

    def _base_name(self, i):
        shape = self.members[i]
        return POLYGONS.get(shape.n or 6, shape.name) if shape.name == "polygon" else shape.name

    def _names(self):
        plain = [self._base_name(i) for i in range(len(self.members))]
        if len(set(plain)) == len(plain):
            return plain
        if self.inside:
            return [f"outer {plain[0]}", *(f"inner {n}" for n in plain[1:])] if len(plain) == 2 else plain
        return [f"{ORDER[len(plain) - 2][i][0]} {n}" for i, n in enumerate(plain)]

    def title(self, d):
        plain = self._base_name(0)
        if not self.inside and len({self._base_name(i) for i in range(len(self.members))}) == 1:
            return f"{('Two', 'Three', 'Four', 'Five')[len(self.members) - 2]} {plain}{'es' if plain[-1] in 'sx' else 's'}"
        if len(self.members) > 3 and not self.inside:
            return f"{('Four', 'Five')[len(self.members) - 4]} {'solids' if self.solid else 'shapes'}"
        names = [n.split(" ", 1)[1] if n.startswith(("outer ", "inner ")) else n for n in self.names]
        joined = " and ".join(names[1:]) if self.inside else ", ".join(names[:-1]) + f" and {names[-1]}"
        title = f"{joined} inside a{'n' if names[0][0] in 'aeiou' else ''} {names[0]}" if self.inside else joined
        return title[:1].upper() + title[1:]

    def _first_sizes(self) -> list[dict]:
        sizes = [shape.requested(told) for shape, told in zip(self.members, self.told)]
        if not self.inside:
            return sizes
        outer, given = self.members[0], [bool({"given", "measures", "sizes"} & set(m)) for m in self.told]
        if not given[0] and any(given[1:]):
            # Only the inner size was said: make the outer one just big enough.
            i = next(i for i in range(1, len(given)) if given[i])
            inner, want = self.members[i], sizes[i]
            if outer.name in WIDE and inner.name in WIDE and inner.name != outer.name:
                now = largest(inner, want, outer, sizes[0])
                high = TALL.get(inner.name, "height")
                sizes[0] = stretch(outer, sizes[0], want[WIDE[inner.name][0]] / now[WIDE[inner.name][0]], want[high] / now[high])
            sizes[0] = outer.grown(sizes[0], (1.6 if inner.name == outer.name else 1.0) / fit(inner, want, outer, sizes[0]))
        for i in range(1, len(sizes)):
            if not given[i] and self.told[i].get("sort"):  # a right triangle stays one
                sizes[i] = self.members[i].grown(sizes[i], fit(self.members[i], sizes[i], outer, sizes[0]))
            elif not given[i]:
                sizes[i] = largest(self.members[i], sizes[i], outer, sizes[0])
                if self.members[i].name == outer.name:
                    sizes[i] = self.members[i].grown(sizes[i], 0.6)
        return sizes

    # -- Sizes, member by member --

    def sizes(self):
        out = {}
        for i, (shape, name, d) in enumerate(zip(self.members, self.names, self.start)):
            for key, dim in shape.dims.items():
                out[f"{LETTERS[i]}{key}"] = Dim(f"{name} {dim.label}".replace(" across", ""), d[key], dim.words, dim.more, dim.less, dim.low, dim.high, dim.step, dim.length)
        return out

    def of(self, i, d) -> dict:
        return {key: d[f"{LETTERS[i]}{key}"] for key in self.members[i].dims}

    def together(self, parts) -> dict:
        return {f"{LETTERS[i]}{key}": v for i, part in enumerate(parts) for key, v in part.items()}

    def each(self, d) -> list[tuple]:
        """(shape, its sizes, where it stands) for every member."""
        return self._remember("each", d, self._each)

    def _remember(self, what, d, work):
        """Drawing one frame asks the same things many times over; work each out once."""
        key = tuple(d.items())
        if self._known.get(what, (None,))[0] != key:
            self._known[what] = key, work(d)
        return self._known[what][1]

    def _each(self, d):
        parts = [self.of(i, d) for i in range(len(self.members))]
        parts = [shape.possible(p) for shape, p in zip(self.members, parts)]
        if self.inside:
            spots = [np.zeros(3 if self.solid else 2), *(place(s, p, self.members[0], parts[0]) for s, p in zip(self.members[1:], parts[1:]))]
            return list(zip(self.members, parts, spots))
        spans = [(points_of(s, p).min(axis=0), points_of(s, p).max(axis=0)) for s, p in zip(self.members, parts)]
        gap = (0.5 if self.solid else 0.18) * max(high[0] - low[0] for low, high in spans)
        spots, at = [], 0.0
        for low, high in spans:
            spots.append(np.array([at - low[0], 0.0] if self.solid else [at - low[0], -low[1]]))
            at += high[0] - low[0] + gap
        if self.solid:  # centred on the axis that turning goes round
            spots = [np.array([x - (at - gap) / 2, 0, 0]) for x, _ in spots]
        return list(zip(self.members, parts, spots))

    def check(self, d):
        parts = [self.of(i, d) for i in range(len(self.members))]
        for shape, part in zip(self.members, parts):
            shape.check(part)
        if self.inside:
            for shape, part, name in zip(self.members[1:], parts[1:], self.names[1:]):
                room = fit(shape, part, self.members[0], parts[0])
                if room < 1 - SNUG:
                    key, dim = next(iter(shape.dims.items())) if shape.name != "polygon" else ("side", shape.dims["side"])
                    if self.solid and "height" in shape.dims and part["height"] > self.members[0].tall(parts[0]) * (1 + SNUG):
                        raise ShapeError(f"The {name} wouldn't fit inside the {self.names[0]}: its height can be at most {show(self.members[0].tall(parts[0]))}.")
                    most = f": with that shape, its {key} can be at most {show(part[key] * room)}" if dim.length else ""
                    raise ShapeError(f"The {name} wouldn't fit inside the {self.names[0]}{most}.")

    def settle(self, old, new, clamp=False):
        """Keep inner shapes filling the outer one as much as before when it changes."""
        if not self.inside:
            return new
        parts, before = ([self.of(i, d) for i in range(len(self.members))] for d in (new, old))
        outer = self.members[0]
        parts[0] = outer.possible(parts[0])
        changed = [not np.allclose(list(a.values()), list(b.values()), rtol=1e-9, atol=1e-12) for a, b in zip(parts, before)]
        if min(v for k, v in parts[0].items() if outer.dims[k].low > 0) <= 0:
            return new  # impossible anyway: check() says so
        for i in range(1, len(parts)):
            shape = self.members[i]
            if changed[0] and not changed[i]:
                filled = 1 / fit(shape, before[i], outer, before[0])
                part = before[i]
                if outer.name in WIDE and shape.name in WIDE:
                    high = TALL.get(outer.name, "height")
                    part = stretch(shape, part, parts[0][WIDE[outer.name][0]] / before[0][WIDE[outer.name][0]], parts[0][high] / before[0][high])
                parts[i] = shape.grown(part, min(filled, 1.0) * fit(shape, part, outer, parts[0]))
            elif clamp and changed[i]:
                parts[i] = shape.possible(parts[i])
                parts[i] = shape.grown(parts[i], min(1.0, fit(shape, parts[i], outer, parts[0])))
        return self.together(parts)

    def possible(self, d):
        return self.together([s.possible(self.of(i, d)) for i, s in enumerate(self.members)])

    def given(self, d, numbers, kind):
        raise ShapeError(f"Which one do you mean, the {' or the '.join(self.names)}?")

    def measures(self):
        return []

    # -- What to write and draw --

    def amount(self, i, d):
        shape, part = self.members[i], self.of(i, d)
        return shape.volume(part) if self.solid else shape.area(part)

    def formulas(self, d):
        lines = []
        for i, (shape, name) in enumerate(zip(self.members, self.names)):
            first = shape.formulas(self.of(i, d))[0]
            lines.append(re.sub(r"\\mathrm\{(?:area|volume)\}", lambda _: rf"\mathrm{{{name}}}".replace(" ", r"\ "), first, count=1))
        return lines[0], lines[1]

    def notes(self, d):
        word = "volume" if self.solid else "area"
        sizes = [self.amount(i, d) for i in range(len(self.members))]
        lines = [f"the {name}'s {word} = {show(size)}" for name, size in zip(self.names[2:], sizes[2:])]
        if self.inside:
            for name, size in zip(self.names[1:], sizes[1:]):
                share = size / sizes[0]
                lines += [f"{name} fills {neat(share)}" if len(sizes) == 2 else f"{name}: {neat(share)}"]
            if len(sizes) == 2:
                lines.append(f"{word} left over = {show(sizes[0] - sizes[1])}")
            elif np.isclose(sum(sizes[1:]), sizes[0]):
                lines.append(f"together, exactly the {self.names[0]}")
            return lines
        if len(sizes) > 3:
            return lines
        big, small = np.argmax(sizes[:2]), np.argmin(sizes[:2])
        if np.isclose(sizes[0], sizes[1]):
            lines.append(f"both have the same {word}" if len(sizes) == 2 else f"first two: same {word}")
        else:
            lines += [f"the {self.names[big]} has", f"{show(sizes[big] / sizes[small])} times the {word}"]
        return lines

    def labels(self, d):
        out, used = [], set()
        for shape, part, at in self.each(d):
            mine = [(latex, np.asarray(p) + at, away) for latex, p, away in shape.labels(part)]
            if self.inside:  # corners' names and repeated letters would only get in the way
                mine = [m for m in mine if m[0] not in "ABC" and m[0].split(" ")[0] not in used]
            out += mine
            used |= {m[0].split(" ")[0] for m in mine}
        return out

    def helpers(self, d):
        lines = []
        for shape, part, at in self.each(d):
            if not (self.inside and self.solid and lines):
                lines += [np.asarray(line, float) + at for line in shape.helpers(part)]
        return lines

    def spread(self, d) -> np.ndarray:
        return self._remember("spread", d, lambda d: np.vstack([points_of(s, p) + at for s, p, at in self.each(d)]))


class FlatGroup(Group, Flat):
    def bounds(self, d):
        return self._remember("bounds", d, lambda d: (self.spread(d).min(axis=0), self.spread(d).max(axis=0)))

    def angles(self, d):
        return [] if self.inside else [tuple(np.asarray(p) + at for p in angle) for shape, part, at in self.each(d) for angle in shape.angles(part)]

    def handles(self, d):
        out = []
        for i, (shape, part, at) in enumerate(self.each(d)):
            for spot, move in shape.handles(part):
                out.append((np.asarray(spot) + at, lambda d, x, y, i=i, move=move, at=at:
                            d | {f"{LETTERS[i]}{k}": v for k, v in move(self.of(i, d), x - at[0], y - at[1]).items()}))
        return out


class SolidGroup(Group, Solid):
    def tall(self, d):
        return float(self.spread(d)[:, 2].max())

    def reach(self, d):
        return float(np.linalg.norm(self.spread(d) - [0, 0, self.tall(d) / 2], axis=1).max())

    def edges(self, d):
        return [edge + at for shape, part, at in self.each(d) for edge in shape.edges(part)]


def make_group(members, inside) -> Group:
    solid = members[0]["shape"] in SOLID
    return (SolidGroup if solid else FlatGroup)(members, inside)


def neat(share: float) -> str:
    """A share as a percentage, with its exact value when that is simple."""
    percent = f"{100 * share:.4g}%"
    for times, write in ((1, lambda f: str(f)), (np.pi, lambda f: f"{f.numerator}/({f.denominator}π)" if f.denominator > 1 else f"{f.numerator}/π"),
                         (1 / np.pi, lambda f: f"{f.numerator if f.numerator > 1 else ''}π" + (f"/{f.denominator}" if f.denominator > 1 else ""))):
        f = Fraction(share * times).limit_denominator(12)
        if f and abs(float(f) - share * times) < 2e-6 and f.numerator <= 12 and f != 1:
            return f"{percent} = {write(f)}"
    return percent


# ---- Reading a request ------------------------------------------------------

WITHIN = r"\b(?:inscribed )?(?:inside(?: of)?|within|into|in)\b|\binscribed\b(?: in)?"
AROUND = r"\b(?:around|surrounding|containing|enclosing|outside(?: of)?|circumscribed(?: (?:about|around))?|that contains|holding)\b"
BESIDE = r"\b(?:next to|beside|alongside|and|plus|vs|versus|compared (?:to|with)|against|with|or|to)\b|,|&"
MANY = {"2": 2, "3": 3, "4": 4, "5": 5, "two": 2, "three": 3, "four": 4, "five": 5}


def find_shapes(s: str) -> list[tuple[int, int, str]]:
    """Every shape named in a sentence, in order."""
    found, left = [], s
    for name, pattern in NAMES:
        for m in list(re.finditer(pattern, left)):
            found.append((m.start(), m.end(), name))
            left = left[:m.start()] + "#" * (m.end() - m.start()) + left[m.end():]
    found.sort()
    merged = []
    for item in found:  # "right-angled triangle" is one shape
        if merged and merged[-1][2] == item[2] == "triangle" and not s[merged[-1][1]:item[0]].strip():
            merged[-1] = (merged[-1][0], item[1], "triangle")
        else:
            merged.append(item)
    return merged


def read_group(s: str) -> dict | None:
    """Two or three shapes and how they go together, or None for anything else."""
    s = re.sub(r"\bwith an? (?:square|circular|round|triangular|rectangular|hexagonal|circle|triangle) (?:base|bottom|top|face|side)\b", " ", s)
    if re.search(ELSEWHERE, re.sub(r"(?<=\d) ?x ?(?=\d)", " by ", s)) or re.search(r"\b(?:turn|change|convert|morph|transform)\b.*\binto\b", s):
        return None
    if re.search(r"\b(?:make|turn|change)\b.*\b(?:it|this|that)\b(?! .*\b(?:inside|around|next)\b)", s):
        return None
    found = find_shapes(s)
    if not found:
        return None
    if len(found) == 1:
        start, end, _ = found[0]
        many = re.search(r"\b([2-5]|two|three|four|five) (?:\w+ )?$", s[:start])
        if many and s[start:end].endswith("s") and not re.search(r"\b(?:with|use|using|sum)\b", s):
            one = read_shape(f"{s[:many.start()]} {s[many.end(1):]}")
            return {"group": [one] * MANY[many[1]], "inside": False} if one else None
        return None
    if len(found) > MOST:
        raise ShapeError(f"I can show up to {MOST} shapes at once.")
    # Cut the words between each pair of names at the word that joins them.
    texts, joins, start = [], [], 0
    for (_, end, _), (after, _, _) in zip(found, found[1:]):
        between = s[end:after]
        joint = next((m for p in (WITHIN, AROUND, BESIDE) for m in reversed(list(re.finditer(p, between)))), None)
        if joint is None:
            return None
        kind = "in" if re.fullmatch(WITHIN, joint[0]) else "around" if re.fullmatch(AROUND, joint[0]) else "with" if joint[0] == "with" else "beside"
        joins.append(kind)
        texts.append(s[start:end + joint.start()])
        start = end + joint.end()
    tail = s[found[-1][1]:]
    last = next((k for k, p in (("in", WITHIN), ("around", AROUND)) if re.search(p, tail)), None)
    texts.append(s[start:])
    if last:  # "a cylinder with a cone inside", "a square with a circle around it"
        texts[-1] = re.sub(rf"(?:{WITHIN}|{AROUND})(?: (?:it|them|that))?", " ", texts[-1])
    shapes = []
    for text in texts:  # "two circles and a square"
        many = re.search(r"\b(\d+|two|three|four|five) (?=(?:\w+ )?\w+(?:s|es)\b)", text)
        many = many if many and find_shapes(text) and text[:find_shapes(text)[0][1]].endswith("s") else None
        if many and int(MANY.get(many[1], many[1])) > MOST:
            raise ShapeError(f"I can show up to {MOST} shapes at once.")
        one = read_shape(text.replace(many[0], " ", 1) if many else text)
        if not one or "shape" not in one:
            return None
        shapes += [one] * (MANY.get(many[1], 1) if many else 1)
    nested = [j for j in joins if j in ("in", "around")]
    if last and nested or len(nested) > 1 and len(shapes) > 2 and not (joins == ["around", "around"]):
        raise ShapeError("I can put shapes inside one other shape, but not nested deeper than that.")
    if last == "in":
        return {"group": shapes, "inside": True}
    if last == "around":
        return {"group": shapes[-1:] + shapes[:-1], "inside": True}
    if joins[-1] == "in" and all(j != "around" for j in joins):
        return {"group": shapes[-1:] + shapes[:-1], "inside": True}
    if joins[0] == "around" and all(j != "in" for j in joins):
        return {"group": shapes, "inside": True}
    if nested:
        raise ShapeError("I can put shapes inside one other shape, or side by side, but not both at once.")
    return {"group": shapes, "inside": False}


POLITE = r"(?:\s|now|please|can you|could you|let's|also|then|and|just)*"


def read_joining(s: str, shape, sizes) -> dict | None:
    """A change to which shapes are on screen: "add a square", "put it inside a cylinder"."""
    group = isinstance(shape, Group)
    members = [{"shape": m.name, "sizes": p} | ({"n": m.n} if m.n else {}) for m, p, _ in shape.each(sizes)] if group \
        else [{"shape": shape.name, "sizes": sizes} | ({"n": shape.n} if shape.n else {})]
    inside = group and shape.inside
    s = f" {s.lower().strip(' .?!')} "
    found = find_shapes(s)
    here = rf"(?:it|this|that|them|these|both|the (?:{'|'.join(p for _, p in plain_names(shape))}|shapes?))"

    if group and re.search(r"\b(?:remove|delete|take away|get rid of|hide|lose|without|drop)\b", s) and not re.search(r"\bsides?\b", s):
        gone = [i for i, words in enumerate(member_words(shape)) if re.search(words, s)]
        if len(gone) == 1:
            left = [m for i, m in enumerate(members) if i != gone[0]]
            return left[0] if len(left) == 1 else {"group": left, "inside": inside and gone[0] != 0}
        if gone or found:
            raise ShapeError(f"Which one do you mean, the {' or the '.join(shape.names)}?")
    if inside and re.fullmatch(rf"{POLITE}(?:put|place|show|move|separate|pull|take|lay)? ?(?:{here})? ?(?:side by side|next to each other|apart|separately|out)?\s*", s) \
            and re.search(r"side by side|next to|apart|separate|\bout\b", s):
        return {"group": members, "inside": False}
    if len(found) != 1:
        return None
    start, end, called = found[0]
    if group and re.match(rf"{POLITE}(?:(?:show|give|draw)(?: me)? |i want )?(?:[2-5]|two|three|four|five) ", s) and (several := read_group(s)):
        return several  # "two circles" asks for two, not for the circle to be doubled
    if group and re.match(rf"{POLITE}(?:(?:show|give|draw)(?: me)? |i want )?an? ", s[:start + 1]) and not re.search(rf"{here}\s*$", s[end:]) \
            and re.search(r"\b(?:with|of)\b|\d", s) and (one := read_shape(s)):
        return one  # "a circle with radius 3" is a new circle
    if m := re.fullmatch(rf"{POLITE}(?:put|place|fit|inscribe|show|draw|move)? ?{here} (?:{WITHIN}) (?:an? |another )(.*)", s):
        new = read_shape(f" {m[1]} ")
        if inside:
            raise ShapeError("I can put shapes inside one other shape, but not nested deeper than that.")
        return {"group": [new, *members], "inside": True} if new else None
    m = re.match(rf"{POLITE}(?:(?:put|place|fit|inscribe|show|draw|add|include|give me|insert|with|and|circumscribe)(?: me)? )?(an?|another|[2-5]|two|three|four|five) ", s)
    if not m:
        return None
    adding = bool(re.search(r"\b(?:put|place|fit|inscribe|add|include|insert|circumscribe|also)\b|^\s*(?:and|with)\b", s))
    tail, verb = s[end:], s[:start]
    size = re.sub(rf"(?:{WITHIN}|{AROUND}|\b(?:next to|beside|alongside|to the (?:left|right)(?: of)?|to|on)\b)(?: {here})?\s*$", " ", tail)
    new = read_shape(f" {re.sub(rf'^{POLITE}(?:put|place|fit|inscribe|show|draw|add|include|insert|circumscribe)?', ' ', verb)}{s[start:end]}{size} ")
    if not new:
        return None
    refers = bool(re.search(rf"\b(?:{here})\s*$", tail))
    if (re.search(WITHIN, tail) or "inscribe" in verb) and (refers or adding):
        if group and not inside:
            raise ShapeError("I can put shapes inside one other shape, or side by side, but not both at once.")
        return {"group": [*members, new], "inside": True}
    if (re.search(AROUND, tail) or "circumscribe" in verb) and (refers or adding):
        if inside:
            raise ShapeError("I can put shapes inside one other shape, but not nested deeper than that.")
        return {"group": [new, *members], "inside": True}
    if adding or (refers and re.search(r"\b(?:next to|beside|alongside)\b", tail)):
        if inside:
            raise ShapeError(f"Do you want that inside or around the others? Try: add a {called} inside")
        many = MANY.get(m[1], 1)
        return {"group": [*members, *[new] * many], "inside": False}
    return None


def plain_names(shape):
    kinds = {m.name for m in shape.members} if isinstance(shape, Group) else {shape.name}
    return [(name, re.sub(r"\?P<\w+>", "?:", pattern)) for name, pattern in NAMES if name in kinds]


def member_words(group: Group) -> list[str]:
    """How people refer to each member."""
    patterns = dict(plain_names(group))
    out = []
    count = len(group.members)
    for i, shape in enumerate(group.members):
        name = f"(?:{patterns[shape.name]})"
        alone = sum(m.name == shape.name for m in group.members) == 1
        if group.inside:
            which = r"(?:outer|outside|big|bigger|larger|large)" if i == 0 else r"(?:inner|inside|small|smaller|little)"
            free = i == 0 or count == 2
        else:
            left, nth = ORDER[count - 2][i]
            which, free = rf"(?:{left}|{nth}|{i + 1}(?:st|nd|rd|th))", True
        other = rf"(?:{name}|shape|one|1|entry)"
        choices = ([rf"{which}(?:[- ]?(?:most|hand))? {other}"] if free else []) + ([name] if alone else [])
        out.append(rf"\b(?:{'|'.join(choices)})")
    return out
