"""What someone asks to have marked on a visual: highlighted parts, points,
boundaries, and a stretch of a graph to focus on.

`read(text, visual)` turns a request into something to do, or None if it's about
something else. `Marks` belongs to one visual and draws over it, in its
coordinates, so everything stays in place as the view or the shape changes.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.integrate import quad

from mathaide import style
from mathaide.analysis import number
from mathaide.edits import N, _number
from mathaide.knobs import _clean
from mathaide.pieces import Eased, Fill, Plane, Stroke, circle, corners, dashes, rectangle, text, text_width
from mathaide.request import RequestError, parse
from mathaide.targets import Target, find_target, highlightable
from mathaide.visuals.spaces import View

MOST = 40


# ---- What can be on a visual ------------------------------------------------

@dataclass(eq=False)
class Highlight:
    target: Target
    colour: str
    phrase: str


@dataclass(eq=False)
class Dot:
    """A point: on the curve above x, or free if it has its own y."""
    x: Eased
    y: Eased | None
    colour: str = "pink"


@dataclass(eq=False)
class Edge:
    """A boundary: a dashed line at one x, or one y."""
    at: Eased
    axis: int = 0
    colour: str = "pink"


@dataclass(eq=False)
class Focus:
    """A stretch of the x axis, with the rest dimmed."""
    a: Eased
    b: Eased
    under: bool = False
    dim: bool = True
    edges: bool = True
    colour: str = "pink"
    before: tuple | None = None  # the view to go back to


@dataclass(eq=False)
class Stretch:
    """Parts of the curve where something holds, such as where it rises."""
    where: str
    a: float = -np.inf
    b: float = np.inf
    colour: str = "pink"


def values_of(mark) -> list[Eased]:
    return [v for v in vars(mark).values() if isinstance(v, Eased)]


class Held:
    """A mark being dragged."""

    def __init__(self, marks, which):
        self.marks, self.which = marks, which

    def drag(self, point):
        mark, part = self.which
        x, y = self.marks.visual.plane.to_maths(point)
        grid = self.marks.grain()
        x, y = round(x / grid) * grid, round(y / grid) * grid
        if isinstance(mark, Dot):
            if mark.y is not None:
                mark.y.target = y
            elif not np.isfinite(self.marks.f(x)):
                return
            mark.x.target = x
        elif isinstance(mark, Edge):
            mark.at.target = (x, y)[mark.axis]
        elif part == "a":
            mark.a.target = min(x, mark.b.target - grid)
        else:
            mark.b.target = max(x, mark.a.target + grid)
        self.marks.changed = True


class Marks:
    def __init__(self, visual):
        self.visual = visual
        self.items: list = []
        self.changed = True
        self.seen = -1
        self.goal = None
        flat = [piece for piece in visual.mobjects]
        self.depth = {id(piece): depth for depth, piece in enumerate(flat)}
        self.top = self.depth[id(visual.heading)] - 0.5
        self.shade = Fill(style.BACKGROUND, 0.62)
        self.regions = {c: Fill(v, 0.42) for c, v in style.COLOURS.items()}
        self.lines = {c: Stroke(v, 3.5) for c, v in style.COLOURS.items()}
        self.curves = {c: Stroke(v, 7) for c, v in style.COLOURS.items()}
        self.dots = {c: Fill(v) for c, v in style.COLOURS.items()}
        self.backs, self.words = Fill(style.PANEL, 0.85), Fill(style.INK)
        self.fixed = [self.shade, *self.regions.values(), *self.lines.values(), *self.curves.values(), *self.dots.values(), self.backs, self.words]
        for i, piece in enumerate(self.fixed):
            piece.set_z_index(self.top + 0.001 * i)
            piece.fix_in_frame()
        self.lit: dict[int, object] = {}  # the piece that draws each highlight
        self._exact: dict = {}

    # -- State, for undo --

    def snapshot(self):
        def copy(mark):
            return replace(mark, **{k: Eased(v.target) for k, v in vars(mark).items() if isinstance(v, Eased)})
        return [copy(m) for m in self.items], self.visual.plane.remember()

    def restore(self, saved):
        self.items, view = saved
        self.goal = None
        self.visual.plane.restore(view)
        self.visual.dirty = self.changed = True

    # -- Which pieces the scene needs --

    @property
    def mobjects(self) -> list:
        """Only what is in use, since every piece costs a little to draw."""
        lights = [m for m in self.items if isinstance(m, Highlight)]
        out = []
        for mark in lights:
            piece = self.lit.get(id(mark))
            if piece is None:
                colour = style.COLOURS[mark.colour]
                piece = Fill(colour, 0.62, outline=2) if mark.target.filled else Stroke(colour, 7)
                piece.fix_in_frame()
                self.lit[id(mark)] = piece
            piece.set_z_index(self.depth.get(id(mark.target.above), self.top - 1) + 0.5)
            out.append(piece)
        self.lit = {id(m): self.lit[id(m)] for m in lights}
        return out + (self.fixed if len(lights) < len(self.items) else [])

    # -- Drawing --

    def f(self, x) -> float:
        return float(self.visual.f(x)[0])

    @property
    def has_curve(self) -> bool:
        return self.visual.uses_function and isinstance(self.visual.plane, Plane)

    def grain(self) -> float:
        """What dragging rounds to: a round number, about two pixels wide."""
        plane = self.visual.plane
        raw = (plane.x1 - plane.x0) / 200
        power = 10.0 ** np.floor(np.log10(raw))
        return next(m * power for m in (1, 2, 5, 10) if m * power >= raw)

    def step(self, dt):
        moving = any([v.step(dt) for mark in self.items for v in values_of(mark)])
        if self.goal is not None:
            self._glide(dt)
        if self.items and (moving or self.changed or self.seen != self.visual.drawings):
            self.redraw()
        self.changed, self.seen = False, self.visual.drawings

    def _glide(self, dt):
        plane = self.visual.plane
        if plane.remember() != self.gliding:  # moved by hand meanwhile
            self.goal = None
            return
        now, goal = np.ravel(plane.remember()), self.goal
        gap = goal - now
        done = np.abs(gap / np.repeat([goal[1] - goal[0], goal[3] - goal[2]], 2)).max() < 2e-3
        now = goal if done else now + gap * (1 - np.exp(-7 * dt))
        plane.look_at(now[:2], now[2:])
        self.gliding = plane.remember()
        self.goal = None if done else goal
        self.visual.dirty = True

    def look(self, xs, ys):
        if isinstance(self.visual.plane, Plane):
            self.goal, self.gliding = np.array([*xs, *ys], float), self.visual.plane.remember()

    def redraw(self):
        for mark, piece in ((m, self.lit.get(id(m))) for m in self.items if isinstance(m, Highlight)):
            if piece is not None:
                try:
                    piece.draw(*mark.target.paths())
                except RequestError:  # what it was on is gone
                    piece.draw()
        if all(isinstance(m, Highlight) for m in self.items):
            return
        plane, reveal = self.visual.plane, self.visual.reveal
        shade, words, backs = [], [], []
        regions, lines, curves, dots = ({c: [] for c in style.COLOURS} for _ in range(4))

        def say(content, at, size=0.22, align="center", width=None):
            points = text(content, at, size, align, width)
            if not len(points):
                return
            low, high = points[:, :2].min(axis=0), points[:, :2].max(axis=0)
            shift = np.array([max(plane.left + 0.12 - low[0], 0) + min(plane.right - 0.12 - high[0], 0),
                              max(plane.bottom + 0.12 - low[1], 0) + min(plane.top - 0.12 - high[1], 0)])
            backs.append(rectangle(low[0] + shift[0] - 0.06, high[0] + shift[0] + 0.06, low[1] + shift[1] - 0.06, high[1] + shift[1] + 0.06))
            words.append(points + [*shift, 0])

        for mark in self.items:
            if isinstance(mark, Edge):
                at = mark.at.value
                low, high = ((plane.x0, plane.x1), (plane.y0, plane.y1))[mark.axis]
                if low <= at <= high:
                    self._edge(lines[mark.colour], at, mark.axis)
                    if mark.axis:
                        say(f"$y$ = {number(mark.at.target)}".replace("-", "−"), (plane.left + 0.45, plane.to_screen(0, at)[0, 1] + 0.1))
                    else:
                        say(f"$x$ = {number(mark.at.target)}".replace("-", "−"), (plane.to_screen(at, 0)[0, 0], plane.bottom + 0.14))
            elif isinstance(mark, Focus):
                self._focus(mark, shade, regions, lines, curves, say)
            elif isinstance(mark, Stretch):
                xs = np.linspace(max(plane.x0, mark.a), min(plane.x1, mark.b), 700)
                if xs[-1] > xs[0]:
                    ys = np.where(self.holds(mark.where, xs), self.visual.f(xs), np.nan)
                    curves[mark.colour] += plane.curve(xs, ys)
            elif isinstance(mark, Dot):
                x = mark.x.value
                y = mark.y.value if mark.y is not None else self.f(x)
                if np.isfinite(y) and plane.shows(x, y):
                    spot = plane.to_screen(x, y)[0]
                    dots[mark.colour].append(circle(spot, 0.11 * min(1, 2 * reveal)))
                    at_y = np.round(mark.y.target if mark.y is not None else self.f(mark.x.target), 9) + 0.0
                    name = (f"({number(mark.x.target)}, {number(at_y)})" if self.visual.kind != "numberline" else number(mark.x.target)).replace("-", "−")
                    # Up and away from the curve, unless that's off the edge.
                    left = mark.y is None and float(self.visual.f.slope(x)[0]) > 1e-6
                    room = text_width(name, 0.22) + 0.3
                    left = left and spot[0] - room > plane.left or spot[0] + room > plane.right
                    say(name, spot + [-0.2 if left else 0.2, 0.14], align="right" if left else "left")
        self.shade.draw(*shade)
        self.backs.draw(*backs)
        self.words.draw(*words)
        for pieces, drawn in ((self.regions, regions), (self.lines, lines), (self.curves, curves), (self.dots, dots)):
            for colour, piece in pieces.items():
                if drawn[colour] or len(piece.get_points()):
                    piece.draw(*drawn[colour])

    def _edge(self, out, at, axis):
        plane = self.visual.plane
        ends = ((at, plane.y0), (at, plane.y1)) if axis == 0 else ((plane.x0, at), (plane.x1, at))
        p, q = plane.to_screen(*np.transpose(ends))
        out.extend(dashes(p, q))

    def _focus(self, mark, shade, regions, lines, curves, say):
        plane = self.visual.plane
        a, b = mark.a.value, mark.b.value
        low, high = np.clip([a, b], plane.x0, plane.x1)
        sa, sb = plane.to_screen([low, high], 0)[:, 0]
        if mark.dim:
            shade += [rectangle(l, r, plane.bottom, plane.top) for l, r in ((plane.left, sa), (sb, plane.right)) if r - l > 1e-3]
        if mark.edges:
            for at in (a, b):
                if plane.x0 <= at <= plane.x1:
                    self._edge(lines[mark.colour], at, 0)
        if not self.has_curve or high - low < 1e-9:
            return
        xs = np.linspace(low, high, 500)
        ys = self.visual.f(xs)
        curves[mark.colour] += plane.curve(xs, ys)
        if mark.under:
            ok = np.isfinite(ys)
            ends = np.flatnonzero(np.diff(np.concatenate([[0], ok.astype(int), [0]])))
            for i, j in zip(ends[0::2], ends[1::2]):
                if j - i > 1:
                    up = plane.to_screen(xs[i:j], plane.clamp_y(ys[i:j]))
                    floor = plane.to_screen(xs[[j - 1, i]], plane.clamp_y(np.zeros(2)))
                    regions[mark.colour].append(corners(np.vstack([up, floor, up[:1]])))
            if (area := self.area(mark.a.target, mark.b.target)) is not None:
                ends = number(mark.a.target), number(mark.b.target)
                say(rf"$\int_{{{ends[0]}}}^{{{ends[1]}}} f(x)\,dx = {number(area, 5)}$", ((sa + sb) / 2, plane.top - 0.5), 0.26)
        if mark.edges:
            for at, side in ((mark.a, "right"), (mark.b, "left")):
                if plane.x0 <= at.value <= plane.x1:
                    say(f"$x$ = {number(at.target)}".replace("-", "−"), (plane.to_screen(at.value, 0)[0, 0], plane.bottom + 0.14))

    def area(self, a, b) -> float | None:
        if (a, b) not in self._exact:
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    found = quad(lambda t: self.visual.f(t)[0], a, b)[0]
                except Exception:
                    found = np.nan
            self._exact = {(a, b): found if np.isfinite(found) else None}
        return self._exact[a, b]

    def holds(self, where, xs) -> np.ndarray:
        """Where the function rises, falls, and so on."""
        ys = self.visual.f(xs)
        with np.errstate(invalid="ignore"):
            if where in ("positive", "negative"):
                return ys > 0 if where == "positive" else ys < 0
            if where in ("rising", "falling"):
                slope = self.visual.f.slope(xs)
                return slope > 0 if where == "rising" else slope < 0
            if where in ("bending up", "bending down"):
                h = 1e-3 * max(1.0, xs[-1] - xs[0])
                bend = self.visual.f(xs + h) - 2 * ys + self.visual.f(xs - h)
                return bend > 1e-9 if where == "bending up" else bend < -1e-9
        return np.isfinite(ys)

    # -- The mouse --

    def grab(self, point):
        plane = self.visual.plane
        if not isinstance(plane, Plane) or not plane.contains(point):
            return None
        for mark in reversed(self.items):
            if isinstance(mark, Dot):
                y = mark.y.value if mark.y is not None else self.f(mark.x.value)
                if np.isfinite(y) and np.hypot(*(plane.to_screen(mark.x.value, y)[0] - point[:2])) < 0.25:
                    return Held(self, (mark, ""))
        for mark in reversed(self.items):
            if isinstance(mark, Edge) and abs(plane.to_screen(mark.at.value, mark.at.value)[0, mark.axis] - point[mark.axis]) < 0.12:
                return Held(self, (mark, ""))
            if isinstance(mark, Focus) and mark.edges:
                for part in "ab":
                    if abs(plane.to_screen(getattr(mark, part).value, 0)[0, 0] - point[0]) < 0.12:
                        return Held(self, (mark, part))
        return None

    # -- Adding --

    def add(self, *marks):
        if len(self.items) + len(marks) > MOST:
            raise RequestError("There's a lot marked already. Try: clear the marks")
        self.items = [*self.items, *marks]
        self.changed = True

    def show(self, xs, ys=()):
        """Widen the view if anything just added is outside it."""
        plane = self.visual.plane
        if not isinstance(plane, Plane):
            return
        view = [list(r) for r in plane.remember()]
        shape = (view[0][1] - view[0][0]) / (view[1][1] - view[1][0])
        moved = False
        for (span, wanted) in zip(view, (xs, ys)):
            wanted = [v for v in wanted if np.isfinite(v)]
            if wanted and (min(wanted) < span[0] or max(wanted) > span[1]):
                low, high = min(span[0], *wanted), max(span[1], *wanted)
                pad = 0.1 * (high - low)
                span[:] = [low - pad if low < span[0] else low, high + pad if high > span[1] else high]
                moved = True
        if not moved:
            return
        if not self.has_curve:  # squares have to stay square
            wide, tall = view[0][1] - view[0][0], view[1][1] - view[1][0]
            k, more = (1, wide / shape - tall) if wide / shape > tall else (0, tall * shape - wide)
            view[k] = [view[k][0] - more / 2, view[k][1] + more / 2]
        self.look(*view)


# ---- Special places on a curve ----------------------------------------------

def special_points(marks: Marks, kind: str, a=None, b=None) -> list[float]:
    """The x of every root, peak and so on in view, or between a and b."""
    plane, f = marks.visual.plane, marks.visual.f
    a, b = plane.x0 if a is None else a, plane.x1 if b is None else b
    if kind == "y-intercept":
        return [0.0] if np.isfinite(marks.f(0.0)) else []
    xs = np.linspace(a, b, 4001)
    gap = xs[1] - xs[0]
    if kind == "root":
        g = lambda t: f(t)
    elif kind in ("maximum", "minimum", "turning point"):
        g = lambda t: f.slope(t)
    else:  # where it stops bending one way and starts bending the other
        h = 1e-3 * max(1.0, b - a)
        g = lambda t: f(np.asarray(t) + h) - 2 * f(t) + f(np.asarray(t) - h)
    ys = np.asarray(g(xs), float)
    biggest = np.nanmax(np.abs(ys[np.isfinite(ys)]), initial=0.0)
    if biggest < 1e-12:
        return []
    out = []
    for i in range(len(xs) - 1):
        p, q = ys[i], ys[i + 1]
        if not (np.isfinite(p) and np.isfinite(q)):
            continue
        if p == 0:
            out.append(xs[i])
        elif p * q < 0:
            low, high = xs[i], xs[i + 1]
            for _ in range(60):
                middle = (low + high) / 2
                value = float(np.atleast_1d(g(middle))[0])
                low, high = (middle, high) if value * p > 0 else (low, middle)
            if abs(float(np.atleast_1d(g(middle))[0])) < 1e-3 * biggest + 1e-6:  # a jump isn't a crossing
                out.append((low + high) / 2)
    if kind == "root":  # one that only touches the axis, like x^2 at 0
        for t in special_points(marks, "turning point", a, b):
            if abs(marks.f(t)) < 1e-9 * max(1.0, np.nanmax(np.abs(np.where(np.isfinite(ys), ys, 0)))) + 1e-12:
                out.append(t)
    if kind in ("maximum", "minimum"):
        side = 3 * gap
        out = [t for t in out if (marks.f(t) - max(marks.f(t - side), marks.f(t + side))) * (1 if kind == "maximum" else -1) >= 0
               and marks.f(t) != marks.f(t + side)] if kind == "maximum" else \
              [t for t in out if marks.f(t) < min(marks.f(t - side), marks.f(t + side))]
    found: list[float] = []
    for t in sorted(out):
        t = float(np.round(t, 6)) + 0.0 if abs(t - np.round(t, 6)) < 1e-8 else float(t)
        if not found or t - found[-1] > 2 * gap:
            found.append(t)
    return found


# ---- Reading requests -------------------------------------------------------

POLITE = r"(?:(?:please|now|then|also|and|just|can you|could you|would you|will you|i want you to|i want to|i'd like to|let's|let us|go ahead and|try to|numero) ?)*"
COLOUR = "(?:" + "|".join(style.COLOURS) + ")"
SAME = {"violet": "purple", "magenta": "pink", "cyan": "blue", "light blue": "blue", "gold": "yellow", "grey": "white", "gray": "white"}
LIGHT = r"(?:highlight|high light|emphasi[sz]e|accentuate|light up|point out|colou?r(?: in)?|trace(?: over| out)?|outline)"
X = r"(?:the )?(?:lines? )?(?:(?:points?|values?|vertical lines?) )?(?:x ?(?:=|equals?|is|equal to|of)? ?)?"
AND = r"(?:,? and |,? to |, ?| through | till | until | & )"
RANGE = rf"(?:(?:only |just |in )?(?:between|from|over|on|in|within|for)(?: the)?(?: interval| range| points?| x values?| values?| part| section)*(?: from| between| where)* )?[\[(]?{X}({N}){AND}{X}({N})[\])]?"
BETWEEN = rf"(?:between|from|over|within)\b[^,]*?{X}{N}{AND}{X}{N}"
POINT = r"(?:points?|dots?|markers?|marks?)"
BOUND = r"(?:boundar(?:y|ies)|bounds?|borders?|barriers?|(?:(?:vertical|horizontal|dashed|dotted|straight) )*(?:lines?|markers?)|limits|edges|walls?|fences?)"
SPECIAL = [("y-intercept", r"y[- ]?intercepts?|(?:where )?(?:it|the (?:curve|graph|function|line)) (?:crosses|meets|hits|cuts) the y[- ]?axis|crosses the y[- ]?axis"),
           ("root", r"roots?|zero(?:s|es)|x[- ]?intercepts?|(?:where )?(?:it|the (?:curve|graph|function|line)) (?:crosses|meets|hits|cuts|touches|equals?|is) (?:the x[- ]?axis|0)|crosses the x[- ]?axis"),
           ("maximum", r"(?:local |absolute |global )?(?:maximum|maxima|max|maximums)(?: points?| values?)?|peaks?|highest points?|crests?"),
           ("minimum", r"(?:local |absolute |global )?(?:minimum|minima|min|minimums)(?: points?| values?)?|valleys?|lowest points?|troughs?"),
           ("turning point", r"turning points?|extrema|extreme (?:points|values)|critical points?|stationary points?|vertex|vertices|(?:peaks|maxima|maximums) and (?:valleys|minima|minimums|troughs)"),
           ("inflection point", r"(?:points? of )?inflections?(?: points?)?|inflexions?(?: points?)?")]
WHERE = [("rising", r"increas\w+|ris\w+|going up|goes up|slop\w+ up\w*|upward|positive slope"), ("falling", r"decreas\w+|fall\w+|going down|goes down|slop\w+ down\w*|downward|negative slope"),
         ("positive", r"positive|above (?:the )?(?:x[- ]?)?(?:axis|0)|greater than 0"), ("negative", r"negative|below (?:the )?(?:x[- ]?)?(?:axis|0)|less than 0"),
         ("bending up", r"concave up\w*|convex|bend\w* up\w*|curv\w+ up\w*"), ("bending down", r"concave down\w*|concave|bend\w* down\w*|curv\w+ down\w*")]
ADD = r"(?:add|put|place|draw|plot|mark|show|drop|set|give|insert|make|create|label|include|locate|find|indicate|pin|pinpoint)(?: me)?(?: in| down| on| up)?"
REMOVE = r"(?:remove|delete|clear|hide|erase|get rid of|take away|take off|wipe|drop|no more|undo|turn off|stop showing|stop)(?: off| away| out)?"
FOCUS = r"(?:focus(?:ing|sed)?(?: in)?|concentrate|zero in|home in|narrow (?:it )?(?:in|down)|isolate|restrict|confine|crop|bound|limit|look (?:only|just)|only look|just look|(?:only|just) (?:show|focus|look|concentrate|want|care about|graph|plot)|(?:show|look at|see|view|graph|plot|draw|use) (?:me )?(?:only|just))"
# Where a second request may begin: "plot x^2 and highlight the curve", "x^2 with boundaries at 1 and 3".
JOINT = re.compile(rf"(?:,? and then |,? then |,? and also |,? and |, | with | but )(?=(?:also |just |only )*(?:{LIGHT}|(?:add|put|place|draw|mark|show|drop|set)(?: me)? (?:a |an |the |some |\w+ )?{POINT}|(?:add|put|place|draw|mark|show|set) (?:a |the |some |\d+ |two )?{BOUND}|(?:focus|shade|zero in|concentrate)|{POINT} (?:at|on)|{BOUND} (?:at|on)|(?:mark|find|show|label) (?:the |its )?(?:root|zero|max|min|peak|turning|vertex|x[- ]intercept|y[- ]intercept|intercept|inflection))\b)")


@dataclass
class Change:
    """Something to do to the marks."""
    kind: str
    colour: str = ""
    phrases: list = field(default_factory=list)
    spots: list = field(default_factory=list)   # (x, y or None)
    special: list = field(default_factory=list)
    range: tuple | None = None
    axis: int = 0
    under: bool = False
    function: object = None
    where: str = ""
    which: str = ""


def tidied(request: str) -> str:
    s = _clean(request)
    s = re.sub(r"\bhigh[- ]light", "highlight", s)
    for said, colour in SAME.items():
        s = re.sub(rf"\b{said}\b", colour, s)
    s = re.sub(r"\bx (?:is|equals)(?: equal to| to)? (?=-?\d)", "x = ", re.sub(r",? please\W*$", "", s.strip()))
    s = re.sub(r"\b(it|that|what|where)'s\b", r"\1 is", s)
    s = re.sub(rf"\bwhere (?:it|the (?:curve|graph|function|line)) (?:equals|is|=|reaches|hits|crosses|meets)(?: to)? (?:y ?= ?)?({N})$", r"at y = \1", s.strip())
    s = re.sub(r"\bequal(?:s| to|s to)?\b(?= -?\d)|\bis equal to\b(?= -?\d)", "=", s)
    s = re.sub(r"\by[- ]?=[- ]?", "y = ", re.sub(r"\bx[- ]?=(?=[- ]?[-\d.])[ ]?", "x = ", s))
    s = re.sub(rf"\b({N}) (?:<=?|≤|is less than|less than) x (?:<=?|≤|is less than|less than) ({N})", r"between x = \1 and x = \2", s)
    s = re.sub(rf"^\s*{POLITE}", " ", s)
    return re.sub(r"\s+", " ", re.sub(r"[?!.]+ ?$", "", s)).strip()


def colour_in(s: str) -> tuple[str, str]:
    """Take "in red" out of a request."""
    m = re.search(rf",? ?\b(?:in|with|using|to|as|into)? ?(?:a |the )?(?:bright |light |dark )?({COLOUR})(?: (?:colou?r|ink|highlight))?$", s)
    return (s[:m.start()].strip(), m[1]) if m else (s, "")


def range_in(s: str) -> tuple[str, tuple | None]:
    m = re.search(rf"\b(?:only |just )?(?:between|from|over|on|in|within|for|to|where)(?: the)?(?: closed| open)?(?: intervals?| ranges?| points?| x values?| values?| parts?| sections?| region| lines?| boundaries)*(?: from| between| where| of)*[ :]*[\[(]?{X}({N}){AND}{X}({N})[\])]?", s)
    if not m:
        return s, None
    a, b = _number(m[1]), _number(m[2])
    if a == b:
        raise RequestError("Those are the same place, so there's nothing between them.")
    return f"{s[:m.start()]} {s[m.end():]}".strip(), (min(a, b), max(a, b))


def numbers_in(s: str) -> tuple[str, list[float]]:
    found = [_number(n) for n in re.findall(N, s)]
    return re.sub(N, " ", s), found


def function_in(s: str):
    """A function named in what's left of a request, or None."""
    s = re.sub(rf"\b(?:the|a|an|only|just|graph|curve|function|parabola|line|under|below|beneath|of|on|in|for|along|area|region|part|section|piece|portion|space|and|above|x[- ]?axis|with|that's|which is|between|from|view|look|zoom|see|show|just|points?|to|at|it|its|where|this|that|me|plot|{FOCUS}|shade|{LIGHT})\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" ,=")
    if not s or not re.search(r"\bx\b|x\^|\d*x\b|sin|cos|tan|log|ln|exp|sqrt", s) or s in ("x", "x ="):
        return None
    try:
        return parse(f"plot {s}").params.get("function")
    except RequestError:
        return None


NEAR = r"(?:(first|second|third|last|left|right)(?:[- ]?most)? )"


def special_in(s: str) -> list[str]:
    bare = re.sub(r"^(?:(?:all|the|its|every|each|any|both|a|an|of|at|on|where) )+", "", s.strip(" ,"))
    bare = re.sub(r" (?:of|on|in|for) (?:the |this |its )?(?:curve|graph|function|parabola|plot|it|line|sine|cosine|.*\bx\b.*)$", "", bare)
    for kind, words in SPECIAL:
        if re.fullmatch(words, bare):
            return ["maximum", "minimum"] if kind == "turning point" and " and " in bare else [kind]
    parts = re.split(r" and (?:the )?|, ?(?:the )?", bare)
    if len(parts) > 1:
        kinds = [k for part in parts for k in special_in(part)]
        return kinds if len(kinds) >= len(parts) else []
    return []


def read(request: str) -> Change | None:
    """What a request asks to have marked, before knowing what's on screen."""
    s = tidied(request)
    if not s:
        return None
    # -- Taking things away --
    if m := re.fullmatch(rf"(?:{REMOVE}|un-?|de-?) ?(?:of )?(?:all (?:of )?)?(?:the |my |that |this |those |these |any |every )?(?:(last|first|second|left|right) )?(highlight(?:s|ing|er|ed)?|{POINT}|{BOUND}|focus(?:ing)?|shad(?:ed?|ing)(?: (?:area|region|part))?|annotations|annotation)(?: (?:from|on|off|of|around|at|for) (.*?))?(?: please)?", s):
        said, rest = m[2], (m[3] or "")
        kind = "highlight" if said.startswith("highlight") else "focus" if said.startswith("focus") or said.startswith("shad") else "all" if said.startswith("annot") or said.startswith("mark") and not said.startswith("marker") else \
            "point" if re.fullmatch(POINT, said) else "boundary"
        spots = numbers_in(re.sub(r"[xy] =", " ", rest))[1]
        return Change("remove", special=[kind], spots=[(v, None) for v in spots], phrases=[rest] if rest and not spots else [], which=m[1] or "")
    if m := re.fullmatch(r"(?:un-?highlight|de-?highlight|stop highlighting|don't highlight)(?: (.*))?", s):
        rest = m[1] or ""
        return Change("remove", special=["highlight"], phrases=[] if rest in ("", "it", "that", "everything", "all") else [rest])
    if re.fullmatch(r"un-?focus|(?:stop|quit|leave|end|exit) focus\w*|(?:show|see|back to|go back to|look at|view|zoom (?:back )?out to)(?: me)? (?:the )?(?:whole|entire|full|rest of the|complete|all of the) ?(?:graph|function|curve|thing|picture|view|plot|it)?(?: again)?|show (?:everything|all of it)(?: again)?", s):
        return Change("remove", special=["focus"], which="maybe")
    # -- The colour of what's there --
    if m := re.fullmatch(rf"(?:change|make|turn|set|switch) (?:the |that |this |my )?(?:colou?r of )?(?:the )?(highlight(?:s|ing)?|{POINT}|{BOUND}|shading|focus)(?:'?s? colou?r)?(?: to| into)? ({COLOUR})", s):
        said = m[1]
        kind = "highlight" if said.startswith("highlight") else "focus" if said[:4] in ("shad", "focu") else "point" if re.fullmatch(POINT, said) else "boundary"
        return Change("recolour", colour=m[2], special=[kind])
    # -- Moving a mark --
    if m := re.fullmatch(rf"(?:move|shift|slide|change|drag|put|push|pull|set) (?:the |my |that )?(?:(last|first|second|left|right|upper|lower|top|bottom)(?:[- ]?hand)? )?({POINT}|{BOUND})(?: (?:at|from) {X}({N}))? (?:over )?(?:to|at) (?:[xy] = )?{X}({N})", s):
        return Change("move", special=["point" if re.fullmatch(POINT, m[2]) else "boundary"], which=m[1] or "", spots=[(_number(m[3]) if m[3] else None, _number(m[4]))])
    # -- A stretch of the graph --
    if re.match(rf"(?:{FOCUS}|shade(?: in)?|fill(?: in)?|{LIGHT}|mark|show(?: me)?|look at|zoom in)\b", s):
        coloured, colour = colour_in(s)
        rest, span = range_in(coloured)
        under = bool(re.search(r"\b(?:under|underneath|below|beneath|area|region between)\b", rest)) and not re.search(r"\bbelow (?:the )?x[- ]?axis|below 0", rest)
        verb = "focus" if re.match(FOCUS + r"\b", s) else "shade" if re.match(r"shade|fill", s) else "light" if re.match(LIGHT + r"\b", s) else ""
        if span and not verb and re.fullmatch(r"(?:look at|zoom in|show(?: me)?|mark)(?: (?:on|to|at|the|x|part|section|piece|bit|stretch|of|curve|graph|function|it|just|only|region|area|under|below))*\s*", rest):
            verb = "focus"
        if span and verb != "focus" and re.search(r"\bregion\b", rest):
            under = True
        if span and verb == "shade" and re.fullmatch(r"(?:shade|fill)(?: in)?\s*", rest):
            under, rest = True, "area"
        if span and verb == "light" and re.fullmatch(LIGHT + r"\s*", rest):
            rest = "part"
        about = r"(?:curve|graph|function|parabola|line|area|region|part|section|piece|portion|segment|space|it|under|below|beneath|x|sine|cosine|interval|range|plot|points?|between)"
        if span and verb and (verb == "focus" or under or re.search(rf"\b{about}\b", rest) or function_in(rest) is not None):
            return Change("focus" if verb == "focus" else "stretch", colour, range=span, under=under, function=function_in(rest))
        if verb in ("shade", "light") and under and re.search(r"\b(?:curve|graph|function|parabola|it)\b", rest):
            return Change("stretch", colour, under=True, function=function_in(rest))
        if verb == "focus" and (kinds := special_in(re.sub(rf"^{FOCUS} (?:in )?(?:on|at|around) ", "", coloured))):
            return Change("closer", colour, special=kinds)
    # -- Points and boundaries --
    coloured, colour = colour_in(s)
    if m := re.fullmatch(rf"(?:{ADD} )?(?:(?:in|on|at) )?(?:a |an |the |some |another |two |more |new |\d+ |other |(?P<early>{COLOUR}) )*(?P<what>{BOUND})(?: lines?| markers?)?(?: (?P<rest>.*))?", coloured):
        rest = (m["rest"] or "").strip()
        told = re.match(rf"{ADD}\b", coloured)
        axis = 1 if re.search(r"\by =|\bhorizontal|\by[- ]", coloured) and not re.search(r"\bx =", coloured) else 0
        lines_only = re.fullmatch(r"(?:straight |dashed |dotted )*(?:lines?|edges|limits)", m["what"])
        left, found = numbers_in(re.sub(r"[xy] =", " ", rest))
        left = re.sub(r"\b(?:at|on|between|from|to|and|the|points?|x|y|values?|lines?|with|around|is|both|sides?|of|curve|graph|function|it|also|for|where|in)\b|[,()\[\]]", " ", left).strip()
        if not left and (found or (told and not rest and not lines_only)) and (told or found) and not (lines_only and not re.search(r"[xy] =|vertical|horizontal", coloured)):
            return Change("boundary", colour or m["early"] or "", spots=[(v, None) for v in found], axis=axis)
        rest2, span = range_in(rest)
        if span and (func := function_in(rest2)) is not None:
            return Change("boundary", colour, spots=[(v, None) for v in span], function=func)
    if m := re.fullmatch(rf"(?:{ADD} )?(?:a |an |the |some |another |more |new |\d+ |all |(?P<early>{COLOUR}) )*{POINT}(?: (?P<rest>.*))?|(?P<bare>{ADD}|where (?:is|are)|what (?:is|are)|{LIGHT}) (?P<spot>.*)", coloured):
        rest = (m["rest"] if m["bare"] is None else m["spot"]) or ""
        colour = colour or m["early"] or ""
        told = m["bare"] is None and bool(re.match(rf"{ADD}\b", coloured))
        rest, span = (rest, None) if m["bare"] is None and not re.search(r"\b(?:max|min|root|zero|peak|turn|inter)", rest) else range_in(rest)
        named = re.sub(r"^(?:at|on|where|for|to show|showing|of) ", "", rest)
        near = re.match(rf"(?:the )?{NEAR}(?=max|min|root|zero|peak|turn|inter|x[- ]|valley|trough|local|inflec)", named)
        if kinds := special_in(named[near.end():] if near else named):
            tail = re.search(r" (?:of|on|in|for) (.*)$", rest)
            return Change("point", colour, phrases=[named], special=kinds, range=span, which=near[1] if near else "", function=function_in(tail[1]) if tail else None)
        pairs = [(_number(a), _number(b)) for a, b in re.findall(rf"\(({N}) ?, ?({N})\)", rest)]
        if both := re.search(rf"x = ({N}),? (?:and )?y = ({N})", rest):
            pairs.append((_number(both[1]), _number(both[2])))
        body = re.sub(rf"\({N} ?, ?{N}\)|x = {N},? (?:and )?y = {N}", " ", rest)
        if m["bare"] is not None and not re.match(rf"(?:the )?(?:{POINT} )?(?:at |on |where )?(?:[xy] = |\()", rest):
            pairs, body = [], None
        if body is not None and re.search(r"(?:^| )(?:at|on|where|to|for|=|and|,|\d|$)", body):
            level = bool(re.search(r"\by =", body)) and not pairs
            left, found = numbers_in(re.sub(r"[xy] =", " ", body))
            func = function_in(left)
            left = re.sub(r"\b(?:at|on|and|the|points?|x|y|values?|where|to|of|curve|graph|function|it|its|line|coordinates?|position|for|also|is|with|in|parabola|plane|grid|both)\b|[,()]", " ", left).strip()
            if (not left or func is not None) and (found or pairs):
                if level:
                    return Change("level", colour, spots=[(v, None) for v in found], function=func)
                return Change("point", colour, spots=pairs + [(v, None) for v in found], function=func)
            if not left and told and not found and re.fullmatch(r"(?:(?:on|to|in|at) (?:the |it|its )?(?:curve|graph|function|it|line|parabola|plot)?)?", body.strip()):
                return Change("point", colour)
            if told and not found and not pairs and re.match(r"(?:at|on) ", rest):  # "add a point at the centre"
                return Change("highlight", colour, phrases=[named], which="maybe")
    # -- Highlighting --
    if m := re.fullmatch(rf"{LIGHT}(?: (.*))?", coloured):
        phrase = m[1] or ""
        found_where = re.fullmatch(r"(?:the )?(?:parts?|sections?|places?|pieces?|regions?|curve|graph|function|intervals?)?(?: of (?:the )?(?:curve|graph|function|line))?(?: ?(?:where|that|which|when))?(?: ?(?:it|the (?:curve|graph|function)))?(?: ?(?:is|it's|are))? ?(.*?)(?: (?:parts?|sections?|pieces?|intervals?))?", phrase)
        for name, words in WHERE:
            if found_where and re.fullmatch(words, found_where[1]) and "volume" not in phrase:
                return Change("where", colour, where=name)
        return Change("highlight", colour, phrases=[phrase])
    if m := re.fullmatch(rf"(?:make|turn|paint|change|show|draw|set|put)(?: me)? (?:the colou?r of )?(.+?)(?:'s? colou?r)?(?: (?:to|in|into|be|as))? ({COLOUR})", s):
        return Change("highlight", m[2], phrases=[m[1]], which="maybe")
    if m := re.fullmatch(rf"{FOCUS} (?:on|in on|upon) (.+)", coloured):
        return Change("highlight", colour, phrases=[m[1]], which="maybe")
    return None


# ---- Carrying them out ------------------------------------------------------

def tied(visual) -> bool:
    """Whether adding "a point" would mean adding it to the data."""
    return visual.kind in ("data", "sampling", "scatter")


class Editor:
    """Applies one change to a visual's marks; returns notes, or None if it isn't for marks after all."""

    def __init__(self, visual, marks: Marks, change: Change):
        self.visual, self.marks, self.change = visual, marks, change
        self.colour = change.colour or "pink"

    def run(self) -> list[str] | None:
        return getattr(self, self.change.kind)()

    def flat(self, what):
        if isinstance(self.visual.plane, View):
            raise RequestError(f"I can add {what} to flat graphs, not in 3D. {parts_of(self.visual, "You can highlight parts of this, though: ")}")

    def defined(self, x):
        if not np.isfinite(self.marks.f(x)):
            raise RequestError(f"That function isn't defined at x = {x:g}.")

    # -- Highlights --

    def highlight(self):
        c, notes, new = self.change, [], []
        for phrase in c.phrases:
            for one, target in self.resolve(phrase):
                if target is None:
                    if c.which == "maybe":
                        return None
                    raise RequestError(f"I can't find “{one}” to highlight here. {parts_of(self.visual, "Try: ")}")
                if not target.paths() and self.visual.reveal > 0.5:
                    raise RequestError(f"The {target.name} isn't showing right now.")
                new.append(Highlight(target, self.colour, one))
                notes.append(f"{target.name} highlighted in {self.colour}")
        names = {m.target.name for m in new}
        self.marks.items = [m for m in self.marks.items if not (isinstance(m, Highlight) and m.target.name in names)]
        self.marks.add(*new)
        return notes

    def resolve(self, phrase):
        """(phrase, target) for each thing named; "the radius and the circumference" is two."""
        last = next((m for m in reversed(self.marks.items) if isinstance(m, Highlight)), None)
        phrase = re.sub(r"^(?:me )?(?:where )?", "", phrase).strip()
        if phrase in ("it", "this", "that") and last:
            return [(phrase, last.target)]
        if phrase in ("", "it", "this", "that", "something", "a part", "part of it"):
            from mathaide.targets import targets
            return [(phrase, next(t for t in targets(self.visual) if t.name))]
        whole = find_target(self.visual, phrase)
        parts = re.split(r",? and (?:the )?|, ?(?:the )?", phrase)
        if whole is not None or len(parts) < 2:
            return [(phrase, whole)]
        # "the circle's radius and circumference": the owner carries over
        owner = re.match(r"(?:the )?(.+?'s) ", parts[0])
        tail = re.search(r" (?:of|on) (?:the )?\S+(?: \S+)?$", parts[-1])
        out = []
        for part in parts:
            tries = [part, *([f"{owner[1]} {part}"] if owner else []), *([part + tail[0]] if tail else [])]
            found = None
            for one in tries:
                try:
                    found = found or find_target(self.visual, one)
                    if found is not None and not found.name:
                        found = None
                except RequestError:
                    pass
            out.append((part, found or find_target(self.visual, part)))
        return out

    def where(self):
        if not self.marks.has_curve:
            return None
        xs = self.visual.plane.samples()
        if not self.marks.holds(self.change.where, xs).any():
            raise RequestError(f"None of the curve in view is {self.change.where}.")
        self.marks.add(Stretch(self.change.where, colour=self.colour))
        return [f"where it's {self.change.where} highlighted"]

    # -- Points --

    def point(self):
        c, marks = self.change, self.marks
        if c.special and not marks.has_curve:  # "the vertices" of a cube, say
            c.which = "maybe"
            return self.highlight()
        if tied(self.visual):
            return None
        self.flat("points")
        spots = list(c.spots)
        for kind in c.special:
            found = special_points(marks, kind, *(c.range or ()))
            if not found and len(c.special) == 1:
                raise RequestError(f"I don't see any {kind} {'there' if c.range else 'in view'}.")
            if c.which:
                i = {"last": -1, "right": -1, "second": 1, "third": 2}.get(c.which, 0)
                found = found[i:][:1] if i >= 0 else found[-1:]
            spots += [(v, None) for v in found]
        if not spots and not c.special:
            if not marks.has_curve:
                raise RequestError("Where? Say, for example, add a point at (1, 2).")
            plane = self.visual.plane
            taken = [m.x.target for m in marks.items if isinstance(m, Dot)]
            tries = plane.x0 + (plane.x1 - plane.x0) * np.array([0.6, 0.4, 0.75, 0.25, 0.5, 0.85, 0.15])
            free = [v for v in tries if np.isfinite(marks.f(v)) and plane.shows(v, marks.f(v)) and all(abs(v - t) > 0.05 * (plane.x1 - plane.x0) for t in taken)]
            if not free:
                raise RequestError("Where? Say, for example, add a point at x = 2.")
            grid = 10 * marks.grain()
            spots = [(round(free[0] / grid) * grid, None)]
        if len(spots) > 24:
            raise RequestError(f"That's {len(spots)} points in view. Zoom in first.")
        new = []
        for x, y in spots:
            if y is None:
                if not marks.has_curve:
                    raise RequestError("I need both coordinates here. Say, for example, add a point at (1, 2).")
                self.defined(x)
            new.append(Dot(Eased(x), None if y is None else Eased(y), self.colour))
        marks.add(*new)
        marks.show([x for x, _ in spots], [y if y is not None else marks.f(x) for x, y in spots])
        return [f"point at ({x:.4g}, {(y if y is not None else marks.f(x)):.4g})" for x, y in spots]

    def closer(self):
        """ "Focus on the minimum": mark it and move in."""
        if not self.marks.has_curve:
            return self.highlight()
        plane = self.visual.plane
        wide, tall = plane.x1 - plane.x0, plane.y1 - plane.y0
        notes = self.point()
        x = self.marks.items[-len(notes)].x.target
        y = self.marks.f(x)
        self.marks.look((x - wide / 6, x + wide / 6), (y - tall / 6, y + tall / 6))
        return notes

    def level(self):
        """Points where the curve reaches a height."""
        marks = self.marks
        if not marks.has_curve:
            return None
        plane, out = self.visual.plane, []
        for height, _ in self.change.spots:
            xs = np.linspace(plane.x0, plane.x1, 4001)
            gap = self.visual.f(xs) - height
            for i in np.flatnonzero(np.isfinite(gap[:-1]) & np.isfinite(gap[1:]) & (gap[:-1] * gap[1:] <= 0) & (gap[:-1] != 0)):
                low, high = xs[i], xs[i + 1]
                for _ in range(60):
                    middle = (low + high) / 2
                    low, high = (middle, high) if (marks.f(middle) - height) * gap[i] > 0 else (low, middle)
                if abs(marks.f(low) - height) < 1e-6 * max(1, abs(height)):
                    out.append(float(np.round(low, 9)) + 0.0)
        if not out:
            raise RequestError(f"The curve doesn't reach y = {self.change.spots[0][0]:g} in view.")
        self.change.spots = [(v, None) for v in out]
        return self.point()

    # -- Boundaries --

    def boundary(self):
        self.flat("boundaries")
        plane, c = self.visual.plane, self.change
        spots = [v for v, _ in c.spots]
        if not spots:
            low, high = ((plane.x0, plane.x1), (plane.y0, plane.y1))[c.axis]
            grid = 10 * self.marks.grain()
            spots = [round((low + share * (high - low)) / grid) * grid for share in (0.3, 0.7)]
        self.marks.add(*(Edge(Eased(v), c.axis, self.colour) for v in spots))
        self.marks.show(*((spots, ()) if c.axis == 0 else ((), spots)))
        return [f"boundary at {'xy'[c.axis]} = {v:.4g}" for v in spots]

    # -- A stretch of the graph --

    def focus(self, dim=True):
        self.flat("boundaries")
        visual, marks, c = self.visual, self.marks, self.change
        a, b = c.range or self.usual()
        if c.under and not marks.has_curve:
            return None
        if marks.has_curve and not np.isfinite(visual.f(np.linspace(a, b, 200))).any():
            raise RequestError(f"That function isn't defined between {a:g} and {b:g}.")
        old = next((m for m in marks.items if isinstance(m, Focus) and m.dim), None)
        mark = Focus(Eased(a), Eased(b), c.under, dim, dim or c.under, self.colour)
        if dim:
            mark.before = old.before if old else visual.plane.remember()
            marks.items = [m for m in marks.items if m is not old]
        marks.add(mark)
        xs = np.linspace(a, b, 400)
        ys = visual.f(xs) if marks.has_curve else np.array(visual.plane.remember()[1])
        ys = ys[np.isfinite(ys)]
        if dim and marks.has_curve:
            low, high = ys.min(), ys.max()
            near = np.nanmedian(np.abs(ys))
            low, high = max(low, -50 * near - 10), min(high, 50 * near + 10)  # a pole shouldn't flatten the rest
            if c.under:
                low, high = min(low, 0.0), max(high, 0.0)
            tall = max(high - low, 0.2 * (b - a))
            marks.look((a - 0.35 * (b - a), b + 0.35 * (b - a)), (low - 0.18 * tall, high + (0.38 if c.under else 0.18) * tall))
        else:
            marks.show([a, b], ys if dim is False and marks.has_curve and np.ptp(ys) < 1e3 else ())
        return [f"{'focused on' if dim else 'highlighted'} x from {a:.4g} to {b:.4g}{', with the area under it' if c.under else ''}"]

    def stretch(self):
        if not self.marks.has_curve:
            return None
        return self.focus(dim=False)

    def usual(self):
        if self.visual.kind == "riemann":
            return self.visual.start.target, self.visual.end.target
        plane = self.visual.plane
        return plane.x0, plane.x1

    # -- Changing what's there --

    KINDS = {"highlight": (Highlight, Stretch), "point": (Dot,), "boundary": (Edge, Focus), "focus": (Focus,), "all": (Highlight, Stretch, Dot, Edge, Focus)}

    def mine(self):
        return [m for m in self.marks.items if isinstance(m, self.KINDS[self.change.special[0]])]

    def remove(self):
        c, marks = self.change, self.marks
        found = self.mine()
        if c.special == ["highlight"]:
            found += [m for m in marks.items if isinstance(m, Focus) and not m.dim]
        if not found:
            if c.which == "maybe" or c.special != ["highlight"]:
                return None  # perhaps it means something to the visual itself
            raise RequestError("Nothing is highlighted.")
        if c.phrases:
            phrase = c.phrases[0]
            target = find_target(self.visual, phrase)
            names = {target.name} if target else set()
            keep = [m for m in found if isinstance(m, Highlight) and (m.target.name in names or m.phrase == phrase)]
            if not keep:
                if c.special == ["highlight"]:
                    raise RequestError(f"“{phrase}” isn't highlighted.")
                return None
            found = keep
        elif c.spots:
            wanted = [v for v, _ in c.spots]
            found = [m for m in found if any(np.isclose(e.target, v, atol=1e-6) for v in wanted for e in values_of(m))]
            if not found:
                raise RequestError(f"There's nothing marked at {wanted[0]:g}.")
        elif c.which in ("last", "first", "second", "left", "right"):
            place = lambda m: next(iter(values_of(m))).target if values_of(m) else 0
            ranked = sorted(found, key=place) if c.which in ("left", "right") else found
            i = {"last": -1, "right": -1, "second": 1}.get(c.which, 0)
            found = ranked[i:][:1] if i >= 0 else ranked[-1:]
        gone = next((m for m in found if isinstance(m, Focus) and m.dim), None)
        marks.items = [m for m in marks.items if m not in found]
        if gone and gone.before:
            marks.look(*gone.before)
        marks.changed = True
        return [f"{len(found)} removed"]

    def recolour(self):
        found = self.mine()
        if not found:
            return None
        new = [replace(m, colour=self.change.colour) for m in found]
        self.marks.items = [new[found.index(m)] if m in found else m for m in self.marks.items]
        self.marks.changed = True
        return [f"now {self.change.colour}"]

    def move(self):
        c, found = self.change, self.mine()
        where, to = c.spots[0]
        own = not (tied(self.visual) or self.visual.kind in ("tangent", "taylor", "limit", "riemann", "fourier"))
        if not found or (where is None and not own):
            return None  # the visual has a point or an end of its own
        handles = [(m, v) for m in found for v in ([m.x] if isinstance(m, Dot) else values_of(m))]
        if where is not None:
            handles = [h for h in handles if np.isclose(h[1].target, where, atol=1e-6)]
            if not handles:
                raise RequestError(f"There's nothing marked at {where:g}.")
        elif c.which:
            if c.which in ("left", "right", "lower", "upper", "bottom", "top"):
                handles.sort(key=lambda h: h[1].target)
            i = {"last": -1, "right": -1, "upper": -1, "top": -1, "second": 1}.get(c.which, 0)
            handles = handles[i:][:1] if i >= 0 else handles[-1:]
        if len(handles) > 1:
            raise RequestError("Which one? Say, for example, move the point at 2 to 3.")
        mark, value = handles[0]
        if isinstance(mark, Dot) and mark.y is None:
            self.defined(to)
        if isinstance(mark, Focus) and ((value is mark.a and to >= mark.b.target) or (value is mark.b and to <= mark.a.target)):
            raise RequestError("The left boundary has to stay to the left of the right one.")
        value.target = to
        self.marks.changed = True
        if getattr(mark, "axis", 0) == 1:
            self.marks.show((), [to])
        else:
            self.marks.show([to], [self.marks.f(to)] if isinstance(mark, Dot) and mark.y is None else ())
        return [f"moved to {to:g}"]


def parts_of(visual, opening: str) -> str:
    names = highlightable(visual)
    return f"{opening}{names}." if names else "This one has no parts to highlight."


def split(request: str) -> tuple[str, str] | None:
    """Two requests in one, if the second is about marks: "plot x^2 and highlight the curve"."""
    for m in JOINT.finditer(request.lower()):
        first, second = request[:m.start()].strip(), request[m.end():].strip()
        second = re.sub(r"^(?:(?:also|just|only) )+", "", second, flags=re.I)
        if re.search(r"number ?line", first.lower()) and re.match(POINT, second.lower()):
            continue  # those points are what it's of
        if first and re.search(r"[a-z]{2}|x", tidied(first)) and read(second):
            return first, second
    return None
