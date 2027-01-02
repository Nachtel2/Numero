"""Combinatorics: every way to do something, laid out so it can be counted.

Each visual describes its picture once, in maths units, on a `Sheet`; the picture is
then only moved and revealed, so big ones stay quick. To add one, subclass Counting (or
Gallery, for a page of small pictures) and list it in COUNTING at the bottom.
"""
from __future__ import annotations

import re
import textwrap
from math import comb, factorial, perm

import numpy as np

from mathaide import counting as ways, dividers, style, venn
from mathaide.counting import MOST, listing
from mathaide.edits import N
from mathaide.growing import keep_all_but, read_change
from mathaide.knobs import Knob
from mathaide.linked import Variable
from mathaide.pieces import Choice, Eased, Fill, Slider, Stroke, arrow, circle, corners, dashes, join, rectangle, surround, text, text_width
from mathaide.request import RequestError
from mathaide.visuals.chance import set_slider
from mathaide.visuals.charts import Chart, flat_plane_ratio
from mathaide.visuals.graphs import Runner

LAYERS = {  # everything a picture can be made of, from the back to the front
    "back": lambda: Fill(style.GRID), "wash": lambda: Fill(style.MAIN, 0.25), "lines": lambda: Stroke(style.AXIS, 2), "main": lambda: Stroke(style.MAIN, 3.5),
    "gold": lambda: Stroke(style.ACCENT, 6), "red": lambda: Stroke(style.HANDLE, 5), "violet": lambda: Stroke(style.THIRD, 5), "good": lambda: Stroke(style.GOOD, 5),
    **{f"c{i}": (lambda c=c: Fill(c)) for i, c in enumerate(style.PALETTE)},
    "dark": lambda: Fill(style.BACKGROUND), "ink": lambda: Fill(style.INK), "muted": lambda: Fill(style.MUTED), "yellow": lambda: Fill(style.ACCENT),
}


def big(n: int) -> str:
    """A whole number with commas, or in powers of ten when it's very long."""
    if n < 10**15:
        return f"{n:,}".replace(",", "{,}")
    power = len(str(n)) - 1
    return rf"{n / 10**power:.3f} \times 10^{{{power}}}"


def said_as(n: int) -> str:
    return f"{n:,}" if n < 10**15 else f"${big(n)}$"


def letter(i: int, n: int) -> str:
    return chr(65 + i) if n <= 10 else str(i + 1)


class Sheet:
    """A picture in maths units. Each part belongs to a numbered item, and items appear in order."""

    def __init__(self):
        self.parts: dict[str, list] = {}

    def add(self, layer: str, item: float, *paths):
        self.parts.setdefault(layer, []).extend((item, p) for p in paths if len(p) > 2)

    def finish(self):
        """Points per layer, with where each part ends and the item it belongs to."""
        self.points, self.ends, self.items = {}, {}, {}
        for layer, parts in self.parts.items():
            parts.sort(key=lambda part: part[0])
            self.points[layer] = join([p for _, p in parts])
            sizes = np.array([len(p) for _, p in parts])
            self.ends[layer] = np.cumsum(sizes + 1) - 1  # each path after the first adds one point
            self.items[layer] = np.array([item for item, _ in parts])
        return self


class Tap:
    """A press on the picture: it picks something out if let go there, and moves the view if dragged."""

    def __init__(self, visual, point):
        self.visual, self.start, self.last, self.moved = visual, np.array(point[:2]), np.array(point[:2]), False

    def drag(self, point):
        now = np.array(point[:2])
        self.moved = self.moved or np.hypot(*(now - self.start)) > 0.06
        if self.moved:
            self.visual.plane.pan(*(now - self.last))
        self.last = now

    def release(self):
        if not self.moved:
            self.visual.tapped(self.start)


class Counting(Chart):
    kind = "counting"
    subjects = {"about"}
    across = up = False
    snug = (0.97, 0.97)
    about = ""
    # key, label, start, least, most, words for it, name
    dials: tuple = ()
    # key, label, {shown: value}, start, ((words, value, note), ...)
    options: tuple = ()
    uses = "back wash lines main gold red violet good c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 dark ink muted yellow".split()
    parts_called: tuple = ()  # (name, words, layers, whether they're coloured in), for highlighting
    examples = [dict(about="choose"), dict(about="choose", order="no"), *(dict(about=a) for a in ("pascal", "table", "groups", "catalan", "paths", "stars", "hanoi", "tree", "derangements", "partitions", "binomial", "subsets", "overlap",
                                        "pigeons", "handshakes", "birthday", "letters", "tilings", "queens", "change", "poker"))]

    def setup(self, params):
        self.layers = {name: LAYERS[name]() for name in self.uses}
        self.glow = Fill(style.ACCENT, 0.3, outline=3)
        self.mask = Fill(style.BACKGROUND).draw(*surround(style.PLOT))
        self.over = [self.glow, *self.layers.values(), self.mask]
        self.sheet, self.drafted, self.shown, self.painted = None, None, Eased(0.0, 5.0), None
        self.eased = [self.shown]
        self.boxes = np.zeros((0, 4))  # left, right, bottom, top of whatever can be clicked
        self.chosen: int | None = None
        self.d = {key: Slider(label, start, low, high, 1, lambda v: f"{v:.0f}") for key, label, start, low, high, *_ in self.dials}
        self.o = {key: Choice(label, shown, start) for key, label, shown, start, _ in self.options}
        self.controls = [*self.d.values(), *self.o.values(), *self.extra_controls()]
        self.update(params)
        self.draft()

    def extra_controls(self) -> list:
        return []

    def v(self, key: str) -> int:
        return int(round(self.d[key].target))

    def update(self, params):
        self.accept(params, "about", *self.d, *self.o, *self.also)
        for key, label, start, low, high, words, name in self.dials:
            if key in params:
                if not low <= params[key] <= high:
                    raise RequestError(f"The {name} can be {low} to {high} here.")
                set_slider(self.d[key], params[key])
        for key, control in self.o.items():
            if key in params:
                control.set(params[key])
                control.draw()
        self.settle()

    also: tuple = ()  # settings that aren't controls

    def settle(self):
        """Keep the controls in step with each other."""

    def limit(self, key: str, high: int):
        """Change how far a slider goes."""
        slider = self.d[key]
        if slider.high != high:
            slider.high = float(high)
            slider.target = min(slider.target, slider.high)
            slider.value = min(slider.value, slider.high)
            slider.draw()

    def needs_rebuild(self, params):
        return params.get("about", self.about) != self.about or set(params) == {"about"}

    def remake(self):
        return self.carry_over()

    def carry_over(self):
        return {"about": self.about} | {key: self.v(key) for key in self.d} | {key: c.value for key, c in self.o.items()}

    # -- The picture --

    def key(self):
        """What the picture depends on."""
        return tuple(self.v(k) for k in self.d), tuple(c.value for c in self.o.values())

    def picture(self, sheet: Sheet) -> int:
        """Fill in the sheet; returns how many items there are to appear."""
        raise NotImplementedError

    def draft(self):
        self.settle()
        key = self.key()
        if key == self.drafted:
            return
        if self.drafted is not None and key[:2] != self.drafted[:2]:
            self.chosen = None if self.forgets else self.chosen
            key = self.key()
        self.drafted, self.boxes, self.extent = key, np.zeros((0, 4)), (-1.0, 1.0, -1.0, 1.0)
        sheet = Sheet()
        self.count = self.picture(sheet)
        self.sheet, self.painted = sheet.finish(), None
        self.shown.target = float(self.count)
        self.shown.value = min(self.shown.value, 0.6 * self.count)
        self.dirty = True

    forgets = True  # what was clicked goes when the picture changes

    def framing(self):
        self.draft()
        left, right, bottom, top = self.extent
        wide, tall = (right - left) * 1.06, (top - bottom) * 1.08
        wide = max(wide, tall * flat_plane_ratio())
        tall = wide / flat_plane_ratio()
        cx, cy = (left + right) / 2, (bottom + top) / 2
        return (cx - wide / 2, cx + wide / 2), (cy - tall / 2, cy + tall / 2)

    def redraw(self):
        self.draft()
        plane = self.plane
        shown = self.count if self.count - self.shown.value < 0.5 else self.shown.value
        looks = (shown, plane.remember())
        if looks != self.painted:
            self.painted = looks
            scale = np.array([plane.x_scale, plane.y_scale, 1.0])
            shift = np.array([plane.left - plane.x0 * plane.x_scale, plane.bottom - plane.y0 * plane.y_scale, 0.0])
            for name, piece in self.layers.items():
                if name in self.sheet.points:
                    n = int(np.searchsorted(self.sheet.items[name], shown, "right" if shown == self.count else "left"))
                    piece.set_points(self.sheet.points[name][:self.sheet.ends[name][n - 1]] * scale + shift if n else np.zeros((0, 3)))
                elif len(piece.get_points()):
                    piece.set_points(np.zeros((0, 3)))
        self.glow.draw(*([self.on_screen(self.boxes[self.chosen])] if self.chosen is not None and self.chosen < len(self.boxes) else []))

    def on_screen(self, box):
        (left, bottom), (right, top) = self.plane.to_screen([box[0], box[1]], [box[2], box[3]])
        return rectangle(left, right, bottom, top)

    # -- Clicking --

    def grab(self, point):
        held = super().grab(point)
        return held or (Tap(self, point) if self.plane.contains(point) else None)

    def tapped(self, point):
        x, y = self.plane.to_maths(point)
        b = self.boxes
        hit = np.flatnonzero((b[:, 0] <= x) & (x <= b[:, 1]) & (b[:, 2] <= y) & (y <= b[:, 3])) if len(b) else []
        self.past = [*self.past[-49:], self.snapshot()]
        self.choose_item(int(hit[0]) if len(hit) and hit[0] != self.chosen else None)

    def choose_item(self, i: int | None):
        self.chosen, self.dirty = i, True

    def state(self):
        return self.chosen

    def put_back(self, state):
        self.chosen = state

    thing = "one"

    def tidy(self, s):
        s = re.sub(r"^\s*(?:(?:and|but|now|ok|please|what|how) )*(?:about|with|for|try|if (?:there (?:are|were)|we (?:have|had))) (?=\d)", " make it ", s)
        return re.sub(r"\bmake it (\d+) ([a-z]+)", r"make the \2 \1", s)

    def said(self, s):
        s = re.sub(r"\s+", " ", s).strip()
        if m := re.fullmatch(r"(?:show|highlight|pick|select|choose|mark|find|go to|what is|what about|see)(?: me| out)? (?:the )?(?:(?:number |#)?(\d+)(?:st|nd|rd|th)?|(first|last|next|second|third|fourth|fifth|previous))(?: \w+)?", s):
            count = len(self.boxes)
            if not count:
                return None
            now = -1 if self.chosen is None else self.chosen
            i = int(m[1]) - 1 if m[1] else {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "last": count - 1, "next": now + 1, "previous": now - 1}[m[2]]
            if not 0 <= i < count:
                raise RequestError(f"There are {count} here.")
            self.choose_item(i)
            return f"number {i + 1}"
        return None

    def said_first(self, request):
        """ "highlight the 7th one" picks it out, before highlighting looks for parts by name."""
        s = re.sub(r"[^\w ]", " ", request.lower())
        s = re.sub(r"\b(sixth|seventh|eighth|ninth|tenth)\b", lambda m: str("sixth seventh eighth ninth tenth".split().index(m[1]) + 6) + "th", s)
        return self.said(s) if re.search(r"\d(?:st|nd|rd|th)\b|\b(?:first|last|next|second|third|fourth|fifth|previous)\b", s) else None

    def knobs(self):
        def either(words):  # "another item" as well as "more items"
            return re.sub(r"(?<=[a-z]{3})s(?=\||$)", "s?", words).replace("people", "people|person")
        return [Knob(name, rf"\b(?:the )?(?:number of |amount of )?(?:{either(words)})\b", lambda k=key: self.d[k].target, lambda v, k=key: set_slider(self.d[k], v), self.d[key].low, self.d[key].high, whole=True)
                for key, _, _, _, _, words, name in self.dials]

    def switches(self):
        return [(rf"\b(?:{words})\b", self.choose(self.o[key], value, note)) for key, _, _, _, said in self.options for words, value, note in said]


# ---- A page of small pictures ------------------------------------------------

class Gallery(Counting):
    """Every way to do something, each in its own tile."""
    gap = 0.45
    least = 9.0  # the narrowest view, so one tile alone isn't enormous

    def items(self) -> list:
        raise NotImplementedError

    def total(self) -> int:
        raise NotImplementedError

    def tile(self) -> tuple[float, float]:
        """How wide and tall each one is."""
        raise NotImplementedError

    def draw_one(self, sheet: Sheet, i: int, item, x: float, y: float):
        """Draw item i with its middle at (x, y)."""
        raise NotImplementedError

    def describe(self, item) -> str:
        return ""

    def picture(self, sheet):
        self.all = self.items()
        if not self.all:
            return self.none(sheet)
        self.place(sheet)
        return len(self.all)

    def none(self, sheet, words="there's no way to do it"):
        sheet.add("muted", 0, text(words, (0, -0.15), 0.5, "center"))
        self.extent = (-5, 5, -2, 2)
        return 1

    def place(self, sheet):
        w, h = self.tile()
        w, h, count = w + self.gap, h + self.gap, max(len(self.all), 1)
        # As many columns as make the tiles largest.
        columns = min(range(1, count + 1), key=lambda c: max(c * w, -(-count // c) * h * flat_plane_ratio()))
        rows = -(-count // columns)
        boxes = []
        for i, item in enumerate(self.all):
            row, column = divmod(i, columns)
            x, y = (column + 0.5) * w, -(row + 0.5) * h
            boxes.append((x - w / 2 + 0.06, x + w / 2 - 0.06, y - h / 2 + 0.06, y + h / 2 - 0.06))
            self.draw_one(sheet, i, item, x, y)
        self.settle_frame(boxes, 0, columns * w, -rows * h, 0)

    def settle_frame(self, boxes, left, right, bottom, top):
        self.boxes = np.array(boxes, float).reshape(-1, 4)
        spare = max(0.0, self.least - (right - left)) / 2
        self.extent = (left - spare, right + spare, bottom, top)

    def place_columns(self, sheet, groups, heads=(), feet=()):
        """Tiles stacked in columns, one for each group, standing on the same line."""
        w, h = self.tile()
        w, h, boxes, i = w + self.gap, h + 0.2, [], 0
        tall = max(len(g) for g in groups)
        spots = {}
        for column, group in enumerate(groups):
            for row, item in enumerate(group):
                spots[item] = column, row
        for i, item in enumerate(self.all):
            column, row = spots[item]
            x, y = (column + 0.5) * w, (row + 0.5) * h
            boxes.append((x - w / 2 + 0.06, x + w / 2 - 0.06, y - h / 2 + 0.03, y + h / 2 - 0.03))
            self.draw_one(sheet, i, item, x, y)
        size = max(0.5, 0.045 * max(tall * h, len(groups) * w / flat_plane_ratio()))
        for column, (group, foot) in enumerate(zip(groups, feet)):
            sheet.add("yellow", 0, text(foot, ((column + 0.5) * w, -1.3 * size), size, "center", max_width=w * 0.95))
        self.settle_frame(boxes, 0, len(groups) * w, -1.9 * size, tall * h)

    def chip(self, sheet, i, x, y, colour, label="", radius=0.44):
        sheet.add(f"c{colour % 10}", i, circle((x, y), radius))
        if label:
            sheet.add("dark", i, text(label, (x, y - 0.24 * radius / 0.44), 0.66 * radius / 0.44, "center", max_width=1.5 * radius))

    def tally(self) -> list[str]:
        """What the notes say about how many there are, and the one that was clicked."""
        total = self.total()
        lines = [f"showing the first {len(self.all)}", f"of {said_as(total)}"] if total > len(self.all) else []
        if self.chosen is not None and self.chosen < len(self.all):
            return [*lines, f"number {self.chosen + 1}:", f"   {self.describe(self.all[self.chosen])}"]
        return [*lines, "", "click one to pick it out"]

    def readout(self):
        return self.tally()


class Choose(Gallery):
    """Picking r of n: permutations and combinations, with or without repeats."""
    about = "choose"
    dials = (("n", "things to pick from", 4, 1, 60, r"things(?: to pick from)?|items|objects|letters|people|options|n", "number of things"),
             ("r", "how many to pick", 2, 0, 10, r"picks?|chosen|r|k|choices|size", "number to pick"))
    options = (("order", "order", {"matters": "yes", "doesn't": "no"}, "yes",
                (("order (?:doesn't|does not|not|no longer) matters?|ignore (?:the )?order|(?:the )?combinations?", "no", "order doesn't matter"), ("order matters|(?:the )?permutations?|(?:with|in) order|ordered", "yes", "order matters"))),
               ("repeat", "repeats", {"allowed": "yes", "not allowed": "no"}, "no",
                ((r"(?:without|no|remove|don't allow|not allow|do not allow) (?:any )?(?:repeats?|repetitions?|replacement|repeating)|repeats? (?:are )?not allowed", "no", "no repeats"),
                 (r"(?:with|allow|and|add) (?:repeats?|repetitions?|replacement|repeating)|repeats?(?: (?:are )?allowed)?", "yes", "repeats allowed"))))
    also = ("names",)
    names, grouped = "letters", False

    def update(self, params):
        n, r = params.get("n"), params.get("r")
        if n is not None and r is not None and r > n and params.get("repeat", self.o["repeat"].value) == "no":
            raise RequestError(f"You can't pick {r} out of {n} without repeats. Try adding: with repeats")
        if r is not None and r <= 60:
            self.d["r"].high = max(self.d["r"].high, float(r))
        self.widest = max(getattr(self, "widest", 10), r or 0)
        self.dials = tuple(d if d[0] != "r" else (*d[:4], self.widest, *d[5:]) for d in self.dials)
        super().update(params)
        if "n" in params:
            self.names = params.get("names", "letters")

    def key(self):
        return *super().key(), self.grouped, self.names

    def state(self):
        return self.chosen, self.grouped, self.names

    def put_back(self, state):
        self.chosen, self.grouped, self.names = state

    def carry_over(self):
        return super().carry_over() | {"names": self.names}

    def said(self, s):
        if m := re.fullmatch(r"\s*(?:please |now )?(don't group|ungroup|stop grouping|group)(?: (?:them|it|these))?(?: by .*)?\s*", s):
            self.grouped = m[1] == "group"
            return "grouped by what was picked" if self.grouped else "in a plain list"
        if m := re.fullmatch(r"\s*(?:please |now )?(?:choose|pick|select|take|choosing|picking) (\d+)(?: of (?:them|these))?(?: (?:things|items|letters|people))?\s*", s):
            self.update({"r": int(m[1])})
            return f"picking {m[1]}"
        return super().said(s)

    def label(self, v):
        return str(v) if self.names == "digits" and self.v("n") <= 10 else letter(v, self.v("n"))

    def settings(self):
        return self.v("n"), self.v("r"), self.o["order"].value == "yes", self.o["repeat"].value == "yes"

    def settle(self):
        n, _, _, repeat = self.settings()
        self.limit("r", getattr(self, "widest", 10) if repeat else min(n, getattr(self, "widest", 10)))

    def total(self):
        return ways.how_many(*self.settings())

    def items(self):
        return listing(ways.selections(*self.settings()))

    def tile(self):
        return max(self.v("r"), 1), 1.0

    def picture(self, sheet):
        n, r, order, repeat = self.settings()
        self.all = self.items()
        self.title = "Permutations" if order else "Combinations"
        self.title += " with repeats" if repeat else ""
        if self.grouped and order and r > 1 and len(self.all) == self.total():
            groups: dict = {}
            for item in self.all:
                groups.setdefault(tuple(sorted(item)), []).append(item)
            if len(groups) <= 60:
                self.place_columns(sheet, [g[::-1] for g in groups.values()], feet=["" if len(groups) > 25 else str(len(g)) for g in groups.values()])
                return len(self.all)
        self.place(sheet)
        return len(self.all)

    def draw_one(self, sheet, i, item, x, y):
        if not item:
            sheet.add("muted", i, text("nothing", (x, y - 0.1), 0.3, "center"))
        for k, v in enumerate(item):
            self.chip(sheet, i, x + k - (len(item) - 1) / 2, y, v, self.label(v))

    def describe(self, item):
        return (" " if self.v("n") <= 10 else ", ").join(map(self.label, item)) or "nothing"

    def formulas(self):
        n, r, order, repeat = self.settings()
        total = big(self.total())
        if order and repeat:
            return rf"{n}^{{{r}}} = {total}", ""
        if order:
            steps = r" \times ".join(str(n - k) for k in range(r)) if 0 < r <= 6 else rf"\frac{{{n}!}}{{{n - r}!}}"
            if r == n:
                return rf"{n}! = {steps if n <= 6 else ''}{' = ' if n <= 6 else ''}{total}" if n > 1 else rf"{n}! = 1", ""
            return rf"P({n}, {r}) = \frac{{{n}!}}{{{n - r}!}}", rf"{steps} = {total}" if 1 < r <= 6 else f"= {total}"
        if repeat:
            return rf"\binom{{{n} + {r} - 1}}{{{r}}} = \binom{{{n + r - 1}}}{{{r}}} = {total}", ""
        return rf"\binom{{{n}}}{{{r}}} = \frac{{{n}!}}{{{r}!\,{n - r}!}} = {total}", ""

    def readout(self):
        n, r, order, repeat = self.settings()
        same = []
        if not order and not repeat and r > 1:
            same = [f"{said_as(perm(n, r))} if order mattered,", f"so divide by {r}! = {said_as(factorial(r))}"]
        elif order and not repeat and 1 < r and self.total() <= MOST:
            same = [f"{said_as(comb(n, r))} groups of {r}! = {said_as(factorial(r))}" if self.grouped else "say: group them"]
        return [*same, *self.tally()]


class Letters(Gallery):
    """Rearranging a word whose letters repeat."""
    about, title = "letters", "Arrangements of a word"
    also = ("word",)
    word = "BANANA"

    def update(self, params):
        super().update(params)
        if "word" in params:
            word = params["word"].upper()
            if not 2 <= len(word) <= 15:
                raise RequestError("I can rearrange words of 2 to 15 letters.")
            self.word = word

    def key(self):
        return (self.word,), ()

    def carry_over(self):
        return {"about": self.about, "word": self.word}

    def needs_rebuild(self, params):
        return "word" not in params or super().needs_rebuild(params)

    def total(self):
        return ways.arrangement_count(self.word)

    def items(self):
        return listing(ways.arrangements(self.word))

    def tile(self):
        return len(self.word), 1.0

    def draw_one(self, sheet, i, item, x, y):
        colours = [c for c, _ in ways.repeats(self.word)]
        for k, c in enumerate(item):
            self.chip(sheet, i, x + k - (len(item) - 1) / 2, y, colours.index(c), c)

    def describe(self, item):
        return "".join(item)

    def formulas(self):
        twice = [k for _, k in ways.repeats(self.word) if k > 1]
        n = len(self.word)
        under = r"\,".join(f"{k}!" for k in twice)
        return (rf"\frac{{{n}!}}{{{under}}} = {big(self.total())}" if twice else rf"{n}! = {big(self.total())}"), ""

    def readout(self):
        counts = ", ".join(f"{k} {c}" for c, k in ways.repeats(self.word) if k > 1)
        return [f"{self.word}: {len(self.word)} letters", *([f"{counts}, which look the same"] if counts else ["all different"]), *self.tally()][:6]


class Table(Gallery):
    """Seating people round a circle."""
    about, title = "table", "Round a table"
    dials = (("n", "people", 4, 1, 12, r"people|persons?|guests|beads|chairs|seats|n", "number of people"),)
    options = (("flips", "mirror images are", {"different": "different", "the same": "same"}, "different",
                ((r"(?:mirror images?|flips?|reflections?) (?:are |is )?different", "different", "mirror images are different"),
                 (r"(?:mirror images?|flips?|reflections?)(?: (?:are |is |count as )?(?:the )?same)?|(?:as )?(?:a )?(?:necklace|bracelet)s?", "same", "mirror images are the same"))),)
    gap = 0.7

    def total(self):
        return ways.seating_count(self.v("n"), self.o["flips"].value == "same")

    def items(self):
        return listing(ways.seatings(self.v("n"), self.o["flips"].value == "same"))

    def radius(self):
        n = self.v("n")
        return 0 if n == 1 else max(0.62, 0.5 / np.sin(np.pi / n))

    def tile(self):
        return (2 * self.radius() + 0.95,) * 2

    def draw_one(self, sheet, i, item, x, y):
        n, radius = len(item), self.radius()
        if radius > 0.7:
            sheet.add("back", i, circle((x, y), radius - 0.53))
        for k, v in enumerate(item):
            a = np.pi / 2 - 2 * np.pi * k / n
            self.chip(sheet, i, x + radius * np.cos(a), y + radius * np.sin(a), v, letter(v, max(n, 1)))

    def describe(self, item):
        return " ".join(letter(v, len(item)) for v in item) + ", clockwise"

    def formulas(self):
        n = self.v("n")
        same = self.o["flips"].value == "same" and n > 2
        return (rf"\frac{{({n} - 1)!}}{{2}}" if same else f"({n} - 1)!") + f" = {big(self.total())}", ""

    def readout(self):
        return ["turning the table changes nothing,", "so A stays at the top", *self.tally()]


class Derangements(Gallery):
    """Orders that leave nothing where it started."""
    about, title = "derangements", "Derangements"
    parts_called = (("derangements", r"(?:the )?(?:derangements|good ones|green ones)", "layers.good", 0), ("ones that stayed", r"(?:the )?(?:fixed points?|red ones|ones that stayed(?: put)?)", "layers.c4", 1),)
    dials = (("n", "things", 4, 1, 12, r"things|items|hats|people|letters|n", "number of things"),)
    options = (("show", "show", {"all orders": "all", "derangements": "only"}, "all",
                ((r"(?:only |just )?(?:the )?derangements(?: only)?|only the (?:good|deranged) ones", "only", "only the derangements"), (r"(?:all|every)(?: the)? (?:orders?|permutations?|arrangements?|of them)", "all", "every order"))),)

    def total(self):
        n = self.v("n")
        return ways.derangement_count(n) if self.o["show"].value == "only" else factorial(n)

    def items(self):
        every = ways.selections(self.v("n"), self.v("n"), True, False)
        return listing(p for p in every if not ways.fixed(p)) if self.o["show"].value == "only" else listing(every)

    def tile(self):
        return self.v("n"), 1.0

    def draw_one(self, sheet, i, item, x, y):
        stay = ways.fixed(item)
        if not stay:
            sheet.add("good", i, rectangle(x - len(item) / 2 - 0.08, x + len(item) / 2 + 0.08, y - 0.56, y + 0.56))
        for k, v in enumerate(item):
            self.chip(sheet, i, x + k - (len(item) - 1) / 2, y, 4 if k in stay else 9, letter(v, len(item)))

    def describe(self, item):
        stay = [letter(v, len(item)) for v in ways.fixed(item)]
        return " ".join(letter(v, len(item)) for v in item) + (f": {', '.join(stay)} stayed put" if stay else ": all moved")

    def formulas(self):
        n = self.v("n")
        d = ways.derangement_count(n)
        return rf"!{n} = {big(d)}", rf"\frac{{!{n}}}{{{n}!}} = {d / factorial(n):.4f} \approx \frac{{1}}{{e}} = 0.3679" if n > 1 else ""

    def readout(self):
        return ["outlined: everything moved", "red: still in its own place", *self.tally()]


class Subsets(Gallery):
    """Every subset, in columns by how many are in it."""
    about, title = "subsets", "Subsets"
    dials = (("n", "things", 4, 0, 7, r"things|items|elements|bits|digits|members|n", "number of things"),)
    options = (("view", "show as", {"subsets": "sets", "binary": "binary"}, "sets",
                ((r"binary(?: numbers| strings)?|(?:as )?(?:zeros|0s?) and (?:ones|1s?)", "binary", "as binary"), (r"(?:as )?(?:sub)?sets", "sets", "as subsets"))),)

    def total(self):
        return 2 ** self.v("n")

    def items(self):
        n = self.v("n")
        return sorted((tuple(int(b) for b in f"{k:0{n}b}") if n else () for k in range(2**n)), key=lambda bits: (sum(bits), [-b for b in bits]))

    def tile(self):
        return max(self.v("n"), 1), 0.95

    def picture(self, sheet):
        self.all, n = self.items(), self.v("n")
        groups = [[bits for bits in self.all if sum(bits) == k][::-1] for k in range(n + 1)]
        self.place_columns(sheet, groups, feet=[rf"$\binom{{{n}}}{{{k}}} = {comb(n, k)}$" for k in range(n + 1)])
        return len(self.all)

    def draw_one(self, sheet, i, item, x, y):
        n = len(item)
        binary = self.o["view"].value == "binary"
        for k, inside in enumerate(item):
            at = x + k - (n - 1) / 2
            if inside:
                self.chip(sheet, i, at, y, 0 if binary else k, "1" if binary else letter(k, n), 0.4)
            else:
                sheet.add("back", i, circle((at, y), 0.4))
                if binary:
                    sheet.add("muted", i, text("0", (at, y - 0.22), 0.6, "center"))
        if not n:
            sheet.add("ink", i, text("{ }", (x, y - 0.15), 0.6, "center"))

    def describe(self, item):
        if self.o["view"].value == "binary":
            return "".join(map(str, item)) + f" = {int('0' + ''.join(map(str, item)), 2)}"
        return "{" + ", ".join(letter(k, len(item)) for k, yes in enumerate(item) if yes) + "}"

    def formulas(self):
        n = self.v("n")
        return rf"2^{{{n}}} = {self.total()}", " + ".join(str(comb(n, k)) for k in range(n + 1)) + f" = {self.total()}" if n else ""

    def readout(self):
        return ["each thing is in or out:", "two choices every time", *self.tally()]


class Groups(Gallery):
    """Splitting people into groups: Bell and Stirling numbers."""
    about, title = "groups", "Splitting into groups"
    dials = (("n", "people", 4, 1, 8, r"people|things|items|elements|students|n", "number of people"), ("k", "groups", 0, 0, 8, r"groups|teams|blocks|parts|k", "number of groups"))
    gap = 0.8

    def setup(self, params):
        super().setup(params)
        self.d["k"].show = lambda v: "any number" if v == 0 else f"{v:.0f}"
        self.d["k"].draw()

    def settle(self):
        self.limit("k", self.v("n"))

    def update(self, params):
        if params.get("k", 0) > params.get("n", self.v("n")):
            raise RequestError(f"There aren't enough people for {params['k']} groups.")
        if "n" in params:
            self.d["k"].high = float(params["n"])
        super().update(params if "k" in params or set(params) == {"about"} else params | {"k": 0})

    def total(self):
        n, k = self.v("n"), self.v("k")
        return ways.stirling(n, k) if k else ways.bell(n)

    def items(self):
        return listing(ways.groupings(self.v("n"), self.v("k")))

    def tile(self):
        return 3.1, 3.1

    def draw_one(self, sheet, i, item, x, y):
        n = len(item)
        spots = [np.array([x + 1.25 * np.cos(np.pi / 2 - 2 * np.pi * j / n), y + 1.25 * np.sin(np.pi / 2 - 2 * np.pi * j / n)]) if n > 1 else np.array([x, y]) for j in range(n)]
        for g in range(max(item) + 1):
            mine = [spots[j] for j in range(n) if item[j] == g]
            layer = f"c{g}"
            if len(mine) == 1:
                sheet.add(layer, i, circle(mine[0], 0.3))
            elif len(mine) == 2:
                sheet.add(layer, i, arrow(*mine, 0.34, head=False))
            else:
                sheet.add(layer, i, corners([*mine, mine[0]]))
        for spot in spots:
            sheet.add("ink", i, circle(spot, 0.16))

    def describe(self, item):
        n = len(item)
        return "  |  ".join("".join(letter(j, n) for j in range(n) if item[j] == g) for g in range(max(item) + 1))

    def formulas(self):
        n, k = self.v("n"), self.v("k")
        if k:
            return rf"S({n}, {k}) = {big(self.total())}", rf"S(n, k) = k\,S(n-1, k) + S(n-1, k-1)"
        return rf"B_{{{n}}} = {big(self.total())}", " + ".join(str(ways.stirling(n, j)) for j in range(1, n + 1)) + f" = {self.total()}" if n > 1 else ""

    def readout(self):
        return [*(["A is at the top, then clockwise"] if self.chosen is not None else ["same colour: same group"]), *self.tally()]


class Partitions(Gallery):
    """Writing a number as a sum."""
    about, title = "partitions", "Partitions of a number"
    dials = (("n", "number", 6, 1, 16, r"number|total|n", "number"),)
    options = (("sort", "parts", {"any": "any", "all different": "distinct", "all odd": "odd"}, "any",
                ((r"(?:only |all |with |into )*(?:the )?(?:distinct|different|unequal)(?: parts| ones)?", "distinct", "all different"), (r"(?:only |all |with |into )*(?:the )?odd(?: parts| ones)?", "odd", "all odd"), (r"any(?: parts)?|all(?: of them| parts| the partitions)?", "any", "any parts"))),)
    gap = 0.9

    def items(self):
        sort = self.o["sort"].value
        return [p for p in ways.partitions(self.v("n")) if sort == "any" or (len(set(p)) == len(p) if sort == "distinct" else all(v % 2 for v in p))]

    def total(self):
        return len(self.all)

    def tile(self):
        return self.v("n"), max(len(p) for p in self.all)

    def picture(self, sheet):
        self.all = self.items()
        self.place(sheet)
        return len(self.all)

    def draw_one(self, sheet, i, item, x, y):
        w, h = self.tile()
        for row, size in enumerate(item):
            top = y + h / 2 - row
            sheet.add(f"c{row % 10}", i, *(rectangle(x - w / 2 + k + 0.05, x - w / 2 + k + 0.95, top - 0.95, top - 0.05) for k in range(size)))

    def describe(self, item):
        return " + ".join(map(str, item))

    def formulas(self):
        n, words = self.v("n"), {"any": "", "distinct": r"\mathrm{\ with\ different\ parts}", "odd": r"\mathrm{\ with\ odd\ parts}"}[self.o["sort"].value]
        return rf"p({n}{words}) = {len(self.all)}", ""

    def readout(self):
        same = [] if self.o["sort"].value == "any" else ["different parts and odd parts", "always give the same count"]
        return ["each row is one part", *same, *self.tally()]


class Catalan(Gallery):
    """One sequence of numbers that counts many things."""
    about, title = "catalan", "Catalan numbers"
    parts_called = (("mountains", r"(?:the )?(?:mountains?|paths?|lines?)", "layers.main", 0), ("nodes", r"(?:the )?(?:nodes?|dots)", "layers.c0", 1),)
    dials = (("n", "size", 3, 1, 7, r"size|pairs?|n|nodes|peaks", "size"),)
    options = (("view", "counting", {"paths": "mountains", "( )": "brackets", "polygons": "triangles", "trees": "trees"}, "mountains",
                ((r"(?:as )?(?:the )?(?:mountains?(?: ranges?)?|(?:dyck )?paths?)", "mountains", "mountain ranges"), (r"(?:as )?(?:the )?(?:balanced )?(?:brackets?|parenthes[ei]s)", "brackets", "brackets"),
                 (r"(?:as )?(?:the )?(?:triangulations?|triangles|polygons?)", "triangles", "triangulations"), (r"(?:as )?(?:the )?(?:binary )?trees?", "trees", "binary trees"))),)
    gap = 0.8
    SAID = {"mountains": "paths of {n} ups and {n} downs that\nnever go below the start", "brackets": "{n} pairs of brackets that match up", "triangles": "ways to cut a {m}-sided polygon\ninto triangles", "trees": "binary trees with {n} nodes"}

    def total(self):
        return ways.catalan(self.v("n"))

    def items(self):
        return listing(ways.balanced(self.v("n")))

    def tile(self):
        n = self.v("n")
        return {"mountains": (2 * n, n), "brackets": (0.62 * 2 * n, 1.0), "triangles": (3.0, 3.0), "trees": (n, n)}[self.o["view"].value]

    def draw_one(self, sheet, i, item, x, y):
        view, n, (w, h) = self.o["view"].value, len(item) // 2, self.tile()
        if view == "mountains":
            heights = np.cumsum([0] + [1 if c == "(" else -1 for c in item])
            points = np.column_stack([x - w / 2 + np.arange(2 * n + 1), y - h / 2 + heights])
            sheet.add("wash", i, corners([*points, points[0]]))
            sheet.add("main", i, corners(points))
            sheet.add("lines", i, corners([points[0], points[-1]]))
        elif view == "brackets":
            depth = 0
            for k, c in enumerate(item):
                depth -= c == ")"
                sheet.add(f"c{depth % 10}", i, text(c, (x - w / 2 + 0.62 * (k + 0.5), y - 0.3), 1.1, "center"))
                depth += c == "("
        elif view == "triangles":
            m = n + 2
            spots = [np.array([x + 1.45 * np.cos(a), y + 1.45 * np.sin(a)]) for a in np.pi / 2 + np.pi / m + 2 * np.pi * np.arange(m) / m]
            for k, (a, b, c) in enumerate(ways.triangles(ways.as_tree(item))):
                sheet.add(f"c{k % 10}", i, corners([spots[a], spots[b], spots[c], spots[a]]))
            sheet.add("back", i)
        else:
            self.tree(sheet, i, ways.as_tree(item), x - w / 2, y + h / 2 - 0.5)

    def tree(self, sheet, i, tree, left, y) -> np.ndarray:
        """Draw a binary tree with its nodes in order from left to right; returns where its top is."""
        here = np.array([left + ways.tree_size(tree[0]) + 0.5, y])
        for side, branch in enumerate(tree):
            if branch:
                there = self.tree(sheet, i, branch, left if side == 0 else here[0] + 0.5, y - 1)
                sheet.add("lines", i, corners([here, there]))
        sheet.add("c0", i, circle(here, 0.24))
        return here

    def describe(self, item):
        return item

    def formulas(self):
        n = self.v("n")
        return rf"C_{{{n}}} = \frac{{1}}{{{n + 1}}}\binom{{{2 * n}}}{{{n}}} = {big(self.total())}", ""

    def readout(self):
        n = self.v("n")
        return [*self.SAID[self.o["view"].value].format(n=n, m=n + 2).split("\n"), *self.tally()]


class Bar:
    """A press on one of the bars: drag it to another gap, or let go where it is to take it out."""

    def __init__(self, visual, index, point):
        self.visual, self.index, self.start, self.moved, self.kept = visual, index, np.array(point[:2]), False, False

    def drag(self, point):
        self.moved = self.moved or np.hypot(*(np.array(point[:2]) - self.start)) > 0.06
        self.visual.pointed = None
        if self.moved:
            visual, bars = self.visual, dividers.bars_of(self.visual.row)
            x = visual.plane.to_maths(point)[0]
            gap = sum(at < x for kind, at in visual.places() if kind == "star")
            if gap != bars[self.index]:
                others = [*bars[:self.index], *bars[self.index + 1:]]
                if visual.arrange(dividers.row_of([*others, gap], visual.v("n")), undo=not self.kept):
                    self.index, self.kept = sorted([*others, gap]).index(gap), True

    def release(self):
        if not self.moved:
            bars = dividers.bars_of(self.visual.row)
            self.visual.arrange(dividers.row_of([*bars[:self.index], *bars[self.index + 1:]], self.visual.v("n")))


class Stars(Gallery):
    """Sharing out things that are all alike: a row to put bars in, above every way to do it."""
    about, title = "stars", "Stars and bars"
    parts_called = (("bars", r"(?:the )?(?:white )?bars?", "layers.ink", 1),)
    dials = (("n", "stars", 5, 0, 20, r"stars|things|items|cand(?:y|ies)|sweets|cookies|balls|n", "number of stars"), ("k", "groups", 3, 1, 8, r"groups|boxes|bins|kids|people|children|k", "number of groups"))
    options = (("least", "each group gets", {"any number": "any", "at least one": "one"}, "any",
                ((r"(?:each |everyone |everybody )?(?:gets? )?at least one(?: each)?|no(?:ne| groups?| one)? empty", "one", "at least one each"), (r"any(?: number| amount)?|(?:allow |groups can be )?empty(?: groups)?", "any", "any number each"))),)
    also = ("row",)
    forgets = False
    row: tuple = (2, 1, 2)
    warning = ""
    line, unit = 0.0, 0.0  # how high the row is, and the room each star or bar has

    def setup(self, params):
        self.ghost = Fill(style.ACCENT, 0.65)
        super().setup(params)
        self.over.insert(-1, self.ghost)

    def low(self):
        return int(self.o["least"].value == "one")

    def total(self):
        return ways.share_count(self.v("n"), self.v("k"), self.low())

    def items(self):
        if self.total() == 0:
            raise RequestError("There aren't enough stars for everyone to get one.")
        return listing(ways.shares(self.v("n"), self.v("k"), self.low()))

    def settle(self):
        if self.low():
            self.limit("k", max(1, min(8, self.v("n"))))
        else:
            self.limit("k", 8)
        if self.v("n") >= self.low() * self.v("k"):
            self.row = dividers.fitted(self.row, self.v("n"), self.v("k"), self.low())

    def key(self):
        return *super().key(), self.row

    def state(self):
        return self.row

    def put_back(self, state):
        if isinstance(state, (tuple, list)):  # it was which one was picked out, in older saves
            self.row = tuple(state)
        self.warning = ""

    def carry_over(self):
        return super().carry_over() | {"row": self.row}

    def draft(self):
        before, seen = self.drafted, self.shown.value
        super().draft()
        if before is not self.drafted:
            self.warning = ""
        if before is not None and before is not self.drafted and before[:2] == self.drafted[:2]:
            self.shown.value = seen  # only the row changed

    def arrange(self, row, undo=True) -> bool:
        """Change the row by hand; says why if it can't."""
        self.dirty = True
        try:
            dividers.check(row, self.low())
        except RequestError as problem:
            self.warning = str(problem)
            return False
        if undo:
            self.past = [*self.past[-49:], self.snapshot()]
        self.rearrange(row)
        return True

    def rearrange(self, row):
        self.row, self.warning = tuple(row), ""
        for key, value in (("n", sum(row)), ("k", len(row))):
            if self.v(key) != value:
                set_slider(self.d[key], value)

    def picture(self, sheet):
        count = super().picture(sheet)
        left, right, bottom, top = self.extent
        slots, middle = max(len(self.row) + sum(self.row) - 1, 1), (left + right) / 2
        wide = max(right - left, 1.2 * (top - bottom) * flat_plane_ratio())  # a long list leaves room at the sides
        left, right = middle - wide / 2, middle + wide / 2
        self.unit = min(0.94 * wide / (slots + 1), 0.18 * max(top - bottom, wide / flat_plane_ratio()))
        self.line, u = top + 1.35 * self.unit, self.unit
        sheet.add("lines", 0, corners([(left, top + 0.15 * u), (right, top + 0.15 * u)]))
        group, middles, at = 0, [[]], self.places()
        for kind, x in at:
            if kind == "bar":
                sheet.add("ink", 0, self.bar(x))
                group += 1
                middles.append([])
            else:
                sheet.add(f"c{group}", 0, star((x, self.line), 0.46 * u))
                middles[-1].append(x)
        bars = [x for kind, x in at if kind == "bar"]
        edges = [bars[0] - u if bars else 0, *bars, bars[-1] + u if bars else 0]
        for g, xs in enumerate(middles):
            x = np.mean(xs) if xs else (edges[g] + edges[g + 1]) / 2
            sheet.add("muted", 0, text(str(len(xs)), (x, self.line - 0.98 * u), 0.42 * u, "center"))
        self.extent = (left, right, bottom, self.line + 0.75 * u)
        self.chosen = self.all.index(self.row) if self.row in self.all else None
        return count

    def places(self) -> list[tuple[str, float]]:
        """What's in the row, from the left, and where."""
        kinds = " bar ".join(" ".join(["star"] * size) for size in self.row).split()
        middle = (self.extent[0] + self.extent[1]) / 2
        return [(kind, middle + (i - (len(kinds) - 1) / 2) * self.unit) for i, kind in enumerate(kinds)]

    def bar(self, x):
        u = self.unit
        return rectangle(x - 0.07 * u, x + 0.07 * u, self.line - 0.55 * u, self.line + 0.55 * u)

    def pointed_at(self, point) -> tuple[str, int, float] | None:
        """The bar at a point, or the gap a new one would go in: (which, its number, where it is across)."""
        if point is None or not self.plane.contains(point):
            return None
        (x, y), at, u = self.plane.to_maths(point)[:2], self.places(), self.unit
        if abs(y - self.line) > 0.75 * u or not at or not at[0][1] - 1.2 * u <= x <= at[-1][1] + 1.2 * u:
            return None
        bars = [place for kind, place in at if kind == "bar"]
        for i, place in enumerate(bars):
            if abs(x - place) < 0.3 * u:
                return "bar", i, place
        before = sum(place < x for _, place in at)
        return "gap", sum(kind == "star" for kind, _ in at[:before]), at[0][1] + (before - 0.5) * u

    def grab(self, point):
        found = self.pointed_at(point)
        return Bar(self, found[1], point) if found and found[0] == "bar" else super().grab(point)

    def tapped(self, point):
        if found := self.pointed_at(point):
            self.arrange(dividers.row_of([*dividers.bars_of(self.row), found[1]], self.v("n")))
            return
        x, y = self.plane.to_maths(point)[:2]
        for (left, right, bottom, top), item in zip(self.boxes, self.all):
            if left <= x <= right and bottom <= y <= top and item != self.row:
                self.arrange(item)

    def choose_item(self, i):
        if i is not None:
            self.rearrange(self.all[i])
        self.dirty = True

    def redraw(self):
        super().redraw()
        found = self.pointed_at(self.pointed)
        self.ghost.draw(*([self.plane_shape(self.bar(found[2]))] if found else []))

    def plane_shape(self, points):
        out = np.array(points, float)
        out[:, :2] = self.plane.to_screen(out[:, 0], out[:, 1])[:, :2]
        return out

    def update(self, params):
        if params.get("least") == "one" and params.get("k", 0) > params.get("n", 99):
            raise RequestError("There aren't enough stars for everyone to get one.")
        if "row" in params:
            self.row = tuple(int(size) for size in params["row"])
        elif "n" in params or "k" in params:  # share them out afresh
            self.row = (params.get("n", self.v("n")),)
        super().update({key: value for key, value in params.items() if key != "row"})

    def tile(self):
        return 0.8 * max(self.v("n") + self.v("k") - 1, 1), 1.0

    def said(self, s):
        if re.search(r"\bat least (?:1|one)\b", s):
            self.update({"least": "one"})
            return "at least one each"
        if done := dividers.change(s, self.row, self.low()):
            self.rearrange(done[0])
            return done[1]
        return super().said(s)

    def draw_one(self, sheet, i, item, x, y):
        w, _ = self.tile()
        if sum(item) == 0 and len(item) == 1:
            sheet.add("muted", i, text("nothing", (x, y - 0.1), 0.3, "center"))
        at = x - w / 2 + 0.4
        for g, size in enumerate(item):
            if g:
                sheet.add("ink", i, rectangle(at - 0.05, at + 0.05, y - 0.45, y + 0.45))
                at += 0.8
            for _ in range(size):
                sheet.add(f"c{g}", i, star((at, y), 0.38))
                at += 0.8

    def describe(self, item):
        return " + ".join(map(str, item)) + f" = {sum(item)}"

    def formulas(self):
        n, k = self.v("n"), self.v("k")
        if self.low():
            return rf"\binom{{{n} - 1}}{{{k} - 1}} = {big(self.total())}", ""
        return rf"\binom{{{n} + {k} - 1}}{{{k} - 1}} = \binom{{{n + k - 1}}}{{{k - 1}}} = {big(self.total())}", ""

    def readout(self):
        n, k = self.v("n"), self.v("k")
        number = f"number {self.chosen + 1} of {said_as(self.total())}" if self.chosen is not None else f"one of {said_as(self.total())}"
        help_ = ["", *wrapped(self.warning)] if self.warning else ["", "click between stars to add a bar", "drag a bar, or click it to remove it"]
        yours = [f"{self.describe(self.row)}, {number}"] if len(self.row) < 4 else [self.describe(self.row), number]
        if k == 1:
            return [*yours, "one group gets everything", *help_]
        room = f"{k - 1} bar{'' if k == 2 else 's'} in " + (f"the {max(n - 1, 0)} gaps between stars" if self.low() else f"a row of {n + k - 1} places")
        return [*yours, room, *help_]


def wrapped(words: str, width=34) -> list[str]:
    return textwrap.wrap(words, width)


def star(centre, radius) -> np.ndarray:
    angles = np.pi / 2 + np.arange(11) * np.pi / 5
    reach = np.where(np.arange(11) % 2, 0.42 * radius, radius)
    return corners(np.column_stack([centre[0] + reach * np.cos(angles), centre[1] + reach * np.sin(angles)]))


class Tilings(Gallery):
    """Filling a strip with squares and dominoes: Fibonacci numbers."""
    about, title = "tilings", "Squares and dominoes"
    parts_called = (("squares", r"(?:the )?(?:blue )?squares?", "layers.c0", 1), ("dominoes", r"(?:the )?(?:yellow )?domino(?:e?s)?", "layers.c1", 1),)
    dials = (("n", "length", 5, 1, 14, r"length|long|steps|stairs|squares|n", "length"),)

    def total(self):
        return ways.fibonacci(self.v("n") + 1)

    def items(self):
        return listing(ways.steps_of(self.v("n")))

    def tile(self):
        return self.v("n"), 1.0

    def draw_one(self, sheet, i, item, x, y):
        at = x - self.v("n") / 2
        for size in item:
            sheet.add(f"c{size - 1}", i, rectangle(at + 0.05, at + size - 0.05, y - 0.45, y + 0.45))
            at += size

    def describe(self, item):
        return " + ".join(map(str, item))

    def formulas(self):
        n = self.v("n")
        f = ways.fibonacci
        return rf"F_{{{n + 1}}} = {f(n + 1)}", rf"{f(n)} + {f(n - 1)} = {f(n + 1)}" if n > 1 else ""

    def readout(self):
        n = self.v("n")
        lines = [f"{ways.fibonacci(n)} start with a square", f"{ways.fibonacci(n - 1)} start with a domino"] if n > 1 else []
        return [*lines, *self.tally()]


class Queens(Gallery):
    """Queens that can't attack each other."""
    about, title = "queens", "Queens puzzle"
    parts_called = (("queens", r"(?:the )?(?:yellow )?(?:queens?|crowns?)", "layers.c1", 1),)
    dials = (("n", "board size", 6, 1, 9, r"queens|board(?: size)?|size|n", "number of queens"),)
    gap = 0.9

    def total(self):
        return len(ways.queens(self.v("n")))

    def items(self):
        return listing(ways.queens(self.v("n")))

    def tile(self):
        return (float(self.v("n")),) * 2

    def picture(self, sheet):
        self.all = self.items()
        if not self.all:
            return self.none(sheet)
        return super().picture(sheet)

    def draw_one(self, sheet, i, item, x, y):
        n = len(item)
        left, bottom = x - n / 2, y - n / 2
        sheet.add("back", i, *(rectangle(left + c, left + c + 1, bottom + r, bottom + r + 1) for c in range(n) for r in range(n) if (c + r) % 2))
        sheet.add("lines", i, rectangle(left, left + n, bottom, bottom + n))
        for c, r in enumerate(item):
            sheet.add("c1", i, crown((left + c + 0.5, bottom + r + 0.5)))

    def describe(self, item):
        return " ".join(f"{chr(97 + c)}{r + 1}" for c, r in enumerate(item))

    def formulas(self):
        n = self.v("n")
        return rf"\mathrm{{{n}\ queen{'s' if n > 1 else ''}:\ {self.total()}\ way{'' if self.total() == 1 else 's'}}}", ""

    def readout(self):
        return ["none share a row, column", "or diagonal", *(self.tally() if self.all else [])]


def crown(centre) -> np.ndarray:
    shape = [(-0.3, -0.3), (0.3, -0.3), (0.38, 0.28), (0.17, -0.02), (0, 0.36), (-0.17, -0.02), (-0.38, 0.28), (-0.3, -0.3)]
    return corners(np.array(shape) + centre)


class Change(Gallery):
    """Paying an amount in coins."""
    about, title = "change", "Making change"
    COINS = (25, 10, 5, 1)
    NAMES = {25: "quarter", 10: "dime", 5: "nickel", 1: "penny"}
    dials = (("n", "cents", 25, 1, 100, r"cents|amount|total|n", "amount in cents"),)
    gap = 0.12

    def total(self):
        return ways.coin_count(self.v("n"), self.COINS)

    def items(self):
        return listing(ways.coin_ways(self.v("n"), self.COINS))

    def tile(self):
        """Strips as long as the amount, in units that keep them easy to see."""
        return 12.0, 0.8 if self.total() < 60 else 0.55

    def picture(self, sheet):
        self.gap = 0.25 if self.total() < 60 else 0.1
        return super().picture(sheet)

    def draw_one(self, sheet, i, item, x, y):
        w, h = self.tile()
        at, unit = x - w / 2 + 0.2, (w - 0.4) / self.v("n")
        for k, (coin, many) in enumerate(zip(self.COINS, item)):
            for _ in range(many):
                hair = min(0.04, 0.15 * unit)
                sheet.add(f"c{k}", i, rectangle(at + hair, at + coin * unit - hair, y - h / 2 + 0.06, y + h / 2 - 0.06))
                at += coin * unit

    def describe(self, item):
        plural = {"penny": "pennies"}
        return ", ".join(f"{many} {self.NAMES[c] if many == 1 else plural.get(self.NAMES[c], self.NAMES[c] + 's')}" for c, many in zip(self.COINS, item) if many)

    def formulas(self):
        return rf"\mathrm{{{self.v('n')}\ cents:\ {self.total()}\ way{'' if self.total() == 1 else 's'}}}", ""

    def readout(self):
        return ["blue: quarter, yellow: dime,", "purple: nickel, green: penny", *self.tally()]


class Binomial(Gallery):
    """Why the expansion of (a + b)^n has binomial coefficients in it."""
    about, title = "binomial", "Binomial theorem"
    also = ("letters",)
    dials = (("n", "power", 3, 1, 7, r"power|exponent|degree|n", "power"),)
    letters = "ab"

    def update(self, params):
        super().update(params)
        self.letters = params.get("letters", self.letters)

    def key(self):
        return (self.v("n"), self.letters), ()

    def carry_over(self):
        return super().carry_over() | {"letters": self.letters}

    def total(self):
        return 2 ** self.v("n")

    def items(self):
        n = self.v("n")
        return sorted((tuple(int(b) for b in f"{k:0{n}b}") for k in range(2**n)), key=lambda word: (sum(word), word))

    def tile(self):
        return self.v("n"), 0.95

    def term(self, k):
        n, (a, b) = self.v("n"), self.letters
        power = lambda c, p: "" if p == 0 else c if p == 1 else f"{c}^{p}"  # noqa: E731
        return ("" if comb(n, k) == 1 else str(comb(n, k))) + power(a, n - k) + power(b, k)

    def picture(self, sheet):
        self.all, n = self.items(), self.v("n")
        self.place_columns(sheet, [[w for w in self.all if sum(w) == k][::-1] for k in range(n + 1)], feet=[f"${self.term(k)}$" for k in range(n + 1)])
        return len(self.all)

    def draw_one(self, sheet, i, item, x, y):
        for k, v in enumerate(item):
            self.chip(sheet, i, x + k - (len(item) - 1) / 2, y, v, f"${self.letters[v]}$", 0.42)

    def describe(self, item):
        return " ".join(f"${self.letters[v]}$" for v in item)

    def formulas(self):
        n, (a, b) = self.v("n"), self.letters
        return rf"({a} + {b})^{{{n}}}", "= " + " + ".join(self.term(k) for k in range(n + 1))

    def readout(self):
        return [f"one letter from each of {self.v('n')} brackets,", "like terms stacked together", *self.tally()]


# ---- Single pictures ---------------------------------------------------------

class Pascal(Counting):
    """Pascal's triangle, and the patterns in it."""
    about, title = "pascal", "Pascal's triangle"
    parts_called = (("odd numbers", r"(?:the )?(?:odd numbers?|blue ones)", "layers.c0", 1), ("row sums", r"(?:the )?(?:row )?(?:sums|totals)", "layers.yellow", 1), ("ones being added", r"(?:the )?(?:green (?:ones|numbers)|(?:hockey )?stick|ones being added)", "layers.c3", 1),)
    dials = (("n", "rows", 8, 1, 33, r"rows?|layers?|n", "number of rows"),)
    options = (("view", "show", {"adding": "adding", "odd": "odd", "sums": "sums", "stick": "stick"}, "adding",
                ((r"(?:the |only )*(?:odd|even)(?: (?:numbers?|ones|entries))?|(?:the )?(?:sierpi\w+|pattern)(?: triangle| pattern)?", "odd", "odd numbers"), (r"(?:the )?(?:row )?(?:sums?|totals?)(?: of (?:the |each )?rows?)?", "sums", "row sums"),
                 (r"(?:the |a )?(?:hockey[ -]?)?stick(?: (?:pattern|identity))?", "stick", "hockey stick"), (r"(?:the )?(?:adding|addition)|how (?:it|they) adds?(?: up)?|plain", "adding", "each is the sum of two above"))),)
    forgets = False

    def key(self):
        return *super().key(), self.chosen

    def cell(self) -> tuple[int, int]:
        """The row and place that was clicked, or one worth looking at."""
        rows = self.v("n")
        if self.chosen is not None and self.chosen < rows * (rows + 1) // 2:
            row = int((np.sqrt(8 * self.chosen + 1) - 1) / 2)
            return row, self.chosen - row * (row + 1) // 2
        row = min(rows - 1, 6 if self.o["view"].value == "stick" else 4)
        return row, min(row, 3 if self.o["view"].value == "stick" else 2)

    def picture(self, sheet):
        rows, view, (row, place) = self.v("n"), self.o["view"].value, self.cell()
        marks = {(row, place): "c1"}
        if view == "adding" and row:
            marks |= {(row - 1, j): "c3" for j in (place - 1, place) if 0 <= j < row}
        if view == "stick" and place:
            marks |= {(j, place - 1): "c3" for j in range(place - 1, row)}
        boxes = []
        for i in range(rows):
            for j in range(i + 1):
                x, y, value = j - i / 2, -0.88 * i, comb(i, j)
                boxes.append((x - 0.46, x + 0.46, y - 0.43, y + 0.43))
                if view == "odd":
                    layer = "c0" if value % 2 else "back"
                elif view == "sums":
                    layer = "wash"
                else:
                    layer = marks.get((i, j), "back")
                sheet.add(layer, i, circle((x, y), 0.43))
                if rows <= 21 or value < 1000 and rows <= 26:
                    sheet.add("dark" if layer[0] == "c" else "ink", i, text(str(value), (x, y - 0.12), 0.34, "center", max_width=0.72))
            if view == "sums":
                sheet.add("yellow", i, text(f"$2^{{{i}}} = {2**i}$", (rows / 2 + 0.9, -0.88 * i - 0.12), min(0.42, 0.42), "left"))
        self.boxes = np.array(boxes)
        half = max(rows / 2 + 0.3, 2.5)
        self.extent = (-half, half + (3.6 if view == "sums" else 0), -0.88 * (rows - 1) - 0.6, 0.6)
        return rows

    def redraw(self):
        super().redraw()
        if self.chosen is None or self.o["view"].value in ("adding", "stick"):
            self.glow.draw()  # it's coloured in already

    def formulas(self):
        (n, k), view, rows = self.cell(), self.o["view"].value, self.v("n")
        whole = rf"\binom{{{n}}}{{{k}}} = {comb(n, k)}"
        if view == "sums":
            return rf"\sum_k \binom{{n}}{{k}} = 2^n", ""
        if view == "odd":
            odd = sum(comb(i, j) % 2 for i in range(rows) for j in range(i + 1))
            return rf"\mathrm{{{odd}\ of\ {rows * (rows + 1) // 2}\ are\ odd}}", ""
        if view == "stick" and 0 < k:
            parts = [comb(j, k - 1) for j in range(k - 1, n)]
            return " + ".join(map(str, parts if len(parts) < 9 else [*parts[:3], r"\ldots", *parts[-2:]])) + f" = {comb(n, k)}", whole
        if 0 < k < n:
            return whole, f"{comb(n - 1, k - 1)} + {comb(n - 1, k)} = {comb(n, k)}"
        return whole, ""

    def readout(self):
        (n, k), view = self.cell(), self.o["view"].value
        said = {"adding": [f"row {n}, place {k} (both from 0):", f"ways to choose {k} of {n}"], "odd": ["blue: odd numbers", "32 rows look best"], "sums": ["each row adds up to", "twice the one before"], "stick": ["the green ones add up", "to the yellow one"]}[view]
        return [*said, "", "click a number"]

    def said(self, s):
        if m := re.search(r"\brow (\d+),? (?:and )?(?:place|entry|column|number|position) (\d+)\b", s):
            row, place = int(m[1]), int(m[2])
            if row >= self.v("n") or place > row:
                raise RequestError(f"The rows go from 0 to {self.v('n') - 1}, and row {row} has places 0 to {row}.")
            self.choose_item(row * (row + 1) // 2 + place)
            return f"row {row}, place {place}"
        return super().said(s)


class Tree(Counting):
    """One choice after another: the numbers of options multiply."""
    about, title = "tree", "Counting tree"
    also = ("stages", "names")
    stages, names = (3, 2, 2), ("shirts", "trousers", "hats")
    BIGGEST = 240

    def setup(self, params):
        self.stages = tuple(params.get("stages") or self.stages)
        self.names = tuple(params.get("names") or (self.names if "stages" not in params else ("",) * len(self.stages)))
        if not 1 <= len(self.stages) <= 5 and not set(self.stages) == {2}:
            raise RequestError("A tree can have up to 5 choices, one after another.")
        if min(self.stages) < 1 or np.prod(self.stages) > self.BIGGEST:
            raise RequestError(f"That tree would have {int(np.prod(self.stages)):,} ends; I can draw up to {self.BIGGEST}.")
        shown = self.stages[:4]
        self.dials = tuple((f"s{i}", self.names[i] if self.names[i] not in ("flip", "roll", "") else f"choice {i + 1}", n, 1, 10, "|".join([rf"choice {i + 1}", *([self.names[i]] if self.names[i] else [])]), f"options at choice {i + 1}")
                           for i, n in enumerate(shown)) if not self.fixed_size() else ()
        super().setup(params)

    def grown(self, request):
        change = read_change(request, r"(?:stages?|levels?|choices?|steps?|rounds?|flips?|rolls?|tosse?s?|coins?|dice|die|kinds?|categor(?:y|ies)|sets?|branch(?:es)?)")
        if change is None:
            return None
        sizes, names = list(self.sizes()), list(self.names)
        size, name = (sizes[-1], names[0]) if self.fixed_size() else (2, "")
        if change.verb == "count" or change.verb == "add" and not change.rest and (change.named or change.many > 1):
            many = change.many - len(sizes) if change.verb == "count" else change.many
            sizes, names = (sizes + [size] * many, names + [name] * many) if many >= 0 else (sizes[:many], names[:many])
        elif change.verb == "add" and not self.fixed_size() and (m := re.fullmatch(r"(?:(\d+) )?([a-z]+)", f"{change.many} {change.rest}" if change.many > 1 else change.rest)) and m[2] not in names and (m[1] or change.named):
            sizes, names = [*sizes, int(m[1] or 2)], [*names, m[2]]
        elif change.verb == "remove" and (change.rest in names and change.rest or change.named and not change.rest):
            i = names.index(change.rest) if change.rest else change.nth
            sizes, names = keep_all_but(sizes, i, 1, "choices"), keep_all_but(names, i, 1, "choices")
        else:
            return None
        return {"about": self.about, "stages": tuple(sizes), "names": tuple(names)}, " x ".join(map(str, sizes))

    def fixed_size(self):
        return self.names[0] in ("flip", "roll")

    def needs_rebuild(self, params):
        return True

    def carry_over(self):
        return {"about": self.about, "stages": self.sizes(), "names": self.names}

    def sizes(self):
        return tuple(self.v(f"s{i}") if f"s{i}" in self.d else n for i, n in enumerate(self.stages))

    def key(self):
        return self.sizes(), (), self.chosen

    def label(self, stage, i):
        name = self.names[stage]
        return "HT"[i] if name == "flip" else str(i + 1) if name == "roll" else chr(65 + i) if stage == 0 else str(i + 1) if stage == 1 else chr(97 + i)

    def settle(self):
        """Don't let the sliders make more ends than can be drawn."""
        for i in range(len(self.stages)):
            if f"s{i}" in self.d:
                others = int(np.prod([n for j, n in enumerate(self.sizes()) if j != i]))
                self.limit(f"s{i}", max(1, min(10, self.BIGGEST // others)))

    def picture(self, sheet):
        sizes = self.sizes()
        total = int(np.prod(sizes))
        self.total = total
        tall = max(total, 4) * 1.0
        wide = tall * flat_plane_ratio()
        step = wide / (len(sizes) + 0.75)
        chosen = self.chosen if self.chosen is not None and self.chosen < total else None
        boxes, below = np.zeros((total, 4)), total
        before = [np.array([0.0, tall / 2])]
        start = 0.012 * wide
        sheet.add("ink", 0, circle(before[0], start))
        named = [name for name in self.names if name and not self.fixed_size()]
        for stage, size in enumerate(sizes):
            below //= size
            radius = min(0.44 * tall / total * below, 0.055 * tall, 0.2 * step)
            now = []
            for a, parent in enumerate(before):
                for b in range(size):
                    k = a * size + b
                    at = np.array([(stage + 1) * step, tall - (k + 0.5) * tall / total * below])
                    now.append(at)
                    on = chosen is not None and chosen // below == k
                    sheet.add("gold" if on else "lines", stage + 1, corners([parent, at]))
                    layer = f"c{b % 10}"
                    sheet.add(layer, stage + 1, circle(at, radius))
                    sheet.add("dark", stage + 1, text(self.label(stage, b), at - [0, 0.27 * radius], 1.35 * radius, "center", max_width=1.5 * radius))
            if named:
                sheet.add("muted", stage + 1, text(f"{size} {self.names[stage]}", ((stage + 1) * step, tall + 0.035 * tall), 0.042 * tall, "center", max_width=0.9 * step))
            before = now
        r = 0.45 * tall / total
        for k, at in enumerate(before):
            boxes[k] = at[0] - max(r, radius), at[0] + max(r, radius) + 0.4 * step, at[1] - r, at[1] + r
            if total <= 40:
                sheet.add("muted", len(sizes) + 1, text(self.outcome(k), (at[0] + 1.6 * radius, at[1] - 0.17 * min(1.0, tall / total)), min(0.55, 0.05 * tall), max_width=0.42 * step))
        self.boxes = boxes
        self.extent = (-0.02 * wide, wide * (1.0 if total <= 40 else 0.93), 0, tall * (1.1 if named else 1.0))
        return len(sizes) + 1

    def redraw(self):
        super().redraw()
        self.glow.draw()

    def outcome(self, k) -> str:
        out = []
        for stage in reversed(range(len(self.sizes()))):
            k, b = divmod(k, self.sizes()[stage])
            out.append(self.label(stage, b))
        return " ".join(out[::-1])

    def formulas(self):
        return r" \times ".join(map(str, self.sizes())) + f" = {self.total}", ""

    def readout(self):
        picked = [f"number {self.chosen + 1}:  {self.outcome(self.chosen)}"] if self.chosen is not None and self.chosen < self.total else ["click an end to trace its path"]
        return [f"{self.total} different outcomes", *picked]


class Paths(Counting):
    """Shortest ways across a grid."""
    about, title = "paths", "Paths on a grid"
    parts_called = (("path", r"(?:the )?(?:yellow )?(?:path|route|way|line)", "layers.gold", 0), ("grid", r"(?:the )?(?:grid|streets)(?: ?lines)?", "layers.lines", 0),)
    dials = (("a", "steps right", 5, 0, 12, r"(?:steps )?(?:right|across)|columns|width|a", "steps right"), ("b", "steps up", 3, 0, 12, r"(?:steps )?up|rows|height|b", "steps up"))
    options = (("counts", "ways to each corner", {"show": "yes", "hide": "no"}, "yes",
                ((r"(?:hide|no|without|remove)(?: the)? (?:counts?|numbers|ways)", "no", "numbers hidden"), (r"(?:the )?(?:counts?|numbers|ways)(?: to each corner)?", "yes", "numbers shown"))),)

    def extra_controls(self):
        self.which = Slider("path number", 1, 1, 56, 1, lambda v: f"{v:.0f}")
        return [self.which]

    def settle(self):
        total = comb(self.v("a") + self.v("b"), self.v("a"))
        if self.which.high != total or total == 1:
            old = max(1.0, (self.which.target - self.which.low) / max(self.which.high - self.which.low, 1) * total)
            self.which.low, self.which.high = (1.0, float(total)) if total > 1 else (0.0, 1.0)
            self.which.target = self.which.value = float(np.clip(round(old), 1, total))
            self.which.hidden = total == 1
            self.which.draw()

    def update(self, params):
        super().update(params)
        if set(params) & {"a", "b"}:  # one that turns a few times
            self.which.target = self.which.value = float(max(1, round(0.4 * self.which.high)))
            self.which.draw()

    def key(self):
        return *super().key(), int(self.which.target)

    def path(self):
        return ways.path_at(self.v("a"), self.v("b"), int(self.which.target) - 1)

    def picture(self, sheet):
        a, b = self.v("a"), self.v("b")
        for i in range(a + 1):
            sheet.add("lines", i, corners([(i, 0), (i, b)]) if b else [])
        for j in range(b + 1):
            sheet.add("lines", j, corners([(0, j), (a, j)]) if a else [])
        spots = [(0, 0)]
        for c in self.path():
            spots.append((spots[-1][0] + (c == "R"), spots[-1][1] + (c == "U")))
        for k, (p, q) in enumerate(zip(spots, spots[1:])):
            sheet.add("gold", k, corners([p, q]))
        on = set(spots)
        for i in range(a + 1):
            for j in range(b + 1):
                if self.o["counts"].value == "yes":
                    sheet.add("c1" if (i, j) in on else "back", i + j, circle((i, j), 0.25))
                    sheet.add("dark" if (i, j) in on else "ink", i + j, text(str(comb(i + j, i)), (i, j - 0.07), 0.2, "center", max_width=0.4))
        sheet.add("c4", 0, circle((0, 0), 0.12)) if self.o["counts"].value == "no" else None
        sheet.add("c3", a + b, circle((a, b), 0.12)) if self.o["counts"].value == "no" else None
        self.extent = (-0.4, a + 0.4, -0.4, b + 0.4)
        spare = max(0, 4 - a) / 2
        self.extent = (-0.4 - spare, a + 0.4 + spare, -0.4, b + 0.4)
        return a + b + 1

    def grab(self, point):
        return Chart.grab(self, point)

    def state(self):
        return None

    def put_back(self, state):
        self.settle()

    def knobs(self):
        def put(value):
            set_slider(self.which, value)
        return [*super().knobs(), Knob("path number", r"\bpath(?: number)?\b", lambda: self.which.target, put, self.which.low, self.which.high, whole=True)]

    def formulas(self):
        a, b = self.v("a"), self.v("b")
        return rf"\binom{{{a} + {b}}}{{{a}}} = \binom{{{a + b}}}{{{a}}} = {big(comb(a + b, a))}", ""

    def readout(self):
        way = self.path()
        return [f"{self.v('a')} right and {self.v('b')} up, in any order", way if len(way) <= 24 else "", *(["each corner: the one below", "plus the one to its left"] if self.o["counts"].value == "yes" else [])]

    def said(self, s):
        if re.fullmatch(r" ?(?:(?:show |give )?(?:me )?)?(?:another|a different|a random|a new|the next|next) (?:path|route|way|one) ?", s):
            total = int(self.which.high)
            self.which.target = float(int(self.which.target) % total + 1) if "next" in s else float(np.random.default_rng().integers(1, total + 1))
            self.which.draw()
            return f"path {self.which.target:.0f}"
        return super().said(s)


class Pigeons(Counting):
    """More pigeons than holes."""
    about, title = "pigeons", "Pigeonhole principle"
    parts_called = (("fullest hole", r"(?:the )?(?:fullest|red) (?:holes?|box(?:es)?)", "layers.red", 0), ("pigeons", r"(?:the )?(?:pigeons|birds|dots)", "layers.c0 layers.c4", 1),)
    dials = (("n", "pigeons", 10, 1, 40, r"pigeons|birds|things|n", "number of pigeons"), ("k", "holes", 9, 1, 16, r"holes|boxes|k", "number of holes"))
    options = (("spread", "spread", {"at random": "random", "evenly": "even"}, "random",
                ((r"(?:(?:spread|share|put)(?: them)?(?: out)? )?(?:as )?even(?:ly)?(?: as possible)?", "even", "as evenly as possible"), (r"(?:(?:spread|put)(?: them)?(?: out)? )?(?:at )?random(?:ly)?", "random", "at random"))),)
    seed = 4

    def key(self):
        return *super().key(), self.seed

    def state(self):
        return self.chosen, self.seed

    def put_back(self, state):
        self.chosen, self.seed = state

    def said(self, s):
        if re.fullmatch(r"\s*(?:please )?(?:again|try again|once more|shuffle(?: them)?|mix them up|(?:put|place|drop) them(?: in)? again|another way|re-?shuffle)\s*", s):
            self.seed += 1
            return "put in again"
        return super().said(s)

    def picture(self, sheet):
        n, k = self.v("n"), self.v("k")
        # Drawing all of them at once keeps most in place as the number changes.
        homes = np.arange(n) % k if self.o["spread"].value == "even" else (np.random.default_rng(self.seed).random(40)[:n] * k).astype(int)
        self.held = np.bincount(homes, minlength=k)
        fullest = self.held.max()
        columns = min(range(1, k + 1), key=lambda c: max(c * 1.0, -(-k // c) * flat_plane_ratio()))
        side = max(2, int(np.ceil(np.sqrt(fullest))))
        boxes, seen = [], np.zeros(k, int)
        for h in range(k):
            row, column = divmod(h, columns)
            x, y = column * 1.0, -row * 1.0
            boxes.append((x + 0.04, x + 0.96, y - 0.96, y - 0.04))
            sheet.add("back", 0, rectangle(*boxes[-1]))
            if self.held[h] > 1:
                sheet.add("red" if self.held[h] == fullest else "lines", n + 1, rectangle(*boxes[-1]))
        for i, h in enumerate(homes):
            row, column = divmod(h, columns)
            r, c = divmod(seen[h], side)
            seen[h] += 1
            pitch = 0.8 / side
            sheet.add("c4" if self.held[h] == fullest and fullest > 1 else "c0", i + 1, circle((column + 0.1 + (c + 0.5) * pitch, -row - 0.1 - (r + 0.5) * pitch), 0.4 * pitch))
        self.boxes = np.array(boxes)
        self.extent = (0, columns, -(-(-k // columns)), 0)
        spare = max(0, 3 - columns) / 2
        self.extent = (-spare, columns + spare, *self.extent[2:])
        return n + 2

    def formulas(self):
        n, k = self.v("n"), self.v("k")
        return rf"\lceil {n} / {k} \rceil = {ways.ceiling(n, k)}", ""

    def readout(self):
        n, k = self.v("n"), self.v("k")
        sure = ways.ceiling(n, k)
        lines = [f"some hole must have {'at least ' + str(sure) if sure > 1 else 'one'}", f"the fullest here has {self.held.max()}"]
        if self.chosen is not None and self.chosen < k:
            lines.append(f"hole {self.chosen + 1} has {self.held[self.chosen]}")
        return [*lines, "", "say: again"]


class Overlap(Counting):
    """Inclusion and exclusion: counting things in at least one of several sets."""
    about, title = "overlap", "Inclusion and exclusion"
    also = ("divisors",)
    dials = (("n", "numbers up to", 30, 1, 1000, r"numbers|limit|n", "limit"),)
    divisors = (2, 3)
    SPOTS = {2: [(-1.1, 0.0), (1.1, 0.0)], 3: [(-1.0, 0.82), (1.0, 0.82), (0.0, -0.85)]}
    PLACES = {2: {(1, 0): (-1.9, 0), (0, 1): (1.9, 0), (1, 1): (0, 0), (0, 0): (3.5, -2.0)},
              3: {(1, 0, 0): (-1.75, 1.2), (0, 1, 0): (1.75, 1.2), (0, 0, 1): (0, -1.75), (1, 1, 0): (0, 1.35), (1, 0, 1): (-0.95, -0.2), (0, 1, 1): (0.95, -0.2), (1, 1, 1): (0, 0.28), (0, 0, 0): (-3.5, -2.0)}}

    def update(self, params):
        super().update(params)
        self.divisors = tuple(params.get("divisors", self.divisors))

    def variables(self):
        def put(i):
            def run(value):
                self.divisors = self.allowed([round(value) if k == i else d for k, d in enumerate(self.divisors)])
                self.dirty = True
            return run
        return [Variable(f"{'ABCDE'[i]}: multiples of", lambda i=i: self.divisors[i], put(i), 2.0, 20.0, 1.0) for i in range(len(self.divisors))]

    def spot(self, inside) -> tuple[float, float, float]:
        """Where a part's number goes, and its size."""
        many = len(self.divisors)
        if many < 4:
            return *self.PLACES[many][tuple(map(int, inside))], 0.46 if many == 2 else 0.38
        if not any(inside):
            return (-4.0, -2.1, 0.38) if many == 4 else (-4.1, 1.95, 0.38)
        x, y, room = venn.places(many)[tuple(map(bool, inside))]
        return x, y, float(np.clip(1.4 * room, 0.13, 0.36))

    def key(self):
        return (self.v("n"), self.divisors), ()

    def carry_over(self):
        return super().carry_over() | {"divisors": self.divisors}

    def said(self, s):
        if (m := re.search(r"\b(?:divisible by|multiples of) (\d+(?:(?:,? (?:and|or),? | ?, ?)\d+)+)\s*$", s)) and not re.match(r"\s*(?:please |and |now )*(?:add|include)\b", s):
            self.divisors = self.allowed([int(v) for v in re.findall(r"\d+", m[1])])
            return "divisors set"
        if m := re.fullmatch(r"\s*(?:please |and |now )*(?:remove|drop|delete|take away|get rid of)(?: (?:the |multiples of |set |number |last |one |circle )*)?(\d+)?\s*", s):
            left = [d for d in self.divisors if d != (int(m[1]) if m[1] else self.divisors[-1])]
            if len(left) == len(self.divisors):
                raise RequestError(f"There's no {m[1]} here.")
            self.divisors = self.allowed(left)
            return "one removed"
        if re.fullmatch(r"\s*(?:please |and |now )*(?:add|include) (?:a|another|1|one)(?: more| new| \w+th| third)* (?:set|circle|number|divisor|1|one)\s*", s):
            self.divisors = self.allowed([*self.divisors, next(d for d in (2, 3, 5, 7, 11, 13) if d not in self.divisors)])
            return f"multiples of {self.divisors[-1]} added"
        if m := re.fullmatch(r"\s*(?:please |and |now )*(?:add|include|at)(?: (?:the |a |multiples of |divisible by |third |set |number |by )*)?(\d+(?:(?:,? (?:and|or),? | ?, ?)\d+)*)(?: too| as well)?\s*", s):
            self.divisors = self.allowed([*self.divisors, *(int(v) for v in re.findall(r"\d+", m[1]))])
            return f"multiples of {m[1]} added"
        return super().said(s)

    @staticmethod
    def allowed(divisors) -> tuple:
        if not 2 <= len(divisors) <= venn.MOST or min(divisors) < 2 or max(divisors) > 100 or len(set(divisors)) < len(divisors):
            raise RequestError("I can compare multiples of two to five different numbers from 2 to 100.")
        return tuple(divisors)

    def state(self):
        return self.chosen, self.divisors

    def put_back(self, state):
        self.chosen, self.divisors = state

    def picture(self, sheet):
        many = len(self.divisors)
        self.counts = ways.region_counts(self.v("n"), self.divisors)
        radius, turn = (1.9 if many == 2 else 1.55), np.linspace(0, 2 * np.pi, 97)
        for k, shape in enumerate(venn.SHAPES[many] if many > 3 else ()):
            sheet.add(("main", "gold", "good", "violet", "red")[k], k, corners(venn.outline(shape)))
            x, y, side = venn.label_spots(many)[k]
            sheet.add(f"c{(0, 1, 3, 2, 4)[k]}", k, text(f"multiples of {self.divisors[k]}", (x, y - 0.1), 0.25, side, max_width=1.9))
        for k, (cx, cy) in enumerate(self.SPOTS.get(many, ())):
            ring = corners(np.column_stack([cx + radius * np.cos(turn), cy + radius * np.sin(turn)]))
            sheet.add(("main", "gold", "good")[k], k, ring)
            way = [(-0.72, 0.8), (0.72, 0.8), (0.95, -0.72)][k]
            sheet.add(f"c{(0, 1, 3)[k]}", k, text(f"multiples of {self.divisors[k]}", (cx + way[0] * radius * 1.06, cy + way[1] * radius * 1.03), 0.3, ("right", "left", "left")[k], max_width=2.1))
        for inside, value in self.counts.items():
            x, y, size = self.spot(inside)
            if not value and size < 0.2:
                continue  # too small a corner to say there's nothing in it
            sheet.add("ink" if any(inside) else "muted", many + sum(inside), text(str(value), (x, y - 0.36 * size), size, "center"))
        self.extent = (-4.6, 4.6, -2.45, 2.55)
        return many + many + 1

    def sizes(self):
        n = len(self.divisors)
        return {who: sum(v for inside, v in self.counts.items() if all(inside[k] for k in who)) for size in range(1, n + 1) for who in ways.combinations(range(n), size)}

    def formulas(self):
        sizes = self.sizes()
        total = sum(v for inside, v in self.counts.items() if any(inside))
        if len(self.divisors) == 2:
            return rf"|A \cup B| = {total}", f"= {sizes[0,]} + {sizes[1,]} - {sizes[0, 1]}"
        s = sizes
        if len(self.divisors) > 3:
            sums = [sum(v for who, v in s.items() if len(who) == k) for k in range(1, len(self.divisors) + 1)]
            return rf"|{r' \cup '.join('ABCDE'[:len(sums)])}| = {total}", "= " + "".join(f"{('+' if k % 2 == 0 else '-') if k else ''} {v} " for k, v in enumerate(sums))
        return rf"|A \cup B \cup C| = {total}", rf"= {s[0,]} + {s[1,]} + {s[2,]} - {s[0, 1]} - {s[0, 2]} - {s[1, 2]} + {s[0, 1, 2]}"

    def readout(self):
        total = sum(v for inside, v in self.counts.items() if any(inside))
        by = " or ".join([", ".join(map(str, self.divisors[:-1])), str(self.divisors[-1])])
        spare = next((d for d in (5, 7, 11, 13) if d not in self.divisors), None)
        extra = [] if len(self.divisors) == venn.MOST else ["", f"say: add {spare}"]
        how = ["overlaps were added twice,", "so take them away once"] if len(self.divisors) < 4 else ["each one, less every pair,", "plus every three, less every four" + (", plus all" if len(self.divisors) == 5 else "")]
        return [f"{total} of the first {self.v('n')} numbers", f"divide by {by}", *how, *extra]


class Handshakes(Counting):
    """Everyone shakes hands with everyone else."""
    about, title = "handshakes", "Handshakes"
    parts_called = (("handshakes", r"(?:the )?(?:handshakes|lines|edges)", "layers.main layers.gold layers.lines", 0), ("people", r"(?:the )?(?:people|dots|points)", "layers.c0", 1),)
    dials = (("n", "people", 6, 1, 30, r"people|guests|teams|points|dots|n", "number of people"),)

    def key(self):
        return *super().key(), self.chosen

    def picture(self, sheet):
        n = self.v("n")
        spots = [np.array([2 * np.cos(np.pi / 2 - 2 * np.pi * k / n), 2 * np.sin(np.pi / 2 - 2 * np.pi * k / n)]) if n > 1 else np.zeros(2) for k in range(n)]
        mine = self.chosen if self.chosen is not None and self.chosen < n else None
        for i in range(n):
            for j in range(i + 1, n):
                sheet.add("gold" if mine in (i, j) else "main" if mine is None else "lines", i, corners([spots[i], spots[j]]))
        radius = min(0.2, 0.42 * 4 * np.sin(np.pi / n)) if n > 1 else 0.2
        for k, at in enumerate(spots):
            sheet.add("c1" if k == mine else "c0", 0, circle(at, radius))
            sheet.add("dark", 0, text(letter(k, n), at - [0, 0.25 * radius], 1.4 * radius, "center", max_width=1.5 * radius))
        self.boxes = np.array([(x - radius, x + radius, y - radius, y + radius) for x, y in spots])
        self.extent = (-2.3, 2.3, -2.3, 2.3)
        return n

    def redraw(self):
        super().redraw()
        self.glow.draw()

    def formulas(self):
        n = self.v("n")
        return rf"\binom{{{n}}}{{2}} = \frac{{{n} \times {n - 1}}}{{2}} = {n * (n - 1) // 2}", ""

    def readout(self):
        n = self.v("n")
        return [f"everyone shakes {n - 1} hand{'' if n == 2 else 's'}", "and each handshake takes two", "", "click a person"]


class Birthday(Counting):
    """How likely it is that two people share a birthday."""
    about, title = "birthday", "Birthday problem"
    parts_called = (("chance", r"(?:the )?(?:yellow )?(?:bar|chance|probability)", "layers.c1", 1), ("bars", r"(?:all )?(?:the )?(?:other )?bars", "layers.wash", 1),)
    across = up = True
    snug = (0.5, 0.5)
    dials = (("n", "people", 23, 1, 80, r"people|students|friends|guests|n", "number of people"),)

    def key(self):
        return ("always",), ()

    def picture(self, sheet):
        self.chances = np.array([ways.shared_birthday(k) for k in range(81)])
        return 1

    def framing(self):
        high = max(40, self.v("n") + 8)
        return (-0.06 * high, high), (-0.12, 1.12)

    def grab(self, point):
        return Chart.grab(self, point)

    def redraw(self):
        plane, n = self.plane, self.v("n")
        rise = self.reveal
        self.layers["wash"].draw(*(p for k in range(1, 81) if k != n for p in self.bar(k - 0.42, k + 0.42, 0, self.chances[k] * rise)))
        self.layers["c1"].draw(*self.bar(n - 0.42, n + 0.42, 0, max(self.chances[n] * rise, 0.004)))
        self.layers["muted"].draw()
        ends = plane.segment((plane.x0, 0.5), (plane.x1, 0.5))
        self.layers["lines"].draw(*(dashes(*plane.to_screen(*np.transpose(ends))) if ends else []))
        if ends:
            self.layers["muted"].draw(text("half", (plane.left + 0.1, plane.to_screen(0, 0.5)[0, 1] + 0.08), 0.2))
        self.glow.draw()

    def formulas(self):
        n = self.v("n")
        said = {1: "0", 2: r"1 - \frac{364}{365}", 3: r"1 - \frac{364 \times 363}{365^2}"}.get(n, rf"1 - \frac{{364 \times 363 \times \cdots \times {366 - n}}}{{365^{{{n - 1}}}}}")
        return rf"P = {said} = {self.chances[n]:.4g}" if n > 1 else "P = 0", ""

    def readout(self):
        n = self.v("n")
        return [f"{n} {'people' if n > 1 else 'person'}: {n * (n - 1) // 2} pairs", f"chance two share a birthday:", f"   {100 * self.chances[n]:.3g}%", "", "past half from 23 people on"]


class Poker(Counting):
    """How rare each hand is."""
    about, title = "poker", "Poker hands"
    also = ("hand",)
    SUITS = {"♠": "ink", "♣": "ink", "♥": "c4", "♦": "c4"}

    def setup(self, params):
        super().setup(params)
        self.chosen = params.get("hand", 3)

    def update(self, params):
        super().update(params)
        if "hand" in params:
            self.chosen = params["hand"]

    def needs_rebuild(self, params):
        return "hand" not in params

    def carry_over(self):
        return {"about": self.about, "hand": self.chosen}

    def picture(self, sheet):
        boxes = []
        for i, (name, cards, _, count) in enumerate(ways.HANDS):
            y = -i * 1.0
            boxes.append((-0.15, 18.2, y - 0.47, y + 0.47))
            sheet.add("ink", i, text(name, (0, y - 0.17), 0.5, max_width=4.6))
            for k, card in enumerate(cards.split()):
                x = 5.0 + 1.35 * k
                sheet.add("back", i, rectangle(x, x + 1.25, y - 0.4, y + 0.4))
                sheet.add(self.SUITS[card[-1]], i, text(card, (x + 0.62, y - 0.17), 0.48, "center", max_width=1.05))
            sheet.add("yellow", i, text(f"{count:,}", (14.9, y - 0.17), 0.5, "right"))
            share = 100 * count / comb(52, 5)
            sheet.add("muted", i, text(f"{share:.4f}%" if share < 0.1 else f"{share:.3g}%", (18.0, y - 0.17), 0.45, "right"))
        self.boxes = np.array(boxes)
        self.extent = (-0.3, 18.4, -9.7, 0.7)
        return len(ways.HANDS)

    def formulas(self):
        if self.chosen is None:
            return rf"\binom{{52}}{{5}} = {big(comb(52, 5))}", ""
        _, _, how, count = ways.HANDS[self.chosen]
        return f"{how} = {big(count)}" if how != str(count) else how, ""

    def readout(self):
        lines = [f"{comb(52, 5):,} hands of 5 cards"]
        if self.chosen is not None:
            name, _, _, count = ways.HANDS[self.chosen]
            lines += [name.lower() + ":", f"   1 in {comb(52, 5) / count:,.3g}" if comb(52, 5) / count < 1000 else f"   1 in {round(comb(52, 5) / count):,}"]
        return [*lines, "", "click a hand"]


class Hanoi(Counting):
    """Moving a tower, one disk at a time."""
    about, title = "hanoi", "Tower of Hanoi"
    parts_called = (("biggest disk", r"(?:the )?(?:biggest|largest|bottom) dis[kc]", "biggest", 1), ("smallest disk", r"(?:the )?(?:smallest|top) dis[kc]", "layers.c0", 1), ("disks", r"(?:all )?(?:the )?(?:dis[kc]s|tower)", "layers.c0 layers.c1 layers.c2 layers.c3 layers.c4 layers.c5 layers.c6 layers.c7", 1), ("pegs", r"(?:the )?(?:pegs|poles|base)", "layers.back", 1),)
    dials = (("n", "disks", 4, 1, 8, r"disks?|discs?|rings?|n", "number of disks"),)
    options = (("motion", "motion", {"play": True, "pause": False}, True,
                ((r"(?:pause|stop|freeze|hold)(?: (?:it|there|moving|the motion))?", False, "paused"), (r"(?:play|resume|start|go|animate)(?: (?:it|again|the motion))?", True, "playing"))),)

    def extra_controls(self):
        self.t = Runner("move", 0, 17)
        return [self.t]

    def settle(self):
        moves = 2 ** self.v("n") - 1
        if self.t.high != moves + 2:
            self.t.low, self.t.high = 0.0, moves + 2.0  # a rest at the end
            self.t.increment = 0.5 if moves > 30 else 0.1
            self.t.target = self.t.value = 0.0
            self.t.seconds = max(1.0 * (moves + 2), 3) if moves < 20 else min(0.55 * (moves + 2), 75)
            self.t.show = lambda v: f"{min(int(v + 1e-9), moves)} of {moves}"
            self.t.draw()

    def step(self, dt):
        self.t.running = self.o["motion"].value and self.reveal == 1
        super().step(dt)

    def key(self):
        return (self.v("n"),), ()

    def picture(self, sheet):
        n = self.v("n")
        w = n + 1.6  # each peg's share of the width
        for p in range(3):
            sheet.add("back", 0, rectangle((p + 0.5) * w - 0.08, (p + 0.5) * w + 0.08, 0, n + 0.7))
        sheet.add("back", 0, rectangle(0.1, 3 * w - 0.1, -0.35, 0))
        self.extent = (0, 3 * w, -0.5, max(n + 2.2, 3))
        return 1

    @property
    def biggest(self):
        return self.layers[f"c{self.v('n') - 1}"]

    def stacks(self, move):
        pegs = [list(range(self.v("n")))[::-1], [], []]
        for disk, a, b in ways.hanoi(self.v("n"))[:move]:
            pegs[b].append(pegs[a].pop())
        return pegs

    def redraw(self):
        super().redraw()
        n = self.v("n")
        w, moves = n + 1.6, ways.hanoi(n)
        at = min(self.t.value, float(len(moves)))
        done = int(at + 1e-9)
        part = at - done
        pegs = self.stacks(done)
        spots = {disk: ((p + 0.5) * w, h + 0.5) for p, peg in enumerate(pegs) for h, disk in enumerate(peg)}
        if done < len(moves) and part > 1e-6:
            disk, a, b = moves[done]
            (x, y), over = spots[disk], n + 1.3
            to = ((b + 0.5) * w, len(pegs[b]) + 0.5)
            ease = lambda t: t * t * (3 - 2 * t)  # noqa: E731
            if part < 0.3:
                spots[disk] = x, y + (over - y) * ease(part / 0.3)
            elif part < 0.7:
                spots[disk] = x + (to[0] - x) * ease((part - 0.3) / 0.4), over
            else:
                spots[disk] = to[0], over + (to[1] - over) * ease((part - 0.7) / 0.3)
        for k in range(10):
            paths = [rectangle(x - (disk + 1.6) / 2, x + (disk + 1.6) / 2, y - 0.44, y + 0.44) for disk, (x, y) in spots.items() if disk == k]
            self.layers[f"c{k}"].draw(*(self.moved(p) for p in paths))

    def moved(self, path):
        out = np.zeros_like(path)
        out[:, :2] = self.plane.to_screen(path[:, 0], path[:, 1])
        return out

    def grab(self, point):
        return Chart.grab(self, point)

    def knobs(self):
        def put(value):
            self.o["motion"].set(False)
            self.o["motion"].draw()
            self.t.running, self.t.target = False, float(value)
        return [*super().knobs(), Knob("move", r"\bmoves?\b", lambda: self.t.target, put, 0, 2 ** self.v("n") - 1, whole=True)]

    def formulas(self):
        n = self.v("n")
        return rf"2^{{{n}}} - 1 = {2**n - 1}", ""

    def readout(self):
        n = self.v("n")
        return ["one disk at a time, never", "a bigger one on a smaller", *([f"{2 ** (n - 1) - 1} + 1 + {2 ** (n - 1) - 1}: move the rest,", "the biggest, the rest again"] if n > 1 else [])]


COUNTING = {c.about: c for c in (Choose, Letters, Table, Derangements, Subsets, Groups, Partitions, Catalan, Stars, Tilings, Queens, Change, Binomial, Pascal, Tree, Paths, Pigeons, Overlap, Handshakes, Birthday, Poker, Hanoi)}
