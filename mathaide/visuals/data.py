"""Charts of a list of numbers. They all share the data, so "show it as a pie
chart" or "now the standard deviation" carries it over."""
from __future__ import annotations

import re

import numpy as np
import sympy as sp

from mathaide import style
from mathaide.analysis import Function, x
from mathaide.edits import N, _number
from mathaide.knobs import Knob
from mathaide.linked import Variable
from mathaide.pieces import Choice, EasedPoint, Fill, Slider, Stroke, circle, corners, dashes, rectangle, text, text_width
from mathaide.request import RequestError
from mathaide.stats import MOST_VALUES, correlated, fences, line_of_fit, modes, plain, quartiles
from mathaide.visuals.charts import Chart, Grips, flat_plane_ratio

FRUIT = dict(names=["Apples", "Bananas", "Cherries", "Grapes", "Oranges"], values=[7.0, 4.0, 9.0, 3.0, 6.0])
WEEK = dict(names=["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], values=[12.0, 15.0, 11.0, 18.0, 21.0, 19.0, 16.0])
BUDGET = dict(names=["Rent", "Food", "Travel", "Fun", "Savings"], values=[900.0, 450.0, 200.0, 150.0, 300.0])
TEXTBOOK = dict(values=[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0])
SCORES = dict(values=[float(v) for v in np.clip(np.round(np.random.default_rng(8).normal(70, 11, 80)), 0, 100)])
HEIGHTS = dict(values=[4.0, 7.0, 8.0, 9.0, 10.0, 10.0, 11.0, 12.0, 12.0, 14.0, 15.0, 24.0])
SQUARES = dict(function=x**2)

ORDER = "first second third fourth fifth sixth seventh eighth ninth tenth".split()
ITEM = r"(?:bars?|values?|points?|numbers?|dots?|slices?|columns?|entry|entries|ones?|1|data points?|scores?)"
EVERY = r"(?:everything|(?:all(?: of)?|every|each)(?: (?:the|them|of them))?(?: (?:\w+ )?" + ITEM + r")?|them all|the data)"


class Data(Chart):
    """One list of numbers, perhaps named, or the heights of a function at some points."""
    kind = "data"
    chart = ""
    subjects = {"values", "function"}
    examples = [dict(chart="bars", **FRUIT)]
    most = MOST_VALUES
    up_from_zero = True

    def setup(self, params):
        self.accept(params, "chart", "values", "names", "over", "count", "bins", "sample", "view", "own")
        self.names = list(params.get("names") or [])
        self.span = params.get("over")
        self.own = params.get("own", True)  # whether they're the user's numbers, rather than an example's
        self.source = None
        self.controls = []
        self.uses_function = "function" in params and "values" not in params
        if "function" in params and "values" not in params:
            self._from_function(params)
        else:
            self.numbers = np.array(params.get("values", FRUIT["values"]), float)
        self.check(self.numbers, self.names)
        self.shown = EasedPoint(np.zeros(len(self.numbers)) if self.up_from_zero else self.numbers)
        self.shown.set(self.numbers)
        self.eased = [self.shown]
        self.more_controls(params)

    def more_controls(self, params):
        """Controls and pieces for one kind of chart."""

    def check(self, numbers, names):
        if not 1 <= len(numbers) <= self.most:
            raise RequestError(f"I can show 1 to {self.most} values in this chart." if len(numbers) else "There has to be at least one value.")
        if np.abs(numbers).max() > 1e6 or not np.isfinite(numbers).all():
            raise RequestError("Those numbers don't fit on a chart.")

    # -- Points of a function, such as x^n --

    def _from_function(self, params):
        expr = params["function"]
        self.source = Function(expr)
        self.power = None
        if expr == x or (isinstance(expr, sp.Pow) and expr.base == x and expr.exp.is_Integer and 0 <= expr.exp <= 6):
            self.power = Slider("power $n$ in $x^n$", int(sp.degree(expr, x)), 0, 6, 1, lambda v: f"{v:.0f}")
            self.controls.append(self.power)
        whole = self.span and all(v == round(v) for v in self.span) and self.span[1] - self.span[0] <= 29
        count = params.get("count") or (int(self.span[1] - self.span[0]) + 1 if whole else 9 if self.span else 5)
        if not 2 <= count <= 30:
            raise RequestError("I can take 2 to 30 points of a function.")
        self.count = Slider("number of points", count, 2, 30, 1, lambda v: f"{v:.0f}")
        self.controls.append(self.count)
        self.numbers = self._heights()
        if not np.isfinite(self.numbers).all():
            raise RequestError("That function isn't defined at all of those points.")

    @property
    def f(self):
        return Function(self.expression())

    def places(self) -> np.ndarray:
        """Where each value stands along the bottom."""
        if self.source is None:
            return np.arange(1.0, len(self.numbers) + 1)
        n = int(self.count.target)
        return np.linspace(*self.span, n) if self.span else np.arange(1.0, n + 1)

    def expression(self):
        return self.source.expr if self.power is None else x ** int(self.power.target)

    def _heights(self):
        if self.power is not None and self.expression() != self.source.expr:
            self.source = Function(self.expression())
        return np.broadcast_to(self.source(self.places()), (int(self.count.target),)).copy()

    def step(self, dt):
        if self.source is not None:
            heights = self._heights()
            if len(heights) != len(self.numbers) or not np.array_equal(heights, self.numbers):
                self.put_numbers(heights)
        super().step(dt)

    # -- The numbers themselves --

    def put_numbers(self, numbers, names=None):
        numbers = np.asarray(numbers, float)
        names = self.names if names is None else list(names)
        self.check(numbers, names)
        if len(numbers) != len(self.numbers):
            old = self.shown.value
            start = np.zeros(len(numbers)) if self.up_from_zero else numbers.copy()
            kept = min(len(old), len(numbers))
            start[:kept] = old[:kept]
            self.shown = EasedPoint(start)
            self.eased[0] = self.shown
        self.numbers, self.names = numbers, names
        self.shown.set(numbers)
        self.dirty = True

    def pull(self, i, value):
        """Drag one value, to a round number at this scale."""
        span = np.ptp(self.plane.remember()[0 if self.sideways else 1])
        step = 10.0 ** np.floor(np.log10(span / 25))
        numbers = self.numbers.copy()
        numbers[i] = round(float(value) / step) * step
        try:
            self.put_numbers(numbers)
            self.own = True
        except RequestError:
            pass

    def variables(self):
        """Every value, if there are few enough to take in."""
        n = len(self.numbers)
        if self.source is not None or n > 18:
            return []

        def put(i):
            def run(value):
                numbers = self.numbers.copy()
                numbers[i] = value
                self.put_numbers(numbers)
                self.own = True
            return run
        low = 0.0 if self.numbers.min() >= 0 else None
        names = self.names if len(self.names) == n else [f"{self.called} {i + 1}" for i in range(n)]
        return [Variable(name, lambda i=i: float(self.numbers[i]), put(i), low, across=2 if n <= 8 else 3) for i, name in enumerate(names)]

    called = "value"

    sideways = False  # values run along the bottom rather than up

    def state(self):
        return self.numbers.copy(), list(self.names)

    def put_back(self, state):
        self.put_numbers(*state)

    def needs_rebuild(self, params):
        return True

    def carry_over(self):
        kept = {"own": self.own} | ({"names": self.names} if self.names else {})
        if self.source is not None:
            return kept | {"function": self.expression(), "count": int(self.count.target)} | ({"over": self.span} if self.span else {})
        return kept | {"values": self.numbers.tolist()}

    # -- Changing it by talking about it --

    def tidy(self, s):
        if self.source is not None:
            s = re.sub(r"\b(more|fewer|less) (?:points?|values?|bars?|dots?|numbers?|data)\b", lambda m: f"{'increase' if m[1] == 'more' else 'reduce'} the number of points", s)
        if self.source is not None and self.power is not None:
            s = re.sub(r"\b(square|cube) (?:them|it|the \w+|x|everything)\b", lambda m: f"set the power to {2 if m[1] == 'square' else 3}", s)
        return s

    def knobs(self):
        if self.source is None:
            return []
        power = [Knob("power", r"\b(?:the )?(?:power|exponent|degree|n)\b", lambda: self.power.target, self._turn(self.power), 0, 6, whole=True)] if self.power else []
        return power + [Knob("number of points", r"\b(?:the )?(?:number of |more |fewer )?(?:points?|values?|numbers?|bars?|dots?|data)\b", lambda: self.count.target, self._turn(self.count), 2, 30, whole=True)]

    @staticmethod
    def _turn(slider):
        def put(v):
            slider.target = float(v)
            slider.draw()
        return put

    def _which(self, words: str) -> int | None:
        """The value meant by "the third bar", "bar 3", "the last one" or its name."""
        words = re.sub(r"^\s*(?:the|its)\s+|'?\s?s?\s+" + ITEM + r"\s*$", "", f"{words.strip()} ").strip()
        n = len(self.numbers)
        for i, name in enumerate(self.names):
            if re.fullmatch(rf"{re.escape(name.lower())}s?|{re.escape(name.lower().rstrip('s'))}", words):
                return i
        if m := re.fullmatch(rf"(?:{ITEM} )?(?:number )?(\d+)(?:st|nd|rd|th)?|{ITEM} (\d+)", words):
            i = int(m[1] or m[2]) - 1
        elif words in ORDER:
            i = ORDER.index(words)
        elif words in ("last", "final", "rightmost"):
            i = n - 1
        elif words in ("biggest", "tallest", "largest", "highest", "greatest", "maximum"):
            i = int(np.argmax(self.numbers))
        elif words in ("smallest", "shortest", "lowest", "least", "minimum"):
            i = int(np.argmin(self.numbers))
        elif words == "middle":
            i = n // 2
        elif words == "outlier":
            low, high = fences(self.numbers)
            out = np.flatnonzero((self.numbers < low) | (self.numbers > high))
            if not len(out):
                raise RequestError("There's no outlier here.")
            i = int(out[np.argmax(np.abs(self.numbers[out] - np.median(self.numbers)))])
        else:
            return None
        if not 0 <= i < n:
            raise RequestError(f"There are only {n} values.")
        return i

    def said(self, s):
        s = re.sub(r"(?<=\w) (?:and )?then\b", ",", s)
        s = re.sub(r"\b(?:please|now|then|can you|could you|just|also)\b", " ", s)
        s = re.sub(r"\bhalve\b(?! the| all| every)", "0.5", s) if re.search(r"\b(?:by|to|as) halve\b", s) else s
        s = re.sub(r"\s+", " ", s).strip()
        before = self.numbers, self.names
        try:
            change = self._read_change(s) or self._read_several(s)
        finally:
            self.numbers, self.names = before
        if change is None:
            return None
        if self.source is not None:
            raise RequestError("These values come from a function. Change its power or the number of points, or give me your own numbers.")
        numbers, names, note = change
        self.put_numbers(numbers, names)
        self.own = True
        return note

    def _read_several(self, s):
        """ "Make apples 5 and bananas 8", each part following on from the last."""
        clauses = [c.strip() for c in re.split(r"\s*(?:,|\band\b)\s*", s) if c.strip()]
        verb, notes = "", []
        if len(clauses) < 2:
            return None
        for clause in clauses:
            change = self._read_change(clause) or (self._read_change(f"{verb} {clause}") if verb else None)
            if change is None:
                return None
            verb = clause.split()[0] if re.match(r"(?:double|triple|halve|remove|delete|raise|increase|lower|decrease|add)\b", clause) else verb
            self.numbers, self.names = np.asarray(change[0], float), list(change[1])
            notes.append(change[2])
        return self.numbers, self.names, "; ".join(notes)

    def _read_change(self, s):
        v, names = self.numbers, self.names
        if (m := re.fullmatch(rf"(?:(?:use|try|with|for|set|change|make|let|show|do|how about|what about)(?: me)?(?: (?:it|them|the \w+|these|this))?(?: (?:to|be|of|for|with|[a-z]+))? )?({N}(?:(?: ?, ?| and | |, and ){N})+)", s)):
            given = [_number(n) for n in re.findall(N, m[1])]
            if len(given) >= 3:
                return np.array(given), [], f"{len(given)} new values"
        every, each = rf"(?:of )?{EVERY}", ITEM
        if m := re.fullmatch(rf"(add|subtract|take(?: away)?|remove) ({N}) (?:to|from) {EVERY}", s) or re.fullmatch(rf"(increase|raise|decrease|lower|reduce) {EVERY} by ({N})", s):
            by = _number(m[2]) * (1 if m[1] in ("add", "increase", "raise") else -1)
            return v + by, names, f"every value {'+' if by > 0 else '-'} {abs(by):g}"
        if m := re.fullmatch(rf"(double|triple|halve|multiply|divide|scale) {every}(?: by ({N}))?", s):
            by = {"double": 2, "triple": 3, "halve": 0.5}.get(m[1]) or (_number(m[2]) if m[2] else None)
            if by is None or by == 0:
                return None
            return v * (1 / by if m[1] == "divide" else by), names, f"every value x {1 / by if m[1] == 'divide' else by:g}"
        if m := re.fullmatch(rf"(?:sort|order|arrange|rank)(?: (?:it|them|the \w+|everything|{EVERY}))?(?: (?:by|from|in|with))?(.*)", s):
            down = re.search(r"descend|(?:big|high|larg|tall|great|most)\w*(?: value)?(?: first| to)|decreas", m[1])
            order = np.argsort(-v if down else v, kind="stable")
            return v[order], [names[i] for i in order] if names else [], "sorted"
        if re.fullmatch(r"(?:give me |show me |use |try |make )?(?:some )?(?:new|random|other|different|another set of) (?:data|numbers|values)|(?:shuffle|randomi[sz]e)(?: (?:it|them|the \w+))?", s):
            rng = np.random.default_rng()
            middle, spread = v.mean(), max(v.std(), 0.15 * abs(v.mean()), 1.0)
            new = np.round(rng.normal(middle, spread, len(v)), 0 if spread > 2 else 1)
            return np.abs(new) if v.min() >= 0 else new, names, "new data"
        if re.fullmatch(r"(?:add|include|put in|throw in|give me)(?: in)? (?:an?|another|1) (?:\w+ )?outlier", s):
            q1, middle, q3 = quartiles(v)
            return np.append(v, np.ceil(q3 + 3 * max(q3 - q1, 0.2 * abs(middle), 1.0))), [*names, "Outlier"] if names else [], "added an outlier"
        if m := re.fullmatch(rf"(?:add|include|insert|append|put in)(?: in)?(?: (?:a|an|the|another|1)\b)?(?: (?:new|more|extra)\b)?(?: {each}\b)?(?: (?:of|at|for|with|called|named|height|value))*((?: ?(?:,|and|{N}|[a-z][a-z'-]*))*)", s):
            return self._add(m[1])
        if m := re.fullmatch(rf"(?:remove|delete|drop|take away|take out|get rid of|lose|hide)(?: (.+))", s):
            exact = re.fullmatch(rf"(?:the |a )?({N})", m[1])
            if exact and (here := np.flatnonzero(np.isclose(v, _number(exact[1])))).size:
                i = int(here[0])
            else:
                i = self._which(re.sub(rf"^(?:a|1|an) {ITEM}$", "last", m[1]))
            if i is None:
                return None
            return np.delete(v, i), [n for j, n in enumerate(names) if j != i], f"removed {names[i] if names else plain(v[i])}"
        if m := re.fullmatch(rf"(?:change|replace|swap|turn) (?:the |a )?({N}) (?:to|with|for|into|by) (?:a |an )?({N})", s):
            here = np.flatnonzero(np.isclose(v, _number(m[1])))
            if not len(here):
                raise RequestError(f"There's no {plain(_number(m[1]))} here.")
            return self._with(int(here[0]), _number(m[2]))
        if m := re.fullmatch(rf"(double|triple|halve) (.+)", s):
            if (i := self._which(m[2])) is not None:
                return self._with(i, v[i] * {"double": 2, "triple": 3, "halve": 0.5}[m[1]])
        if m := re.fullmatch(rf"(raise|increase|lift|lower|decrease|reduce|drop) (.+?)(?: by ({N}))?", s):
            if (i := self._which(m[2])) is not None:
                by = _number(m[3]) if m[3] else max(1.0, 0.25 * abs(v[i]))
                return self._with(i, v[i] + by * (1 if m[1] in ("raise", "increase", "lift") else -1))
        if m := re.fullmatch(rf"(?:move|push|drag|pull|nudge|bring|shift) (.+?) (up|down|higher|lower)(?: by ({N}))?", s):
            if (i := self._which(m[1])) is not None:
                by = _number(m[3]) if m[3] else max(1.0, 0.25 * abs(v[i]))
                return self._with(i, v[i] + by * (1 if m[2] in ("up", "higher") else -1))
        if m := re.fullmatch(rf"(?:make|let) (.+?) (?:a (?:little|bit) |a little bit )?(bigger|taller|higher|larger|longer|smaller|shorter|lower)(?: by ({N}))?", s):
            if (i := self._which(m[1])) is not None:
                by = _number(m[3]) if m[3] else max(1.0, 0.25 * abs(v[i]))
                return self._with(i, v[i] + by * (1 if m[2] in ("bigger", "taller", "higher", "larger", "longer") else -1))
        if m := re.fullmatch(rf"(?:(?:set|change|make|move|put|turn|let|drag) )?(.+?) ?(?:to be|to|be|is|=|equals?|at|equal to|should be)? ?({N})", s):
            if (i := self._which(m[1])) is not None:
                return self._with(i, _number(m[2]))
        return None

    def _with(self, i, value):
        numbers = self.numbers.copy()
        numbers[i] = value
        return numbers, self.names, f"{self.names[i] if self.names else f'value {i + 1}'}: {plain(self.numbers[i])} -> {plain(value)}"

    def _add(self, what):
        pairs, words = [], []
        for number, word in re.findall(rf"({N})|([a-z][a-z'-]*)", what):
            if word and word not in ("and", "a", "an", "of", "at", "with", "value", "another", "more", "bar", "slice", "number", "score", "entry", "piece", "new", "extra"):
                words.append(word)
            elif number:
                pairs.append((" ".join(words), _number(number)))
                words = []
        if words and pairs and not pairs[-1][0]:  # "add 4 bananas"
            pairs[-1] = (" ".join(words), pairs[-1][1])
        elif words:
            return None
        if not pairs:
            pairs = [("", float(np.round(self.numbers.mean())))]
        names = [*self.names, *(name.capitalize() or f"No. {len(self.names) + i + 1}" for i, (name, _) in enumerate(pairs))] if self.names else []
        return np.append(self.numbers, [value for _, value in pairs]), names, "added " + ", ".join(plain(value) for _, value in pairs)

    # -- Drawing help --

    def symbol(self) -> str:
        return "" if self.source is None else Function(self.expression()).latex

    def tags(self, places, room) -> list:
        """Names under the axis, small enough not to touch."""
        names = self.names or ([plain(p) for p in places] if len(places) <= 30 else [])
        if not names:
            return []
        plane = self.plane
        slot = 0.92 * room * plane.x_scale
        size = min(0.22, *(slot / max(text_width(n, 1.0), 0.1) for n in names))
        if size < 0.09:
            return []
        floor = float(np.clip(plane.to_screen(0, 0)[0, 1], plane.bottom + 0.35, plane.top))
        return [text(n, (sx, floor - 0.1 - size), size, "center") for n, p in zip(names, places)
                if plane.left + 0.1 < (sx := plane.to_screen(p, 0)[0, 0]) < plane.right - 0.1]

    def level(self, height, dashed=True) -> list:
        """A horizontal line right across."""
        plane = self.plane
        if not plane.y0 <= height <= plane.y1:
            return []
        sy = plane.to_screen(0, height)[0, 1]
        return dashes((plane.left, sy), (plane.right, sy)) if dashed else [corners([(plane.left, sy), (plane.right, sy)])]

    def upright(self, at, low, high) -> list:
        """A vertical line between two heights, given as fractions of the plot."""
        plane = self.plane
        if not plane.x0 <= at <= plane.x1:
            return []
        sx = plane.to_screen(at, 0)[0, 0]
        return [corners([(sx, plane.bottom + low * (plane.top - plane.bottom)), (sx, plane.bottom + high * (plane.top - plane.bottom))])]


def tall_enough(values, from_zero=True) -> tuple[float, float]:
    low, high = float(np.min(values)), float(np.max(values))
    if from_zero:
        low, high = min(low, 0.0), max(high, 0.0)
    size = high - low or max(abs(high), 1.0)
    return low - (0.13 if low >= 0 and from_zero else 0.18) * size, high + 0.15 * size


class Bars(Data):
    chart, title = "bars", "Bar graph"
    across = False
    most = 40

    def more_controls(self, params):
        self.average = Choice("line at the mean", {"off": False, "on": True}, False)
        self.controls.append(self.average)
        self.rising, self.falling = Fill(style.MAIN, 0.6, outline=2), Fill(style.HANDLE, 0.5, outline=2)
        self.line, self.words, self.amounts = Stroke(style.ACCENT, 4), Fill(style.INK), Fill(style.INK)
        self.tops = Grips(self, lambda i, _, y: self.pull(i, y), 0.08)
        self.grips = [self.tops] if self.source is None else []
        self.under = [self.rising, self.falling]
        self.over = [self.line, self.words, self.amounts, self.tops.dots]

    def framing(self):
        n = len(self.numbers)
        return (0.25 if n > 1 else 0.0, n + 0.75), tall_enough(self.numbers)

    def redraw(self):
        v = self.shown.value * self.reveal
        at = np.arange(1, len(v) + 1)
        for piece, wanted in ((self.rising, v >= 0), (self.falling, v < 0)):
            piece.draw(*(p for i in np.flatnonzero(wanted) for p in self.bar(at[i] - 0.36, at[i] + 0.36, min(v[i], 0), max(v[i], 0))))
        self.line.draw(*(self.level(self.shown.value.mean()) if self.average.value else []))
        self.words.draw(*self._labels(at))
        size = min(0.22, 0.75 * self.plane.x_scale / max(text_width(plain(t), 1.0) for t in self.numbers))
        self.amounts.draw(*(text(plain(self.numbers[i]), (self.plane.to_screen(at[i], 0)[0, 0], top + (0.14 if v[i] >= 0 else -0.14 - size)), size, "center") for i in range(len(v))
                            if size > 0.09 and self.plane.bottom + 0.3 < (top := self.plane.to_screen(0, v[i])[0, 1]) < self.plane.top - 0.3 and self.plane.shows(at[i], np.clip(v[i], self.plane.y0, self.plane.y1))))
        self.tops.draw(at if self.grips else [], v if self.grips else [])

    def _labels(self, at):
        if self.source is not None:  # named by the x they come from
            self.names, names = [plain(p) for p in self.places()], self.names
            drawn = self.tags(at, 1.0)
            self.names = names
            return drawn
        return self.tags(at, 1.0) if self.names else []

    def switches(self):
        return [(r"\b(?:hide|remove|no|without|turn off)(?: the)? (?:mean|average)(?: line)?\b", self.choose(self.average, False, "mean line hidden"))] + \
            [(r"\b(?:show|add|draw|with|mark|turn on)(?: me)?(?: the| a)? (?:line at the )?(?:mean|average) line\b|\bline at the (?:mean|average)\b", self.choose(self.average, True, "line at the mean"))]

    def formulas(self):
        mean = self.numbers.mean()
        return (self.symbol(), rf"\bar{{x}} = {plain(mean)}") if self.source is not None else (rf"\mathrm{{total}} = {plain(self.numbers.sum())}", rf"\mathrm{{mean}} = {plain(mean)}")

    def readout(self):
        top, low = int(np.argmax(self.numbers)), int(np.argmin(self.numbers))
        call = (lambda i: self.names[i]) if self.names else (lambda i: f"$x$ = {plain(self.places()[i])}" if self.source is not None else f"bar {i + 1}")
        lines = [f"tallest: {call(top)}, {plain(self.numbers[top])}", f"shortest: {call(low)}, {plain(self.numbers[low])}"]
        return lines + (["", "drag the top of a bar"] if self.grips else [])


class Line(Bars):
    chart, title = "line", "Line graph"
    most = 200

    def more_controls(self, params):
        super().more_controls(params)
        self.path = Stroke(style.MAIN, 5)
        self.over = [self.line, self.path, self.words, self.tops.dots]
        self.tops.radius = 0.09

    def redraw(self):
        v, at = self.shown.value * self.reveal, np.arange(1, len(self.shown.parts) + 1)
        self.path.draw(*(p for i in range(len(v) - 1) for p in self.plane.line((at[i], v[i]), (at[i + 1], v[i + 1]))))
        self.line.draw(*(self.level(self.shown.value.mean()) if self.average.value else []))
        self.words.draw(*self._labels(at))
        self.tops.draw(at, v)

    def grab(self, point):
        return super().grab(point) if self.source is None else None

    def readout(self):
        change = self.numbers[-1] - self.numbers[0]
        return [f"highest: {plain(self.numbers.max())}", f"lowest: {plain(self.numbers.min())}",
                f"start to end: {'+' if change >= 0 else ''}{plain(change)}"] + (["", "drag a point"] if self.source is None else [])


class Pie(Data):
    chart, title = "pie", "Pie chart"
    across = up = False
    most = 10

    def check(self, numbers, names):
        super().check(numbers, names)
        if numbers.min() < 0 or numbers.sum() <= 0:
            raise RequestError("A pie chart needs amounts of 0 or more, and not all 0.")

    def more_controls(self, params):
        self.slices = [Fill(c, 0.75, outline=1) for c in style.PALETTE]
        self.words = Fill(style.INK)
        self.over = [*self.slices, self.words]

    def framing(self):
        return (-1.45 * flat_plane_ratio(), 1.45 * flat_plane_ratio()), (-1.45, 1.45)

    def redraw(self):
        self.plane.grid.draw()
        self.plane.axes.draw()
        v = np.maximum(self.shown.value, 0)
        turns = np.concatenate([[0], np.cumsum(v / max(v.sum(), 1e-9))]) * self.reveal
        words = []
        for i, piece in enumerate(self.slices):
            if i >= len(v) or turns[i + 1] - turns[i] < 1e-5:
                piece.draw()
                continue
            a, b = np.pi / 2 - 2 * np.pi * turns[i], np.pi / 2 - 2 * np.pi * turns[i + 1]
            t = np.linspace(a, b, max(3, int(60 * (turns[i + 1] - turns[i])) + 2))
            piece.draw(*self.plane.polygon([(0, 0), *zip(np.cos(t), np.sin(t))]))
            middle, share = (a + b) / 2, self.numbers[i] / self.numbers.sum()
            sx, sy = self.plane.to_screen(1.1 * np.cos(middle), 1.1 * np.sin(middle))[0]
            if self.plane.contains((sx, sy)):
                name = f"{self.names[i]}  " if self.names else ""
                words.append(text(f"{name}{100 * share:.3g}%", (sx, sy - 0.07), 0.22, "left" if np.cos(middle) > 0.05 else "right" if np.cos(middle) < -0.05 else "center", max_width=2.6))
        self.words.draw(*words)

    def formulas(self):
        return rf"\mathrm{{total}} = {plain(self.numbers.sum())}", ""

    def readout(self):
        call = self.names or [f"slice {i + 1}" for i in range(len(self.numbers))]
        return [f"{n}: {plain(v)}" for n, v in zip(call, self.numbers)]


class Histogram(Data):
    chart, title = "histogram", "Histogram"
    sideways = True
    up_from_zero = False

    def more_controls(self, params):
        n = len(self.numbers)
        bins = params.get("bins", int(np.clip(np.ceil(np.log2(n) + 1), 3, 40)) if n > 1 else 1)
        if not 1 <= bins <= 40:
            raise RequestError("I can use 1 to 40 bins.")
        self.bins = Slider("bins", bins, 1, 40, 1, lambda v: f"{v:.0f}")
        self.bell = Choice("normal curve", {"off": False, "on": True}, False)
        self.controls += [self.bins, self.bell]
        self.bars = Fill(style.MAIN, 0.6, outline=2)
        self.curve, self.mean_line, self.median_line = Stroke(style.THIRD, 5), Stroke(style.ACCENT, 4), Stroke(style.GOOD, 4)
        self.names_of_lines = [Fill(style.ACCENT), Fill(style.GOOD)]
        self.over = [self.bars, self.curve, self.mean_line, self.median_line, *self.names_of_lines]

    def counted(self, values, bins):
        low, high = float(values.min()), float(values.max())
        if high - low < 1e-9:
            low, high = low - 0.5, high + 0.5
        return np.histogram(values, bins, (low, high))

    def framing(self):
        counts, edges = self.counted(self.numbers, int(self.bins.target))
        pad = 0.12 * (edges[-1] - edges[0])
        return (edges[0] - pad, edges[-1] + pad), (-0.13 * counts.max(), 1.25 * counts.max())

    def redraw(self):
        v = self.shown.value
        counts, edges = self.counted(v, max(1, round(self.bins.value)))
        self.bars.draw(*(p for c, a, b in zip(counts * self.reveal, edges, edges[1:]) if c > 0 for p in self.bar(a, b, 0, c)))
        mean, sd, median = v.mean(), v.std(), float(np.median(v))
        self.curve.draw()
        if self.bell.value and sd > 1e-9:
            xs = self.plane.samples(300)
            ys = np.exp(-((xs - mean) / sd) ** 2 / 2) / (sd * np.sqrt(2 * np.pi)) * len(v) * (edges[1] - edges[0])
            self.curve.draw(*self.plane.curve(xs, ys * self.reveal))
        self.mean_line.draw(*self.upright(mean, 0.08, 0.9))
        self.median_line.draw(*self.upright(median, 0.08, 0.9))
        top = self.plane.top - 0.35
        right_first = mean >= median
        for piece, at, name, right in ((self.names_of_lines[0], mean, "mean", right_first), (self.names_of_lines[1], median, "median", not right_first)):
            sx = self.plane.to_screen(at, 0)[0, 0]
            piece.draw(*([text(name, (sx + (0.08 if right else -0.08), top), 0.2, "left" if right else "right")] if self.plane.left + 0.8 < sx < self.plane.right - 0.8 else []))

    def knobs(self):
        return [Knob("number of bins", r"\b(?:the )?(?:number of )?(?:bins?|bars?|classes|buckets?|intervals?|groups?)\b", lambda: self.bins.target, self._turn(self.bins), 1, 40, whole=True, nudge=3,
                     more=r"\b(?:narrower|thinner|finer)\b", less=r"\b(?:wider|fatter|coarser)\b"), *super().knobs()]

    def switches(self):
        curve = r"(?:(?:normal|bell)(?: ?-?shaped)?(?: curve| distribution)?|curve)"
        return [(rf"\b(?:hide|remove|no|without|turn off)(?: the)? {curve}\b", self.choose(self.bell, False, "curve hidden")),
                (rf"\b(?:show|add|draw|with|overlay|compare(?: it)?(?: with| to)?|turn on)(?: me)?(?: the| a)? {curve}\b", self.choose(self.bell, True, "compared with a normal curve"))]

    def formulas(self):
        return rf"n = {len(self.numbers)}", rf"\mathrm{{mean}} = {plain(self.numbers.mean())}\quad \mathrm{{median}} = {plain(np.median(self.numbers))}"

    def readout(self):
        counts, edges = self.counted(self.numbers, int(self.bins.target))
        most = int(np.argmax(counts))
        lean = (self.numbers.mean() - np.median(self.numbers)) / (self.numbers.std() or 1)
        return [f"each bin is {plain(edges[1] - edges[0], 3)} wide", f"tallest: {counts[most]} from {plain(edges[most], 3)} to {plain(edges[most + 1], 3)}",
                f"standard deviation = {plain(self.numbers.std())}", "", "skewed right" if lean > 0.2 else "skewed left" if lean < -0.2 else "roughly symmetric"]


class Dots(Data):
    """A number line of stacked dots, for the mean, median and mode."""
    chart, title = "dots", "Mean, median and mode"
    sideways = True
    up_from_zero = False
    up = False
    most = 100

    def more_controls(self, params):
        self.beads, self.common = Fill(style.MAIN, 0.9), Fill(style.THIRD)
        self.pivot, self.centre = Fill(style.ACCENT), Stroke(style.GOOD, 4)
        self.words = [Fill(style.ACCENT), Fill(style.GOOD), Fill(style.THIRD)]
        self.hold = Grips(self, lambda i, at, _: self.pull(i, at), 0.13, style.MAIN)
        self.grips = [self.hold] if self.source is None else []
        self.over = [self.centre, self.beads, self.common, self.pivot, *self.words]

    def stacks(self):
        """How high each dot sits: on top of those nearly level with it."""
        step = 0.27 / self._scale()
        heights = np.zeros(len(self.numbers))
        order = np.argsort(self.numbers, kind="stable")
        for k, i in enumerate(order):
            same = [j for j in order[:k] if abs(self.numbers[j] - self.numbers[i]) < 1e-6 or abs(self.numbers[j] - self.numbers[i]) < 0.6 * step]
            taken = {heights[j] for j in same}
            while heights[i] in taken:
                heights[i] += 1
        return heights

    def _scale(self):
        (low, high), _ = self.framing()
        return (style.PLOT[1] - style.PLOT[0]) / (high - low)

    def framing(self):
        low, high = float(self.numbers.min()), float(self.numbers.max())
        size = high - low or 2.0
        return (low - 0.12 * size, high + 0.12 * size), (-1.1, 4.4)  # y is only screen units here

    def redraw(self):
        v, plane = self.shown.value, self.plane
        plane.grid.draw()
        floor = plane.to_screen(0, 0)[0, 1]
        unit = min(0.27, 3.6 / (self.stacks().max() + 1))
        r = 0.46 * unit
        spots = np.column_stack([plane.to_screen(v, 0)[:, 0], floor + (self.stacks() + 0.5) * unit * self.reveal + 0.02])
        usual = modes(self.numbers)
        in_mode = np.array([any(np.isclose(t, m) for m in usual) for t in self.numbers])
        seen = [i for i, p in enumerate(spots) if plane.contains(p)]
        self.beads.draw(*(circle(spots[i], r) for i in seen if not in_mode[i]))
        self.common.draw(*(circle(spots[i], r) for i in seen if in_mode[i]))
        self.hold.spots = spots
        mean, median = v.mean(), float(np.median(v))
        mx, dx = plane.to_screen([mean, median], 0)[:, 0]
        self.pivot.draw(*([corners([(mx, floor - 0.04), (mx - 0.17, floor - 0.36), (mx + 0.17, floor - 0.36), (mx, floor - 0.04)])] if plane.x0 < mean < plane.x1 else []))
        self.centre.draw(*(dashes((dx, floor), (dx, plane.top - 0.55)) if plane.x0 < median < plane.x1 else []))
        # The numbers of the axis sit just below it, so the mean's label goes lower still.
        self.words[0].draw(text(f"mean {plain(self.numbers.mean())}", (np.clip(mx, plane.left + 0.9, plane.right - 0.9), floor - 0.62), 0.22, "center"))
        self.words[1].draw(text(f"median {plain(np.median(self.numbers))}", (np.clip(dx, plane.left + 0.9, plane.right - 0.9), plane.top - 0.4), 0.22, "center"))
        self.words[2].draw()

    def formulas(self):
        return (self.symbol() or r"\bar{x} = \frac{1}{n}\sum x_i"), rf"\mathrm{{mean}} = {plain(self.numbers.mean())}"

    def readout(self):
        usual = modes(self.numbers)
        said = "none repeats" if not usual else ", ".join(plain(m) for m in usual[:4]) + (" ..." if len(usual) > 4 else "")
        lines = [f"mean = {plain(self.numbers.mean())}  (it balances)", f"median = {plain(np.median(self.numbers))}  (half each side)", f"mode = {said}",
                 f"range = {plain(np.ptp(self.numbers))}", f"{len(self.numbers)} values"]
        return lines + (["", "drag a dot: which one moves", "more, the mean or the median?"] if self.grips else [])


class Box(Data):
    chart, title = "box", "Box plot"
    sideways = True
    up_from_zero = False
    up = False

    def more_controls(self, params):
        self.whole = Choice("whiskers reach", {"outliers apart": False, "the ends": True}, False)
        self.controls.append(self.whole)
        self.body, self.frame_line, self.middle = Fill(style.MAIN, 0.4), Stroke(style.MAIN, 4), Stroke(style.ACCENT, 6)
        self.odd, self.words = Fill(style.HANDLE), Fill(style.INK)
        self.hold = Grips(self, lambda i, at, _: self.pull(i, at), 0.09, style.MUTED)
        self.grips = [self.hold] if self.source is None else []
        self.over = [self.hold.dots, self.odd, self.body, self.frame_line, self.middle, self.words]

    def framing(self):
        low, high = float(self.numbers.min()), float(self.numbers.max())
        size = high - low or 2.0
        return (low - 0.12 * size, high + 0.12 * size), (-0.6, 3.0)

    def parts_of(self, v):
        q1, middle, q3 = quartiles(v)
        low, high = (-np.inf, np.inf) if self.whole.value else (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
        inside = v[(v >= low - 1e-9) & (v <= high + 1e-9)]
        return inside.min(), q1, middle, q3, inside.max(), (v < low - 1e-9) | (v > high + 1e-9)

    def redraw(self):
        plane, v = self.plane, self.shown.value
        plane.grid.draw()
        low, q1, middle, q3, high, odd = self.parts_of(v)
        a, b, c = 1.35, 1.75, 2.15
        grow = lambda t: middle + (t - middle) * self.reveal
        low, q1, q3, high = map(grow, (low, q1, q3, high))
        self.body.draw(*self.bar(q1, q3, a, c))
        line = lambda *ends: plane.line(*ends)
        self.frame_line.draw(*line((q1, a), (q3, a)), *line((q1, c), (q3, c)), *line((q1, a), (q1, c)), *line((q3, a), (q3, c)),
                             *line((low, b), (q1, b)), *line((q3, b), (high, b)), *line((low, b - 0.2), (low, b + 0.2)), *line((high, b - 0.2), (high, b + 0.2)))
        self.middle.draw(*line((middle, a), (middle, c)))
        lift = 0.35 + 0.35 * ((np.arange(len(v)) * 0.618) % 1)  # scattered, so equal values can be told apart
        self.hold.draw(v, lift)
        self.odd.draw(*(p for i in np.flatnonzero(odd) for p in self.spot(v[i], b, 0.1)))
        words = []
        targets = self.parts_of(self.numbers)
        for name, at, value, up in (("lowest", low, targets[0], False), ("Q1", q1, targets[1], True), ("median", middle, targets[2], False), ("Q3", q3, targets[3], True), ("highest", high, targets[4], False)):
            sx = plane.to_screen(at, 0)[0, 0]
            words.append(text(f"{name} {plain(value)}", (np.clip(sx, plane.left + 0.7, plane.right - 0.7), plane.to_screen(0, c + 0.14 if up else a - 0.27)[0, 1]), 0.18, "center"))
        self.words.draw(*words)

    def switches(self):
        return [(r"\b(?:hide|ignore|include|without|no|join)(?: the)? outliers?\b", self.choose(self.whole, True, "whiskers to the ends")),
                (r"\b(?:show|mark|separate|find)(?: me)?(?: the)? outliers?(?: apart)?\b", self.choose(self.whole, False, "outliers shown apart"))]

    def formulas(self):
        q1, _, q3 = quartiles(self.numbers)
        return rf"\mathrm{{median}} = {plain(np.median(self.numbers))}", rf"\mathrm{{IQR}} = Q_3 - Q_1 = {plain(q3)} - {plain(q1)} = {plain(q3 - q1)}"

    def readout(self):
        low, high = fences(self.numbers)
        odd = self.numbers[(self.numbers < low) | (self.numbers > high)]
        lines = ["a quarter of the values in", "each of the four parts", f"range = {plain(np.ptp(self.numbers))}",
                 f"outliers: {', '.join(plain(o) for o in odd[:4]) or 'none'}", f"(outside {plain(low, 3)} to {plain(high, 3)})"]
        return lines + (["", "drag a dot"] if self.grips else [])


class Spread(Data):
    """How far values are from their mean: deviations, their squares, and the standard deviation."""
    chart, title = "spread", "Standard deviation"
    up_from_zero = False
    most = 60

    def more_controls(self, params):
        self.view = Choice("show", {"distances": "gaps", "squares": "squares", "band": "band"}, params.get("view", "gaps"))
        self.divide = Choice("divide by", {"$n$": 0, "$n - 1$ (sample)": 1}, int(params.get("sample", False)))
        self.controls += [self.view, self.divide]
        if self.divide.value and len(self.numbers) < 2:
            raise RequestError("A sample's standard deviation needs at least two values.")
        self.band, self.boxes, self.boxes_edge = Fill(style.GOOD, 0.16), Fill(style.THIRD, 0.16), Stroke(style.THIRD, 2, 0.8)
        self.curve, self.gaps, self.mean_line = Stroke(style.MAIN, 3, 0.45), Stroke(style.THIRD, 4), Stroke(style.ACCENT, 4)
        self.edges = Stroke(style.GOOD, 3)
        self.names_drawn = Fill(style.MUTED)
        self.named_lines = [Fill(style.ACCENT), Fill(style.GOOD)]
        self.dots = Grips(self, lambda i, _, y: self.pull(i, y), 0.11, style.MAIN)
        self.grips = [self.dots] if self.source is None else []
        self.under = [self.band, self.curve]
        self.over = [self.boxes, self.boxes_edge, self.gaps, self.edges, self.mean_line, self.names_drawn, self.dots.dots, *self.named_lines]
        self.across = self.source is not None

    def deviation(self, v):
        take = self.divide.value if len(v) > 1 else 0
        return float(np.sqrt(((v - v.mean()) ** 2).sum() / (len(v) - take)))

    def framing(self):
        at = self.places()
        sd, mean = self.deviation(self.numbers), self.numbers.mean()
        pad = 0.12 * (np.ptp(at) or 1.0)
        reach = [*self.numbers, mean - sd, mean + sd]
        left, right = at[0] - pad - 0.02, at[-1] + pad + 0.1 * np.ptp(at)
        low, high = tall_enough(reach, from_zero=False)
        if self.view.value == "squares":  # leave room for the squares, which stand to the right of their points
            sides = np.minimum(np.abs(self.numbers - mean) / (high - low) / flat_plane_ratio(), 0.6)
            right = max(right, left + float(((at - left) / (1 - 1.03 * sides)).max()))
        return (left, right), (low, high)

    def redraw(self):
        plane, v = self.plane, self.shown.value
        at = self.places()
        mean, sd = v.mean(), self.deviation(v)
        grown = mean + (v - mean) * self.reveal
        self.curve.draw(*(plane.curve(xs := plane.samples(300), self.source(xs)) if self.source is not None else []))
        squares = []
        if self.view.value == "squares":
            for (sx, sy), (_, my), high in zip(plane.to_screen(at, grown), plane.to_screen(at, mean), grown):
                size = abs(sy - my)
                box = (sx, min(sx + size, plane.right), max(min(sy, my), plane.bottom), min(max(sy, my), plane.top))
                if size > 1e-3 and box[1] > box[0] and box[3] > box[2] and sx > plane.left:
                    squares.append(rectangle(*box))
        self.boxes.draw(*squares)
        self.boxes_edge.draw(*squares)
        self.gaps.draw(*(p for a, y in zip(at, grown) for p in plane.line((a, mean), (a, y))) if self.view.value != "band" else ())
        reach = sd * self.reveal
        self.band.draw(*self.bar(plane.x0, plane.x1, max(mean - reach, plane.y0), min(mean + reach, plane.y1)) if self.view.value != "squares" else ())
        self.edges.draw(*((*self.level(mean - reach), *self.level(mean + reach)) if self.view.value != "squares" else ()))
        self.mean_line.draw(*self.level(mean, dashed=False))
        self.dots.draw(at, grown)
        self.names_drawn.draw(*(self.tags(at, 1.0) if self.names else []))
        right = plane.right - 0.1
        rows = [(self.named_lines[0], [("mean", mean)]), (self.named_lines[1], [("+1 sd", mean + reach), ("−1 sd", mean - reach)] if self.view.value != "squares" else [])]
        gap = abs(plane.to_screen(0, mean + reach)[0, 1] - plane.to_screen(0, mean)[0, 1])
        for piece, items in rows:
            piece.draw(*(text(n, (right, plane.to_screen(0, h)[0, 1] + 0.07), 0.19, "right") for n, h in items if plane.y0 < h < plane.y1 and (gap > 0.25 or n == "mean")))

    def tidy(self, s):
        s = re.sub(r"\bn ?(?:-|minus) ?1\b", "sample formula", s)
        s = re.sub(r"\bdivide by n\b", "population formula", s)
        return super().tidy(re.sub(r"\bsquare the (?:distances|deviations|gaps|differences)\b", "show the squares", s))

    def switches(self):
        show = r"\b(?:show|draw|see|with|switch to|use)(?: me)?(?: the| just the| only the)? "
        return [(show + r"(?:squares?|squared \w+|variance)\b", self.choose(self.view, "squares", "squares of the distances")),
                (show + r"(?:distances?|deviations|gaps|differences)\b", self.choose(self.view, "gaps", "distances from the mean")),
                (show + r"band\b", self.choose(self.view, "band", "one standard deviation each way")),
                (r"\b(?:(?:use|make it|treat it as|show|divide by)(?: me)?(?: the| a)? )?(?:sample(?: standard deviation| formula| version)?|n ?- ?1)\b", self.choose(self.divide, 1, "divided by n - 1")),
                (r"\b(?:(?:use|make it|treat it as|show|divide by)(?: me)?(?: the| a)? )?(?:whole )?population(?: standard deviation| formula| version)?\b", self.choose(self.divide, 0, "divided by n"))]

    def formulas(self):
        sample = self.divide.value and len(self.numbers) > 1
        letter, mean, under = ("s", r"\bar{x}", "n-1") if sample else (r"\sigma", r"\mu", "n")
        return rf"{letter} = \sqrt{{\frac{{1}}{{{under}}}\sum (x_i - {mean})^2}} = {plain(self.deviation(self.numbers))}", \
            (f"y = {self.symbol()}" if self.source is not None else rf"{mean} = {plain(self.numbers.mean())}")

    def readout(self):
        mean, sd = self.numbers.mean(), self.deviation(self.numbers)
        inside = int(((self.numbers >= mean - sd - 1e-9) & (self.numbers <= mean + sd + 1e-9)).sum())
        lines = [f"mean = {plain(mean)}", f"variance = {plain(sd**2)}"]
        lines += ["= the average square"] if self.view.value == "squares" else []
        lines += [f"{inside} of {len(self.numbers)} within 1 sd"]
        return lines + ([""] + ["drag a point"] if self.grips else [])


class Scatter(Chart):
    """Pairs of numbers, how closely they follow a line, and the line that fits best."""
    kind, title = "scatter", "Scatter plot"
    subjects = {"pairs", "r"}
    examples = [dict(r=0.8), dict(r=-0.7), dict(pairs=[(1, 52), (2, 55), (3, 61), (4, 60), (5, 68), (6, 74), (7, 73), (8, 82)]), dict(r=0.0)]

    def setup(self, params):
        self.accept(params, "pairs", "r", "count", "fit")
        r, count = params.get("r", 0.8), params.get("count", 40)
        if not -1 <= r <= 1:
            raise RequestError("A correlation is between -1 and 1.")
        if not 3 <= count <= 200:
            raise RequestError("I can show 3 to 200 points.")
        self.seed = 4
        self.made_up = "pairs" not in params
        pairs = correlated(r, count) if self.made_up else np.array(params["pairs"], float)
        if not 2 <= len(pairs) <= 200:
            raise RequestError("A scatter plot needs 2 to 200 points.")
        self.r = Slider("correlation $r$", r, -1, 1, 0.05, lambda v: plain(v, 2))
        self.count = Slider("points", count, 3, 200, 1, lambda v: f"{v:.0f}")
        self.fit = Choice("line of best fit", {"off": "none", "on": "line", "gaps": "gaps", "squares": "squares"}, params.get("fit", "line"))
        self.controls = [*([self.r, self.count] if self.made_up else []), self.fit]
        self.pairs = pairs
        self.shown = EasedPoint(pairs.ravel())
        self.eased = [self.shown]
        self.made = (self.r.target, self.count.target)
        self.boxes, self.boxes_edge = Fill(style.THIRD, 0.16), Stroke(style.THIRD, 2, 0.8)
        self.gaps, self.line = Stroke(style.THIRD, 4), Stroke(style.ACCENT, 5)
        self.dots = Grips(self, self._pull, 0.085, style.MAIN)
        self.centre = Fill(style.ACCENT)
        self.grips = [self.dots]
        self.over = [self.boxes, self.boxes_edge, self.gaps, self.line, self.dots.dots, self.centre]

    def _pull(self, i, xv, yv):
        pairs = self.pairs.copy()
        pairs[i] = np.round([xv, yv], 1 if np.ptp(self.plane.remember()[0]) < 40 else 0)
        self.put_pairs(pairs)

    def variables(self):
        """Both numbers of every point, if there are few enough to take in."""
        if self.made_up or len(self.pairs) > 8:
            return []

        def put(i, j):
            def run(value):
                pairs = self.pairs.copy()
                pairs[i, j] = value
                self.put_pairs(pairs)
            return run
        return [Variable(f"{name} of point {i + 1}", lambda i=i, j=j: float(self.pairs[i, j]), put(i, j), 0.0 if self.pairs[:, j].min() >= 0 else None)
                for i in range(len(self.pairs)) for j, name in enumerate("xy")]

    def put_pairs(self, pairs):
        if len(pairs) != len(self.pairs):
            old, start = self.shown.value.reshape(-1, 2), np.array(pairs, float)
            kept = min(len(old), len(pairs))
            start[:kept] = old[:kept]
            self.shown = EasedPoint(start.ravel())
            self.eased[0] = self.shown
        self.pairs = np.array(pairs, float)
        self.shown.set(self.pairs.ravel())
        if self.made_up:  # the sliders tell what the points now are
            self.r.target = float(np.nan_to_num(line_of_fit(*self.pairs.T)[2]))
            self.count.target = float(len(self.pairs))
            self.r.draw()
            self.count.draw()
            self.made = (self.r.target, self.count.target)
        self.dirty = True

    def step(self, dt):
        if self.made_up and (self.r.target, self.count.target) != self.made:
            wanted = self.r.target, self.count.target
            self.put_pairs(correlated(wanted[0], int(wanted[1]), self.seed))
        super().step(dt)

    def state(self):
        return self.pairs.copy()

    def put_back(self, state):
        self.put_pairs(state)

    def snapshot(self):
        return *super().snapshot(), self.made

    def restore(self, saved):
        super().restore(saved[:2])
        self.made = saved[2]

    def update(self, params):
        self.accept(params, "pairs", "r", "count", "fit")
        if "fit" in params:
            self.fit.set(params["fit"])
            self.fit.draw()
        for knob in self.knobs():
            key = {"correlation": "r", "number of points": "count"}[knob.name]
            if key in params:
                if not knob.low <= params[key] <= knob.high:
                    raise RequestError(f"The {knob.name} can be {knob.low:g} to {knob.high:g}.")
                knob.put(params[key])

    def needs_rebuild(self, params):
        return "pairs" in params or (not self.made_up and bool({"r", "count"} & set(params)))

    def framing(self):
        out = []
        for column in self.pairs.T:
            low, high = float(column.min()), float(column.max())
            pad = 0.12 * (high - low or 2.0)
            out.append((low - pad, high + pad))
        return tuple(out)

    def redraw(self):
        plane, pairs = self.plane, self.shown.value.reshape(-1, 2)
        slope, start, _ = line_of_fit(*pairs.T)
        show = self.fit.value if np.isfinite(slope) else "none"
        grow = np.clip(1.4 * self.reveal * len(pairs) - 0.4 * np.arange(len(pairs)), 0, 1) > 0.5
        on_line = slope * pairs[:, 0] + start
        self.line.draw(*(plane.line((plane.x0, slope * plane.x0 + start), (plane.x1, slope * plane.x1 + start)) if show != "none" else []))
        self.gaps.draw(*(p for (a, b), c in zip(pairs, on_line) for p in plane.line((a, b), (a, c))) if show in ("gaps", "squares") else ())
        squares = []
        if show == "squares":
            for (sx, sy), (_, ly) in zip(plane.to_screen(*pairs.T), plane.to_screen(pairs[:, 0], on_line)):
                size = abs(sy - ly)
                box = np.clip([sx, sx + size], plane.left, plane.right), np.clip(sorted((sy, ly)), plane.bottom, plane.top)
                if np.ptp(box[0]) > 1e-3 and np.ptp(box[1]) > 1e-3:
                    squares.append(rectangle(*box[0], *box[1]))
        self.boxes.draw(*squares)
        self.boxes_edge.draw(*squares)
        self.dots.draw(pairs[grow, 0], pairs[grow, 1])
        self.centre.draw(*(self.spot(*pairs.mean(axis=0), 0.07) if show != "none" else []))

    def knobs(self):
        def turn(slider):
            def put(v):
                slider.target = float(v)
                slider.draw()
            return put
        if not self.made_up:
            return []
        return [Knob("correlation", r"\b(?:the )?(?:correlation(?: coefficient)?|r)\b", lambda: self.r.target, turn(self.r), -1, 1, nudge=0.2, more=r"\bstronger\b", less=r"\bweaker\b"),
                Knob("number of points", r"\b(?:the )?(?:number of )?(?:points?|dots?|data)\b", lambda: self.count.target, turn(self.count), 3, 200, whole=True, nudge=20)]

    def switches(self):
        show = r"\b(?:show|draw|add|with|see)(?: me)?(?: the| a)? "
        line = r"(?:line(?: of (?:best )?fit)?|best[- ]fit(?: line)?|fit(?:ted)?(?: line)?|regression(?: line)?|trend ?line)"
        return [(rf"\b(?:hide|remove|no|without|turn off)(?: the)? {line}\b", self.choose(self.fit, "none", "line hidden")),
                (show + r"(?:residuals?|gaps|distances|errors)\b", self.choose(self.fit, "gaps", "distances from the line")),
                (show + r"(?:squares?|least squares|squared \w+)\b", self.choose(self.fit, "squares", "squares of the distances")),
                (show + line + r"\b", self.choose(self.fit, "line", "line of best fit"))]

    def said(self, s):
        s = re.sub(r"\s+", " ", re.sub(r"\b(?:please|now|then|can you|could you|just|also)\b", " ", s)).strip()
        if m := re.fullmatch(rf"(?:add|put|include)(?: in)?(?: (?:a|another|1|the))?(?: point)?(?: at)? \(? ?({N}) ?,? ?(?:and )?({N}) ?\)?", s):
            self.put_pairs(np.vstack([self.pairs, [_number(m[1]), _number(m[2])]]))
            return f"added a point at ({m[1]}, {m[2]})"
        if re.fullmatch(r"(?:add|include|put in)(?: in)? (?:an?|another|1) outlier", s):
            (x0, x1), (y0, y1) = self.framing()
            slope = np.nan_to_num(line_of_fit(*self.pairs.T)[0])
            self.put_pairs(np.vstack([self.pairs, [x1, y0 if slope >= 0 else y1]]))
            return "added an outlier"
        if re.fullmatch(r"(?:remove|delete|take away|get rid of) (?:the |a )?(?:outlier|last (?:point|1)|point)", s) and len(self.pairs) > 3:
            slope, start, _ = line_of_fit(*self.pairs.T)
            far = int(np.argmax(np.abs(self.pairs[:, 1] - np.nan_to_num(slope) * self.pairs[:, 0] - np.nan_to_num(start)))) if "outlier" in s else len(self.pairs) - 1
            self.put_pairs(np.delete(self.pairs, far, axis=0))
            return "removed a point"
        if self.made_up and re.fullmatch(r"(?:give me |show me |use |try |make )?(?:some )?(?:new|random|other|different) (?:data|points)|(?:shuffle|randomi[sz]e)(?: (?:it|them|the \w+))?", s):
            self.seed = int(np.random.default_rng().integers(1e6))
            self.put_pairs(correlated(round(self.r.target, 2), len(self.pairs), self.seed))
            return "new points"
        return None

    def formulas(self):
        slope, start, r = line_of_fit(*self.pairs.T)
        if not np.isfinite(slope):
            return "", r"\mathrm{no\ line:\ every\ } x \mathrm{\ is\ the\ same}"
        line = rf"\hat{{y}} = {plain(slope, 3)}\,x {'-' if start < 0 else '+'} {plain(abs(start), 3)}" if self.fit.value != "none" else ""
        return line, rf"r = {plain(r, 3)}\qquad r^2 = {plain(r * r, 3)}"

    def readout(self):
        slope, start, r = line_of_fit(*self.pairs.T)
        if not np.isfinite(slope):
            return ["drag a point"]
        size = abs(r)
        how = "no" if size < 0.1 else "a weak" if size < 0.4 else "a moderate" if size < 0.7 else "a strong" if size < 0.995 else "a perfect"
        lines = [f"{how} {'' if size < 0.1 else 'positive ' if r > 0 else 'negative '}link"]
        if self.fit.value != "none":
            left = ((self.pairs[:, 1] - slope * self.pairs[:, 0] - start) ** 2).sum()
            lines += [f"the line explains {100 * r * r:.3g}%", f"squares add up to {plain(left, 3)}", "(no line does better)"]
        return [*lines, "", "drag a point"]


CHARTS = {c.chart: c for c in (Bars, Line, Pie, Histogram, Dots, Box, Spread)}
Data.examples = [
    dict(chart="bars", **FRUIT), dict(chart="spread", **TEXTBOOK), dict(chart="histogram", **SCORES), dict(chart="box", **HEIGHTS), dict(chart="dots", **TEXTBOOK),
    dict(chart="pie", **BUDGET), dict(chart="line", **WEEK), dict(chart="spread", **SQUARES), dict(chart="bars", **WEEK), dict(chart="dots", values=[1.0, 2.0, 2.0, 3.0, 4.0, 18.0]),
    dict(chart="pie", **FRUIT), dict(chart="line", values=[3.0, 5.0, 4.0, 8.0, 7.0, 11.0]), dict(chart="box", **SCORES),
    dict(chart="histogram", values=[float(v) for v in np.round(np.random.default_rng(3).exponential(8, 100), 1)]),
]
for _example in Data.examples:
    _example["own"] = False
