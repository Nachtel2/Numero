"""Chance played out over and over: dice, coins, sample means, confidence intervals."""
from __future__ import annotations

import re

import numpy as np
from scipy import stats as st

from mathaide import style
from mathaide.knobs import Knob
from mathaide.pieces import Choice, Fill, Slider, Stroke, circle, corners, dashes, rectangle, text
from mathaide.request import RequestError
from mathaide.stats import plain
from mathaide.visuals.chance import set_slider
from mathaide.visuals.charts import Chart

AGAIN = r"(?:please |now )?(?:(?:roll|flip|toss|throw|run|do|try|play|start|sample|draw)(?: (?:it|them|that|the \w+|a new \w+|new \w+|some more|a \w+))?(?: all)?(?: over)?(?: again)?|again|once more|repeat(?: it| that)?|re-?(?:run|roll|start|sample|flip)|(?:give me |use )?(?:new|different|another) (?:samples?|data|run|rolls?|flips?))"


class Sampling(Chart):
    """Draws at random, a few at first and then faster, up to however many are wanted."""
    kind = "sampling"
    subjects = {"about"}
    examples = [dict(about="means"), dict(about="flips"), dict(about="dice"), dict(about="intervals"), dict(about="dice", dice=1), dict(about="means", what="humps")]
    about = ""
    allowed: tuple = ()
    MOST = 5000
    seconds = 6.0

    def setup(self, params):
        self.accept(params, "about", *self.allowed)
        self.seed, self.clock_from, self.drawn = 5, 0.0, 0
        self.made = None
        self.prepare()
        self.controls = self.make_controls()
        self.update(params)

    def prepare(self):
        """The pieces to draw with."""

    def make_controls(self) -> list:
        raise NotImplementedError

    def experiment(self) -> tuple:
        """What the results depend on; a change starts again."""
        raise NotImplementedError

    def play(self, rng):
        """Draw all the random numbers at once."""
        raise NotImplementedError

    def wanted(self) -> int:
        return int(self.trials.target)

    def dial(self, params, key, slider, low, high, name):
        if key in params:
            if not low <= params[key] <= high:
                raise RequestError(f"The {name} can be {low:g} to {high:g}.")
            set_slider(slider, params[key])

    def needs_rebuild(self, params):
        return params.get("about", self.about) != self.about or set(params) == {"about"}

    def carry_over(self):
        return {"about": self.about}

    def restart(self):
        self.clock_from, self.drawn = self.clock, 0
        self.dirty = True

    many = "samples"  # what "2000 times" counts

    def tidy(self, s):
        s = re.sub(r"\b(?:roll|flip|toss|throw|run|do|try|repeat|sample|draw)?(?: (?:it|them|that|the \w+|a \w+))? ?(\d+) times\b", rf" set the {self.many} to \1", s)
        s = re.sub(r"\b(bigger|larger|smaller) samples?\b", lambda m: f"{'reduce' if m[1] == 'smaller' else 'increase'} the sample size", s)
        return re.sub(r"\b(more|fewer) (\w+)\b", lambda m: f"{'increase' if m[1] == 'more' else 'reduce'} the number of {m[2]}" if m[2] in ("samples", "intervals", "rolls", "flips", "dice", "coins") else m[0], s)

    def said(self, s):
        if re.fullmatch(AGAIN, s.strip()):
            self.seed += 1
            self.made = None
            return "again, with new random numbers"
        return None

    def state(self):
        return self.seed

    def put_back(self, state):
        self.seed, self.made = state, None

    def step(self, dt):
        if self.made != (self.experiment(), self.seed):
            self.made = (self.experiment(), self.seed)
            self.play(np.random.default_rng(self.seed))
            self.restart()
        goal = self.wanted()
        t = min(1.0, (self.clock + dt - self.clock_from) / self.seconds)
        drawn = goal if t >= 1 or self.drawn > goal else max(self.drawn, min(goal, int(round(1 + (goal - 1) * t**3 + min(goal, 12) * t * (1 - t)))))
        if drawn != self.drawn:
            self.drawn, self.dirty = drawn, True
        super().step(dt)

    def turn(self, name, words, slider, **more):
        return Knob(name, words, lambda: slider.target, lambda v: set_slider(slider, v), slider.low, slider.high, **more)


class Dice(Sampling):
    """How often each total comes up, against how often it should."""
    about, title = "dice", "Rolling dice"
    allowed = ("dice", "trials", "total")
    many = "rolls"
    total = None  # a total being asked about

    def prepare(self):
        self.bars, self.due, self.curve = Fill(style.MAIN, 0.6, outline=2), Fill(style.ACCENT), Stroke(style.ACCENT, 3)
        self.faces, self.edges, self.pips = Fill(style.INK, 0.95), Stroke(style.AXIS, 2), Fill(style.PANEL)
        self.asked = Fill(style.ACCENT, 0.45)
        self.over = [self.bars, self.asked, self.curve, self.due, self.faces, self.edges, self.pips]

    def make_controls(self):
        self.dice = Slider("dice", 2, 1, 10, 1, lambda v: f"{v:.0f}")
        self.trials = Slider("rolls", 600, 1, self.MOST, 1, lambda v: f"{v:.0f}")
        return [self.dice, self.trials]

    def update(self, params):
        self.accept(params, "about", *self.allowed)
        self.dial(params, "dice", self.dice, 1, 10, "number of dice")
        self.dial(params, "trials", self.trials, 1, self.MOST, "number of rolls")
        self.total = params.get("total", self.total)

    def experiment(self):
        return (int(self.dice.target),)

    def play(self, rng):
        n = int(self.dice.target)
        self.rolls = rng.integers(1, 7, (self.MOST, n))
        self.totals = self.rolls.sum(axis=1)
        chance = np.ones(1)
        for _ in range(n):
            chance = np.convolve(chance, np.ones(6) / 6)
        self.sums, self.chance = np.arange(n, 6 * n + 1), chance

    def _asked(self):
        """Where the total being asked about is in the list of totals, if it's possible."""
        return self.total - self.sums[0] if self.total is not None and self.sums[0] <= self.total <= self.sums[-1] else None

    def exact(self):
        n = int(self.dice.target)
        return n, 6 * n

    def framing(self):
        low, high = self.exact()
        top = 1 / 6 if low == 1 else st.norm.pdf(0) / np.sqrt(low * 35 / 12)
        return (low - 0.9, high + 0.9), (-0.17 * top, 1.75 * top)

    def redraw(self):
        plane, n = self.plane, max(self.drawn, 1)
        counts = np.bincount(self.totals[:n] - self.sums[0], minlength=len(self.sums)) / n
        self.bars.draw(*(p for k, c in zip(self.sums, counts) if c > 0 for p in self.bar(k - 0.42, k + 0.42, 0, c)))
        self.due.draw(*(p for k, c in zip(self.sums, self.chance) for p in self.spot(k, c, 0.06)))
        self.curve.draw(*(p for i in range(len(self.sums) - 1) for p in plane.line((self.sums[i], self.chance[i]), (self.sums[i + 1], self.chance[i + 1]))))
        at = self._asked()
        self.asked.draw(*(self.bar(self.total - 0.42, self.total + 0.42, 0, self.chance[at]) if at is not None else []))
        roll, size = self.rolls[n - 1], 0.52
        faces, pips, left = [], [], plane.right - 0.2 - len(self.rolls[0]) * 0.64
        for i, value in enumerate(roll):
            x0, y0 = left + i * 0.64, plane.top - 0.2 - size
            faces.append(rectangle(x0, x0 + size, y0, y0 + size))
            pips += [circle((x0 + size * (0.5 + 0.27 * a), y0 + size * (0.5 + 0.27 * b)), 0.047) for a, b in PIPS[value]]
        self.faces.draw(*faces)
        self.edges.draw(*faces)
        self.pips.draw(*pips)

    def knobs(self):
        return [self.turn("number of rolls", r"\b(?:the )?(?:number of )?(?:rolls|times|throws|trials|tries)\b", self.trials, whole=True, nudge=500),
                self.turn("number of dice", r"\b(?:the )?(?:number of )?(?:dice|die)\b", self.dice, whole=True)]

    def formulas(self):
        n = int(self.dice.target)
        return rf"\mathrm{{expected\ total}} = {n} \times 3.5 = {plain(3.5 * n)}", rf"\mathrm{{average\ so\ far}} = {plain(self.totals[:max(self.drawn, 1)].mean())}"

    def readout(self):
        n = max(self.drawn, 1)
        best = self.sums[np.isclose(self.chance, self.chance.max())]
        likely = "all equally likely" if len(best) > 2 else f"likeliest: {' and '.join(str(b) for b in best)}, {100 * self.chance.max():.3g}%"
        if self.total is not None:
            at = self._asked()
            likely = f"chance of {self.total}: {'0' if at is None else f'{100 * self.chance[at]:.3g}'}%"
        return [f"{n} roll{'s' if n > 1 else ''} so far", f"last total: {self.totals[n - 1]}", likely, "yellow: what to expect"]


_far = (-1, 1)
PIPS = {1: [(0, 0)], 2: [(-1, 1), (1, -1)], 3: [(-1, 1), (0, 0), (1, -1)], 4: [(a, b) for a in _far for b in _far],
        5: [(0, 0), *((a, b) for a in _far for b in _far)], 6: [(a, b) for a in _far for b in (-1, 0, 1)]}


class Flips(Sampling):
    """The law of large numbers: an average settling down."""
    about, title = "flips", "Law of large numbers"
    allowed = ("trials", "what", "p")
    many = "flips"

    def prepare(self):
        self.path, self.others, self.goal_line = Stroke(style.MAIN, 5), Stroke(style.MAIN, 2, 0.3), Stroke(style.ACCENT, 4)
        self.words, self.last = Fill(style.ACCENT), Fill(style.HANDLE)
        self.under = [self.others]
        self.over = [self.goal_line, self.path, self.last, self.words]

    def make_controls(self):
        self.trials = Slider("how many", 1000, 1, self.MOST, 1, lambda v: f"{v:.0f}")
        self.p = Slider("chance of heads", 0.5, 0, 1, 0.01, lambda v: plain(v, 2))
        self.what = Choice("average of", {"coin flips": "coin", "die rolls": "die"}, "coin")
        return [self.trials, self.p, self.what]

    def update(self, params):
        self.accept(params, "about", *self.allowed)
        self.dial(params, "trials", self.trials, 1, self.MOST, "number of flips")
        self.dial(params, "p", self.p, 0, 1, "chance of heads")
        if "what" in params:
            self.what.set(params["what"])
            self.what.draw()

    def experiment(self):
        return self.what.value, self.p.target if self.what.value == "coin" else None

    def play(self, rng):
        size = (5, self.MOST)
        self.results = rng.integers(1, 7, size) if self.what.value == "die" else (rng.random(size) < self.p.target).astype(int)
        self.averages = np.cumsum(self.results, axis=1) / np.arange(1, self.MOST + 1)

    def expected(self):
        return 3.5 if self.what.value == "die" else self.p.target

    def framing(self):
        n = min(max(self.wanted(), 10), next(k for k in (10, 25, 60, 150, 400, 1000, 2500, 1e9) if self.drawn <= k))  # widens as it goes
        return (-0.03 * n, 1.04 * n), ((-0.55, 6.5) if self.what.value == "die" else (-0.1, 1.1))

    def redraw(self):
        if self.p.hidden != (self.what.value == "die"):
            self.p.hidden = not self.p.hidden
            self.p.draw()
        plane, n = self.plane, max(self.drawn, 1)
        keep = np.unique(np.r_[np.arange(min(n, 150)), np.geomspace(1, n, 250).astype(int) - 1, np.linspace(0, n - 1, 350).astype(int)])
        self.path.draw(*plane.curve(keep + 1, self.averages[0][keep]))
        coarse = keep[::3] if n > 400 else keep
        self.others.draw(*(p for row in self.averages[1:] for p in plane.curve(coarse + 1, row[coarse])))
        self.last.draw(*self.spot(n, self.averages[0][n - 1], 0.09))
        due = self.expected()
        self.goal_line.draw(*(dashes(plane.to_screen(plane.x0, due)[0], plane.to_screen(plane.x1, due)[0]) if plane.y0 < due < plane.y1 else []))
        self.words.draw(*([text(f"expected {plain(due)}", (plane.right - 0.15, plane.top - 0.35), 0.21, "right")] if plane.y0 < due < plane.y1 else []))

    def knobs(self):
        return [self.turn("number of flips", r"\b(?:the )?(?:number of )?(?:flips?|toss(?:es)?|times|rolls?|trials|tries|coins?)\b", self.trials, whole=True, nudge=500),
                self.turn("chance of heads", r"\b(?:the )?(?:chance|probability|p|odds)\b(?: of (?:a )?heads?)?", self.p, nudge=0.1)]

    def tidy(self, s):
        s = re.sub(r"\b(?:make |use )?(?:the |a |an )?(?:coin )?(?:unfair|biased|weighted|loaded|lopsided)(?: coin)?\b", "set the chance to 0.7", s)
        s = re.sub(r"\b(?:make |use )?(?:the |a |an )?(?:coin )?fair(?: coin| again)?\b", "set the chance to 0.5", s)
        return super().tidy(re.sub(r"(\d+(?:\.\d+)?) ?(?:%|percent\b)", lambda m: f"{float(m[1]) / 100:g}", s))

    def switches(self):
        return [(r"\b(?:use |with |try |roll )?(?:a |the )?(?:die|dice)\b", self.choose(self.what, "die", "rolling a die")), (r"\b(?:use |with |try |flip )?(?:a |the )?coins?\b(?! flips?)", self.choose(self.what, "coin", "flipping a coin"))]

    def formulas(self):
        n = max(self.drawn, 1)
        return r"\bar{x}_n = \frac{1}{n}\sum x_i \rightarrow \mu", rf"\bar{{x}}_{{{n}}} = {plain(self.averages[0][n - 1])}"

    def readout(self):
        n = max(self.drawn, 1)
        one = "rolls" if self.what.value == "die" else "flips"
        lines = [f"{n} {one}" + ("" if self.what.value == "die" else f", {int(self.results[0][:n].sum())} heads")]
        return [*lines, f"off by {plain(abs(self.averages[0][n - 1] - self.expected()), 3)}", "faint: four other tries"]


# name -> (draw samples, mean, standard deviation, density or chances, where it lives)
POPULATIONS = {
    "skewed": (lambda rng, size: rng.gamma(1.5, 1.4, size), 2.1, 1.4 * np.sqrt(1.5), lambda v: st.gamma.pdf(v, 1.5, scale=1.4), (0.0, 9.0)),
    "uniform": (lambda rng, size: rng.uniform(0, 10, size), 5.0, 10 / np.sqrt(12), lambda v: np.where((v >= 0) & (v <= 10), 0.1, 0.0), (0.0, 10.0)),
    "humps": (lambda rng, size: rng.normal(0, 0.8, size) + np.where(rng.random(size) < 0.5, 2.5, 7.5), 5.0, float(np.sqrt(0.64 + 6.25)),
              lambda v: (st.norm.pdf(v, 2.5, 0.8) + st.norm.pdf(v, 7.5, 0.8)) / 2, (0.0, 10.0)),
    "dice": (lambda rng, size: rng.integers(1, 7, size).astype(float), 3.5, float(np.sqrt(35 / 12)), None, (0.4, 6.6)),
}


class Means(Sampling):
    """The central limit theorem: averages of samples pile up in a bell, whatever they're drawn from."""
    about, title = "means", "Central limit theorem"
    allowed = ("n", "trials", "what")
    MOST = 2000
    up = False

    def prepare(self):
        self.source_area, self.source = Fill(style.MAIN, 0.18), Stroke(style.MAIN, 3, 0.8)
        self.bars, self.bell = Fill(style.ACCENT, 0.55, outline=1.5), Stroke(style.THIRD, 5)
        self.one, self.its_mean = Fill(style.INK, 0.85), Fill(style.HANDLE)
        self.words = [Fill(style.MAIN), Fill(style.ACCENT)]
        self.under = [self.source_area, self.source]
        self.over = [self.bars, self.bell, self.one, self.its_mean, *self.words]

    def make_controls(self):
        self.n = Slider("sample size $n$", 5, 1, 50, 1, lambda v: f"{v:.0f}")
        self.trials = Slider("samples", 1000, 1, self.MOST, 1, lambda v: f"{v:.0f}")
        self.what = Choice("drawn from", {"skewed": "skewed", "flat": "uniform", "2 humps": "humps", "a die": "dice"}, "skewed")
        return [self.n, self.trials, self.what]

    def update(self, params):
        self.accept(params, "about", *self.allowed)
        self.dial(params, "n", self.n, 1, 50, "sample size")
        self.dial(params, "trials", self.trials, 1, self.MOST, "number of samples")
        if "what" in params:
            self.what.set(params["what"])
            self.what.draw()

    def experiment(self):
        return self.what.value, int(self.n.target)

    def play(self, rng):
        self.samples = POPULATIONS[self.what.value][0](rng, (self.MOST, int(self.n.target)))
        self.means = self.samples.mean(axis=1)

    def error(self):
        return POPULATIONS[self.what.value][2] / np.sqrt(int(self.n.target))

    def framing(self):
        _, mean, _, density, (low, high) = POPULATIONS[self.what.value]
        tallest = 1 / 6 if density is None else float(density(np.linspace(low + 0.01, high, 200)).max())
        top = max(tallest, st.norm.pdf(0) / self.error())
        pad = 0.04 * (high - low)
        return (low - pad, high + pad), (-0.2 * top, 1.3 * top)

    def bins(self):
        """Bars that suit how spread out the means are; whole steps for dice, whose means come in steps."""
        _, mean, _, density, (low, high) = POPULATIONS[self.what.value]
        n = int(self.n.target)
        if density is None:
            step = max(1, round(0.4 * self.error() * n)) / n
            return np.arange(1 - 0.5 / n, 6 + step + 0.5 / n, step)
        width = 0.35 * self.error()
        return np.arange(mean - np.ceil((mean + 1) / width) * width, high + 6, width)

    def redraw(self):
        plane, count = self.plane, max(self.drawn, 1)
        _, mean, _, density, _ = POPULATIONS[self.what.value]
        if density is None:
            shape = [p for k in range(1, 7) for p in self.bar(k - 0.06, k + 0.06, 0, 1 / 6)]
            self.source_area.draw(*shape)
            self.source.draw(*shape)
        else:
            xs = plane.samples(400)
            ys = density(xs)
            self.source.draw(*plane.curve(xs, ys))
            self.source_area.draw(*plane.polygon([(xs[0], 0), *zip(xs, ys), (xs[-1], 0)]))
        edges = self.bins()
        # As a share of all the samples to come, so the pile grows up to the curve.
        heights = np.histogram(self.means[:count], edges)[0] / max(self.wanted(), 1) / np.diff(edges)
        self.bars.draw(*(p for h, a, b in zip(heights, edges, edges[1:]) if h > 0 for p in self.bar(a, b, 0, min(h, plane.y1))))
        xs = plane.samples(300)
        self.bell.draw(*(plane.curve(xs, st.norm.pdf(xs, mean, self.error()))))
        low = plane.to_screen(0, 0)[0, 1] - 0.4
        spots = plane.to_screen(self.samples[count - 1], 0)[:, 0]
        self.one.draw(*(circle((s, low), 0.045) for s in spots if plane.left < s < plane.right))
        self.its_mean.draw(circle((plane.to_screen(self.means[count - 1], 0)[0, 0], low), 0.09))
        self.words[0].draw(text("what's sampled", (plane.right - 0.15, plane.top - 0.35), 0.21, "right"))
        self.words[1].draw(text("averages of samples", (plane.right - 0.15, plane.top - 0.67), 0.21, "right"))

    def knobs(self):
        return [self.turn("sample size", r"\b(?:the )?(?:sample ?-?sizes?|size(?: of (?:the |each )?samples?)?|n)\b", self.n, whole=True, nudge=5, more=r"\b(?:bigger|larger)(?= samples?)", less=r"\bsmaller(?= samples?)"),
                self.turn("number of samples", r"\b(?:the )?(?:number of )?(?:samples|averages|trials|times)\b", self.trials, whole=True, nudge=500)]

    def switches(self):
        lead = r"\b(?:use |with |try |draw |sample )?(?:from )?(?:a |an |the )?"
        tail = r"(?: (?:population|distribution|1|data))?\b"
        return [(lead + words + tail, self.choose(self.what, value, note)) for words, value, note in (
            (r"(?:skewed|lopsided|exponential)", "skewed", "a skewed population"), (r"(?:uniform|flat)", "uniform", "a flat population"),
            (r"(?:2[- ]humps?|2 peaks|bimodal|2[- ]humped)", "humps", "a population with two humps"), (r"(?:dice|die)", "dice", "rolls of a die"))]

    def formulas(self):
        _, mean, sd, _, _ = POPULATIONS[self.what.value]
        return r"\bar{x} \approx N\left(\mu,\ \frac{\sigma^2}{n}\right)", rf"\frac{{\sigma}}{{\sqrt{{n}}}} = \frac{{{plain(sd, 3)}}}{{\sqrt{{{int(self.n.target)}}}}} = {plain(self.error(), 3)}"

    def readout(self):
        count = max(self.drawn, 1)
        return [f"{count} sample{'s' if count > 1 else ''} of {int(self.n.target)}", f"average of averages: {plain(self.means[:count].mean(), 3)}",
                f"their sd: {plain(self.means[:count].std(), 3)}", "white: the latest sample,", "red: its average"]


class Intervals(Sampling):
    """Confidence intervals from many samples, and which of them miss."""
    about, title = "intervals", "Confidence intervals"
    allowed = ("level", "n", "trials")
    MOST = 100
    seconds = 4.0
    up = False
    MEAN, SD = 50.0, 10.0

    def prepare(self):
        self.good, self.bad = Stroke(style.MAIN, 4), Stroke(style.HANDLE, 5)
        self.good_dots, self.bad_dots = Fill(style.MAIN), Fill(style.HANDLE)
        self.truth, self.words = Stroke(style.ACCENT, 4), Fill(style.ACCENT)
        self.over = [self.truth, self.good, self.bad, self.good_dots, self.bad_dots, self.words]

    def make_controls(self):
        self.level = Slider("confidence", 95, 50, 99.9, 0.1, lambda v: f"{plain(v)}%")
        self.n = Slider("sample size $n$", 20, 2, 200, 1, lambda v: f"{v:.0f}")
        self.trials = Slider("samples", 40, 1, self.MOST, 1, lambda v: f"{v:.0f}")
        return [self.level, self.n, self.trials]

    def update(self, params):
        self.accept(params, "about", *self.allowed)
        self.dial(params, "level", self.level, 50, 99.9, "confidence level")
        self.dial(params, "n", self.n, 2, 200, "sample size")
        self.dial(params, "trials", self.trials, 1, self.MOST, "number of samples")

    def experiment(self):
        return (int(self.n.target),)

    def play(self, rng):
        samples = rng.normal(self.MEAN, self.SD, (self.MOST, int(self.n.target)))
        self.middles, self.sds = samples.mean(axis=1), samples.std(axis=1, ddof=1)

    def tidy(self, s):
        s = re.sub(r"(\d) ?(?:%|percent\b)", r"\1", s)
        return super().tidy(re.sub(r"^\W*(?:make it|use|try|go to|now|what about|how about|set it to|at)? ?(\d+(?:\.\d+)?)(?: confidence| confident| sure)?\W*$", r"set the confidence to \1", s))

    def reach(self, level):
        """How far each interval goes either way."""
        n = int(self.n.target)
        return st.t.ppf(0.5 + level / 200, n - 1) * self.sds / np.sqrt(n)

    def caught(self, count):
        return np.abs(self.middles[:count] - self.MEAN) <= self.reach(self.level.target)[:count]

    def framing(self):
        n = int(self.n.target)
        half = 1.35 * min(st.t.ppf(0.5 + self.level.target / 200, n - 1), 8) * self.SD / np.sqrt(n) + 2 * self.SD / np.sqrt(n)
        rows = max(self.wanted(), 5)
        return (self.MEAN - half, self.MEAN + half), (-0.12 * rows, 1.12 * rows)

    def redraw(self):
        plane, count = self.plane, max(self.drawn, 1)
        plane.grid.draw()
        reach, rows = self.reach(self.level.value)[:count], max(self.wanted(), 5)
        good = np.abs(self.middles[:count] - self.MEAN) <= reach
        ys = rows - np.arange(count) - 0.5
        for want, lines, dots in ((True, self.good, self.good_dots), (False, self.bad, self.bad_dots)):
            mine = np.flatnonzero(good == want)
            lines.draw(*(p for i in mine for p in plane.line((self.middles[i] - reach[i], ys[i]), (self.middles[i] + reach[i], ys[i]))))
            dots.draw(*(p for i in mine for p in self.spot(self.middles[i], ys[i], min(0.07, 0.3 * plane.y_scale))))
        self.truth.draw(*self.upright(0.1, 0.92))
        self.words.draw(text(f"true mean {plain(self.MEAN)}", (plane.to_screen(self.MEAN, 0)[0, 0], plane.top - 0.32), 0.21, "center"))

    def upright(self, low, high):
        plane = self.plane
        sx, tall = plane.to_screen(self.MEAN, 0)[0, 0], plane.top - plane.bottom
        return [corners([(sx, plane.bottom + low * tall), (sx, plane.bottom + high * tall)])] if plane.left < sx < plane.right else []

    def knobs(self):
        return [self.turn("confidence level", r"\b(?:the )?(?:confidence(?: level)?|level)\b", self.level, nudge=4, more=r"\bmore (?:sure|certain)\b", less=r"\bless (?:sure|certain)\b"),
                self.turn("sample size", r"\b(?:the )?(?:sample ?-?sizes?|size(?: of (?:the |each )?samples?)?|n)\b", self.n, whole=True, nudge=10, more=r"\b(?:bigger|larger)(?= samples?)", less=r"\bsmaller(?= samples?)"),
                self.turn("number of samples", r"\b(?:the )?(?:number of )?(?:samples|intervals|trials|times)\b", self.trials, whole=True, nudge=20)]

    def formulas(self):
        return r"\bar{x} \pm t\,\frac{s}{\sqrt{n}}", rf"t = {plain(st.t.ppf(0.5 + self.level.target / 200, int(self.n.target) - 1), 3)}"

    def readout(self):
        count = max(self.drawn, 1)
        hits = int(self.caught(count).sum())
        return [f"{hits} of {count} caught the true mean", f"({100 * hits / count:.3g}%; {plain(self.level.target)}% in the long run)", "red ones missed"]


SAMPLING = {c.about: c for c in (Means, Flips, Dice, Intervals)}
