"""Distributions, hypothesis tests and Bayes' theorem."""
from __future__ import annotations

import re

import numpy as np
from scipy import stats as st

from mathaide import style
from mathaide.edits import _number
from mathaide.knobs import Knob
from mathaide.linked import Variable
from mathaide.pieces import Choice, EasedPoint, Fill, Slider, Stroke, corners, dashes, text
from mathaide.request import RequestError
from mathaide.stats import DISTRIBUTIONS, plain, read_part
from mathaide.visuals.charts import Chart, Grips

SIDES = {"within": "between", "middle": "between", "between": "between", "exactly": "between", "outside": "outside",
         "below": "below", "bottom": "below", "above": "above", "top": "above"}
PART_WORDS = set("""shade shaded show me what about whats is the of area areas region part parts probability probabilities chance that being a an between and to from below above under over
    more less than least at most no fewer greater bigger smaller larger or equal exactly within middle top bottom highest lowest upper lower largest smallest percent percentile st nd rd th
    standard deviation deviations std dev sd sds sigma sigmas mean x k z left right how many much heads tails successes higher find now just only values value everything up
    getting s curve distribution in for be are""".split())


def set_slider(slider, value):
    slider.target = float(value)
    slider.draw()


class Distribution(Chart):
    """A probability distribution, with part of it shaded and measured."""
    kind, title = "distribution", "Normal distribution"
    subjects = {"name"}
    examples = [dict(name="normal"), dict(name="binomial"), dict(name="normal", rule=True), dict(name="poisson"), dict(name="exponential"),
                dict(name="uniform"), dict(name="t"), dict(name="chi"), dict(name="geometric"), dict(name="gamma"), dict(name="beta"), dict(name="lognormal"), dict(name="f")]
    formula_size = 0.3
    snug = (0.45, 0.7)

    def setup(self, params):
        self.accept(params, "name", "settings", "part", "rule", "cumulative", "compare")
        self.name = params.get("name", "normal")
        self.about = DISTRIBUTIONS[self.name]
        self.title = self.about.title
        self.dials = {}
        for key, s in self.about.settings.items():
            self.dials[key] = Slider(s.label, s.value, s.low, s.high, s.step, lambda v: plain(v))
        self._set(params.get("settings", {}))
        normal = self.name == "normal"
        self.side = Choice("shade", {"below": "below", "between": "between", "above": "above", "outside": "outside"}, "between")
        self.show = Choice("show", {"chances" if self.about.discrete else "curve": "curve", "total": "total"} | ({"1-2-3 sd": "rule"} if normal else {"vs normal": "normal"}), "curve")
        self.controls = [*self.dials.values(), self.side, self.show]
        self.part = ("within", 1.0)
        self.low, self.high = self._ends()
        self._shade(params.get("part", self.part))
        self._show(params)
        self.ends = EasedPoint(self._ends())
        self.eased = [self.ends]
        self.body, self.shaded = Fill(style.MAIN, 0.14), Fill(style.ACCENT, 0.5)
        self.bands = [Fill(style.MAIN, o) for o in (0.16, 0.24, 0.34)]
        self.curve, self.other = Stroke(style.MAIN, 5), Stroke(style.THIRD, 4)
        self.guides, self.spans, self.words = Stroke(style.ACCENT, 3), Stroke(style.INK, 2.5), Fill(style.INK)
        self.sigmas = Fill(style.MUTED)
        self.grip = Grips(self, self._pull)
        self.grips = [self.grip]
        self.under = [self.body, *self.bands, self.shaded]
        self.over = [self.curve, self.other, self.guides, self.spans, self.sigmas, self.words, self.grip.dots]

    # -- Settings --

    def _set(self, wanted: dict):
        now = {k: d.target for k, d in self.dials.items()} | wanted
        for key, value in wanted.items():
            s = self.about.settings[key]
            most = 1000 if key == "n" else 1 if s.high == 1 else 200 if s.step == 1 else 1e5
            least = 1 if s.step == 1 else 0 if s.high == 1 else -1e5 if s.low < 0 else 1e-3
            if not least <= value <= most:
                raise RequestError(f"The {self._plain_label(key)} can be {plain(least)} to {plain(most)}.")
            if s.step == 1 and value != round(value):
                raise RequestError(f"The {self._plain_label(key)} has to be a whole number.")
        if problem := self.about.needs(now):
            raise RequestError(problem)
        for key, value in wanted.items():
            s, dial = self.about.settings[key], self.dials[key]
            if value > dial.high:  # make room, so the slider can still go either way
                dial.high = 2.0 * value
                if s.low < 0:
                    dial.low = -dial.high
                dial.increment = s.step if s.step == 1 or value < 20 else 1.0
            if value < dial.low:
                dial.low = 2.0 * value if value < 0 else s.low if s.high == 1 else value / 10
                dial.increment = min(dial.increment, value / 10) if 0 < value < s.low else dial.increment
            set_slider(dial, value)

    def _plain_label(self, key):
        return re.sub(r"\s*\$[^$]*\$", "", self.about.settings[key].label) or key

    def settings(self, now=False) -> dict:
        out = {k: d.value if now else d.target for k, d in self.dials.items()}
        for k, s in self.about.settings.items():
            out[k] = round(out[k]) if s.step == 1 else out[k]
        if self.name == "uniform" and out["high"] - out["low"] < 1e-6:
            out["high"] = out["low"] + 1e-6
        return out

    def dist(self, now=False):
        key = tuple(self.settings(now).values())
        kept = self.__dict__.setdefault("_kept", {})
        if (now, key) not in kept:
            kept.pop(next((k for k in kept if k[0] == now), None), None)
            kept[now, key] = self.about.make(**self.settings(now))
        return kept[now, key]

    def centre(self) -> tuple[float, float]:
        """The mean and standard deviation, or a stand-in where there is none."""
        mean, var = (float(v) for v in self.dist().stats("mv"))
        if not np.isfinite(mean) or not np.isfinite(var):
            q = self.dist().ppf([0.25, 0.5, 0.75])
            mean, var = float(q[1]) if not np.isfinite(mean) else mean, ((q[2] - q[0]) / 1.35) ** 2
        return mean, float(np.sqrt(var))

    # -- The shaded part --

    def _ends(self) -> tuple[float, float]:
        """Both ends, in numbers, for the settings as they'll be."""
        how, *size = self.part
        d, (mean, sd) = self.dist(), self.centre()
        low, high = getattr(self, "low", mean - sd), getattr(self, "high", mean + sd)
        if how == "within":
            low, high = mean - size[0] * sd, mean + size[0] * sd
        elif how == "middle":
            low, high = d.ppf([(1 - size[0]) / 2, (1 + size[0]) / 2])
        elif how in ("bottom", "top"):
            low, high = (low, d.ppf(size[0])) if how == "bottom" else (d.ppf(1 - size[0]), high)
        elif how == "exactly":
            low = high = size[0]
        elif how in ("between", "outside"):
            low, high = size[:2]
        elif how == "below":
            high = size[0]
        else:
            low = size[0]
        if self.about.discrete:
            low, high = (np.ceil(low - 1e-9), np.floor(high + 1e-9)) if how == "within" else np.round([low, high])
            if low > high and how == "within":
                low = high = np.round(mean)
        if self.name in ("exponential", "chi", "f", "gamma", "beta", "lognormal", "uniform"):
            edge = d.support()
            low, high = np.clip([low, high], *(np.array(edge) if how == "within" else (-np.inf, np.inf)))
        return float(low), float(high)

    def _shade(self, part):
        how, *size = part
        if how in ("middle", "bottom", "top") and not 0 < size[0] < 1:
            raise RequestError("That percentage has to be between 0 and 100.")
        if how == "within" and size[0] <= 0:
            raise RequestError("That has to be more than 0 standard deviations.")
        if how == "exactly" and not self.about.discrete:
            raise RequestError("A single exact value has no area under a smooth curve. Try a range, such as between 1 and 2.")
        if self.about.discrete and how in ("below", "above") and len(size) > 1 and size[1]:  # fewer than 4 is up to 3
            size[0] += -1 if how == "below" else 1
        self.part = (how, *size[:2 if how in ("between", "outside") else 1])
        self.side.set(SIDES[how])
        self.side.draw()
        self.low, self.high = self._ends()
        mean, sd = self.centre()
        if self.low > self.high and how in ("below", "bottom"):  # keep the end not in use on its own side
            self.low = min(mean - sd, self.high - sd)
        elif self.low > self.high:
            self.high = max(mean + sd, self.low + sd)

    def chance(self) -> float:
        d, side = self.dist(), self.side.value
        low, high = self._ends()
        under = d.cdf(low - 1 if self.about.discrete else low)
        if side == "below":
            return float(d.cdf(high))
        if side == "above":
            return float(1 - under)
        inside = float(d.cdf(high) - under)
        return inside if side == "between" else 1 - inside

    def _pull(self, i, xv, _):
        ends = self.used()
        name = ends[i]
        (x0, x1), _ = self.plane.remember()
        step = 1.0 if self.about.discrete else 10.0 ** np.floor(np.log10((x1 - x0) / 25))
        value = round(xv / step) * step
        low, high = self.low, self.high
        if name == "low":
            low = min(value, high) if self.side.value in ("between", "outside") else value
        else:
            high = max(value, low) if self.side.value in ("between", "outside") else value
        self._put_ends(low, high)

    def _put_ends(self, low, high):
        side = self.side.value
        if side in ("between", "outside") and low > high:
            raise RequestError("The left end has to stay to the left of the right end.")
        self.low, self.high = float(low), float(high)
        self.part = (side, self.low, self.high) if side in ("between", "outside") else (side, self.high if side == "below" else self.low)
        self.dirty = True

    def variables(self):
        def put(name):
            return lambda v: self._put_ends(*(v if name == end else old for end, old in (("low", self.low), ("high", self.high))))
        (low, high), _ = self.framing()
        step = 1.0 if self.about.discrete else 10.0 ** np.floor(np.log10((high - low) / 40))
        low, high = np.floor(low), np.ceil(high)
        used = self.used()
        return [Variable({"low": "left end", "high": "right end"}[name] if len(used) == 2 else "end of the shading", lambda n=name: getattr(self, n), put(name), float(low), float(high), step, across=len(used))
                for name in used]

    def used(self) -> list[str]:
        return {"below": ["high"], "above": ["low"]}.get(self.side.value, ["low", "high"])

    # -- Requests --

    def _show(self, params):
        if params.get("rule"):
            self.show.set("rule")
        elif params.get("cumulative"):
            self.show.set("total")
        elif params.get("compare") and self.name != "normal":
            self.show.set("normal")
        self.show.draw()

    def needs_rebuild(self, params):
        return params.get("name", self.name) != self.name or set(params) == {"name"}

    def carry_over(self):
        return {"name": self.name}

    def update(self, params):
        self.accept(params, "name", "settings", "part", "rule", "cumulative", "compare")
        self._set(params.get("settings", {}))
        if "part" in params:
            self._shade(params["part"])
        self._show(params)

    def tidy(self, s):
        """ "Set p to 30%" means 0.3."""
        return re.sub(rf"(\b(?:p|chance|probability|rate)\b(?: of \w+)?(?: (?:to|is|be|at|=|of))* ?)(\d+(?:\.\d+)?) ?(?:%|percent\b)", lambda m: f"{m[1]}{float(m[2]) / 100:g}", s) if "p" in self.dials else s

    def state(self):
        return self.part, self.low, self.high

    def put_back(self, state):
        self.part, self.low, self.high = state

    def said(self, s):
        words = re.findall(r"[a-z]+", s)
        if words and all(w in PART_WORDS for w in words) and (part := read_part(s)) is not None:
            self._shade(part)
            if self.show.value == "rule":
                self.show.set("curve")
                self.show.draw()
            return f"shaded {part[0]} {' to '.join(plain(v) for v in part[1:] if v is not True and v is not False)}"
        return None

    def knobs(self):
        found = []
        for key, s in self.about.settings.items():
            dial = self.dials[key]
            low, high = (-1e5 if s.low < 0 else 0 if s.high == 1 else 1 if s.step == 1 else 1e-3), (1 if s.high == 1 else 1000 if key == "n" else 200 if s.step == 1 else 1e5)
            found.append(Knob(self._plain_label(key), s.words, lambda d=dial: d.target, lambda v, k=key: self._set({k: v}), low, high, whole=s.step == 1,
                              nudge=0.1 if s.high == 1 else 5 if key == "n" else 1.0 if s.low < 0 or s.step == 1 else None, more=s.more, less=s.less))
        end = r"(?:end|edge|side|limit|bound(?:ary)?|line|cut ?-?off)\b"
        return [*found, Knob("left end", rf"\b(?:the )?(?:left|lower) {end}", lambda: self.low, lambda v: self._put_ends(v, self.high)),
                Knob("right end", rf"\b(?:the )?(?:(?:right|upper) )?{end}", lambda: self.high, lambda v: self._put_ends(self.low, v))]

    def switches(self):
        show = r"\b(?:show|see|draw|switch to|use|add|compare(?: it)?(?: with| to)?)(?: me)?(?: the| a)? "
        extra = [(show + r"(?:1 2 3 sd|rule|empirical rule)\b", self.choose(self.show, "rule", "the 68-95-99.7 rule"))] if self.name == "normal" else \
            [(show + r"normal(?: curve| distribution)?\b", self.choose(self.show, "normal", "compared with a normal curve"))]
        return [*extra, (show + r"(?:running total|cumulative(?: \w+)?|cdf|total)\b", self.choose(self.show, "total", "running total")),
                (show + r"(?:curve|density|pdf|chances|bars)\b", self.choose(self.show, "curve", "the distribution itself")),
                (r"\b(?:shade |show )?(?:the )?(?:outside|tails|both tails)\b", self.choose(self.side, "outside", "the outside"))]

    # -- Drawing --

    def framing(self):
        d, (mean, sd) = self.dist(), self.centre()
        if self.name == "normal":
            low, high = mean - 3.7 * sd, mean + 3.7 * sd
        elif self.name == "uniform":
            a, b = d.support()
            low, high = a - 0.25 * (b - a), b + 0.25 * (b - a)
        elif self.name == "t":
            low, high = -5.0, 5.0
        elif self.about.discrete:
            low, high = d.ppf([0.0005, 0.9995]) + [-1.2, 1.2]
        elif self.name == "beta":
            low, high = -0.06, 1.06
        else:
            high = float(d.ppf(0.99))
            low = -0.06 * high
        low, high = float(low), float(high)
        room = high - low
        for name in self.used():  # the ends of the shaded part should be in sight
            at = getattr(self, name) if not self.show.value == "rule" else mean
            low, high = min(low, max(at - 0.05 * room, low - room)), max(high, min(at + 0.05 * room, high + room))
        if self.show.value == "total":
            return (low, high), (-0.15, 1.12)
        if self.about.discrete:
            top = float(d.pmf(np.arange(np.floor(low), np.ceil(high) + 1)).max())
        else:
            # Some shoot up without end at one side; those are cut off.
            top = min(float(np.nanmax(d.pdf(np.linspace(*d.ppf([0.03, 0.97]), 200)))), 5 * float(d.pdf(d.median())))
        return (low, high), ((-0.27 if self.show.value == "rule" else -0.17) * top, (1.85 if self.show.value == "rule" else 1.18) * top)

    def step(self, dt):
        if self.side.value != SIDES[self.part[0]]:  # clicked on
            self._put_ends(min(self.low, self.high), max(self.low, self.high))
        ends = self._ends()
        self.low, self.high = (ends[0] if "low" in self.used() else self.low), (ends[1] if "high" in self.used() else self.high)
        if tuple(self.ends.target) != (self.low, self.high):
            self.ends.set((self.low, self.high))
        super().step(dt)

    def _under(self, a, b, d) -> list:
        """The area under the curve between two values."""
        a, b = max(a, self.plane.x0), min(b, self.plane.x1)
        if b <= a:
            return []
        xs = np.linspace(a, b, max(3, int(300 * (b - a) / (self.plane.x1 - self.plane.x0))))
        ys = np.clip(np.nan_to_num(d.pdf(xs), nan=0.0, posinf=1e9), 0, self.plane.y1) * self.reveal
        return [corners(self.plane.to_screen(np.r_[a, xs, b, a], np.r_[0, ys, 0, 0]))]

    def redraw(self):
        plane, d, show = self.plane, self.dist(now=True), self.show.value
        a, b = self.ends.value
        side = self.side.value
        for piece in (self.body, *self.bands, self.shaded, self.curve, self.other, self.guides, self.spans, self.words, self.sigmas):
            piece.draw()
        picked = {"below": [(-np.inf, b)], "above": [(a, np.inf)], "between": [(a, b)], "outside": [(-np.inf, a), (b, np.inf)]}[side]
        if show == "total":
            self._draw_total(d, a, b)
        elif self.about.discrete:
            self._draw_bars(d, a, b, side)
        else:
            xs = np.unique(np.r_[plane.samples(400), [v + e for v in d.support() if np.isfinite(v) for e in (-1e-6, 1e-6)]])
            ys = d.pdf(xs) * self.reveal
            self.curve.draw(*plane.curve(xs, np.where(np.isfinite(ys), ys, 1e9)))
            if show == "rule":
                self._draw_rule(d)
            else:
                self.body.draw(*self._under(plane.x0, plane.x1, d))
                self.shaded.draw(*(p for ends in picked for p in self._under(*ends, d)))
        if show == "normal":
            mean, sd = (0.0, 1.0) if self.name == "t" else self.centre()
            xs = plane.samples(300)
            self.other.draw(*plane.curve(xs, st.norm(mean, max(sd, 1e-6)).pdf(xs) * self.reveal))
        if self.name == "normal":
            self._draw_sigmas()
        used = [a if n == "low" else b for n in self.used()] if show != "rule" else []
        heights = [0.0] * len(used)
        if not self.about.discrete and show != "total":
            heights = [min(float(np.nan_to_num(d.pdf(v), posinf=plane.y1)) * self.reveal, plane.y1) for v in used]
            self.guides.draw(*(p for v, h in zip(used, heights) for p in plane.line((v, 0), (v, h))))
        self.grip.draw(np.array(used), np.zeros(len(used)))

    def _draw_bars(self, d, a, b, side):
        plane = self.plane
        ks = np.arange(max(np.ceil(plane.x0), d.support()[0]), min(np.floor(plane.x1), d.support()[1]) + 1)
        inside = (ks > a - 0.5) & (ks < b + 0.5)
        inside = {"below": ks < b + 0.5, "above": ks > a - 0.5, "between": inside, "outside": ~inside}[side]
        tops = d.pmf(ks) * self.reveal
        bars = [self.bar(k - 0.42, k + 0.42, 0, min(t, plane.y1)) for k, t in zip(ks, tops)]
        self.body.draw(*(p for bar in bars for p in bar))
        self.shaded.draw(*(p for bar, mine in zip(bars, inside) if mine for p in bar))
        self.curve.draw(*(p for bar in bars for p in bar) if len(bars) < 80 else ())

    def _draw_total(self, d, a, b):
        plane = self.plane
        if self.about.discrete:
            ks = np.arange(np.floor(plane.x0), np.ceil(plane.x1) + 1)
            xs, ys = np.repeat(ks, 2)[1:], np.repeat(d.cdf(ks), 2)[:-1]
        else:
            xs = plane.samples(400)
            ys = d.cdf(xs)
        self.curve.draw(*(p for i in range(len(xs) - 1) for p in plane.line((xs[i], ys[i] * self.reveal), (xs[i + 1], ys[i + 1] * self.reveal))) if self.about.discrete else plane.curve(xs, ys * self.reveal))
        guides, words = [], []
        for name in self.used():
            at = a if name == "low" else b
            height = float(d.cdf(at - (1 if self.about.discrete and name == "low" else 0)))
            if plane.x0 < at < plane.x1:
                guides += dashes(plane.to_screen(at, 0)[0], plane.to_screen(at, height)[0]) if height > 0.01 else []
                guides += dashes(plane.to_screen(at, height)[0], plane.to_screen(plane.x0, height)[0])
                if height > 0.04:
                    words.append(text(plain(height, 3), (plane.left + 0.75, plane.to_screen(0, height)[0, 1] + 0.07), 0.2))
        self.guides.draw(*guides)
        self.words.draw(*words)

    def _draw_rule(self, d):
        mean, sd = self.dials["mean"].value, self.dials["sd"].value
        spans, words, peak = [], [], float(d.pdf(mean))
        for i, k in enumerate((3, 2, 1)):
            self.bands[i].draw(*self._under(mean - k * sd, mean + k * sd, d))
            height = (1.08 + 0.16 * k) * peak
            (left, y), (right, _) = self.plane.to_screen([mean - k * sd, mean + k * sd], height)
            if self.plane.left < left and right < self.plane.right and y < self.plane.top - 0.3:
                middle, room = (left + right) / 2, 0.42
                spans += [corners([(left, y), (middle - room, y)]), corners([(middle + room, y), (right, y)]), corners([(left, y - 0.08), (left, y + 0.08)]), corners([(right, y - 0.08), (right, y + 0.08)])]
                words.append(text(("68.3%", "95.4%", "99.7%")[k - 1], (middle, y - 0.08), 0.22, "center"))
        self.spans.draw(*spans)
        self.words.draw(*words)

    def _draw_sigmas(self):
        mean, sd = self.dials["mean"].value, self.dials["sd"].value
        names = [rf"$\mu{'+' if k > 0 else '-'}{abs(k) if abs(k) > 1 else ''}\sigma$" if k else r"$\mu$" for k in range(-3, 4)]
        spots = [self.plane.to_screen(mean + k * sd, 0)[0, 0] for k in range(-3, 4)]
        if spots[1] - spots[0] > 0.7:
            self.sigmas.draw(*(text(n, (at, self.plane.bottom + 0.1), 0.19, "center") for n, at in zip(names, spots) if self.plane.left + 0.3 < at < self.plane.right - 0.3))

    # -- Words --

    def formulas(self):
        low, high, side = self.low, self.high, self.side.value
        if self.show.value == "rule":
            return "f(x) = " + self.about.formula, ""
        less, letter = (r"\leq", "X")
        said = {"below": rf"{letter} {less} {plain(high)}", "above": rf"{letter} \geq {plain(low)}",
                "between": rf"{letter} = {plain(low)}" if low == high else rf"{plain(low)} {less} {letter} {less} {plain(high)}",
                "outside": rf"{letter} < {plain(low)}\ \mathrm{{or}}\ {letter} > {plain(high)}"}[side]
        lead = "P(X=k) = " if self.about.discrete else "f(x) = "
        return lead + self.about.formula, rf"P({said}) = {plain(self.chance())}"

    def readout(self):
        mean, var = (float(v) for v in self.dist().stats("mv"))
        lines = [f"mean = {plain(mean) if np.isfinite(mean) else 'none'}", f"standard deviation = {plain(np.sqrt(var)) if np.isfinite(var) else 'none'}"]
        if self.show.value == "rule":
            return lines
        lines.insert(0, f"shaded: {100 * self.chance():.4g}%")
        if self.name == "normal":
            zs = [(getattr(self, n) - mean) / np.sqrt(var) for n in self.used()]
            lines = [lines[0], "z = " + " and ".join(plain(z, 3) for z in zs)]
        return [*lines, "drag a red dot"]


class Test(Chart):
    """Whether a result is surprising enough, if nothing is really going on."""
    kind, title = "test", "Hypothesis test"
    subjects = {"z"}
    examples = [dict(z=2.1), dict(z=1.3), dict(z=-2.6)]
    formula_size = 0.32

    def setup(self, params):
        self.accept(params, "z", "alpha", "tails", "effect")
        self.score = Slider("test statistic $z$", 2.1, -5, 5, 0.01, lambda v: plain(v, 3))
        self.alpha = Slider(r"significance level $\alpha$", 0.05, 0.001, 0.3, 0.001, lambda v: plain(v, 3))
        self.effect = Slider("true effect", 0, 0, 5, 0.1, lambda v: "none" if v == 0 else plain(v, 2))
        self.tails = Choice("tails", {"left": "left", "both": "both", "right": "right"}, "both")
        self.controls = [self.score, self.alpha, self.effect, self.tails]
        self.reject, self.miss, self.p_area = Fill(style.HANDLE, 0.4), Fill(style.THIRD, 0.35), Fill(style.ACCENT, 0.6)
        self.curve, self.other, self.line, self.cut = Stroke(style.MAIN, 5), Stroke(style.THIRD, 5), Stroke(style.ACCENT, 4), Stroke(style.HANDLE, 3)
        self.words, self.red = Fill(style.ACCENT), Fill(style.HANDLE)
        self.grip = Grips(self, lambda i, xv, _: self.score.set(xv))
        self.grips = [self.grip]
        self.under = [self.miss, self.reject, self.p_area]
        self.over = [self.curve, self.other, self.cut, self.line, self.words, self.red, self.grip.dots]
        self.update(params)

    def update(self, params):
        self.accept(params, "z", "alpha", "tails", "effect")
        for key, dial, low, high, name in (("z", self.score, -5, 5, "test statistic"), ("alpha", self.alpha, 0.001, 0.3, "significance level"), ("effect", self.effect, 0, 5, "true effect")):
            if key in params:
                if not low <= params[key] <= high:
                    raise RequestError(f"The {name} can be {low} to {high}.")
                set_slider(dial, params[key])
        if "tails" in params:
            self.tails.set(params["tails"])
            self.tails.draw()

    def framing(self):
        return (-5.2, 5.2 if self.effect.target < 1.5 else 5.2 + self.effect.target - 1.5), (-0.07, 0.47)

    def cuts(self, alpha):
        both = st.norm.ppf(1 - alpha / 2)
        return {"both": [-both, both], "left": [st.norm.ppf(alpha)], "right": [st.norm.ppf(1 - alpha)]}[self.tails.value]

    def p_value(self):
        z = self.score.target
        return float({"both": 2 * st.norm.sf(abs(z)), "left": st.norm.cdf(z), "right": st.norm.sf(z)}[self.tails.value])

    def power(self):
        cuts, shift = self.cuts(self.alpha.target), self.effect.target
        side = self.tails.value
        return float((st.norm.cdf(cuts[0] - shift) if side != "right" else 0) + (st.norm.sf(cuts[-1] - shift) if side != "left" else 0))

    def _area(self, a, b, shift=0.0):
        a, b = max(a, self.plane.x0), min(b, self.plane.x1)
        if b <= a:
            return []
        xs = np.linspace(a, b, max(3, int(250 * (b - a) / (self.plane.x1 - self.plane.x0))))
        return self.plane.polygon([(a, 0), *zip(xs, st.norm.pdf(xs - shift) * self.reveal), (b, 0)])

    def redraw(self):
        plane, z, side = self.plane, self.score.value, self.tails.value
        cuts, xs = self.cuts(self.alpha.value), plane.samples(300)
        far = {"both": [(-np.inf, cuts[0]), (cuts[-1], np.inf)], "left": [(-np.inf, cuts[0])], "right": [(cuts[0], np.inf)]}[side]
        beyond = {"both": [(-np.inf, -abs(z)), (abs(z), np.inf)], "left": [(-np.inf, z)], "right": [(z, np.inf)]}[side]
        self.reject.draw(*(p for ends in far for p in self._area(*ends)))
        self.p_area.draw(*(p for ends in beyond for p in self._area(*ends)))
        self.curve.draw(*plane.curve(xs, st.norm.pdf(xs) * self.reveal))
        shift = self.effect.value
        on = shift > 0.01
        self.other.draw(*(plane.curve(xs, st.norm.pdf(xs - shift) * self.reveal) if on else []))
        self.miss.draw(*(self._area(*{"both": (cuts[0], cuts[-1]), "left": (cuts[0], np.inf), "right": (-np.inf, cuts[0])}[side], shift) if on else []))
        self.cut.draw(*(p for c in cuts if plane.x0 < c < plane.x1 for p in dashes(plane.to_screen(c, 0)[0], plane.to_screen(c, 0.2)[0])))
        self.red.draw(*(text(plain(c, 3), (plane.to_screen(c, 0)[0, 0] + (0.07 if c < 0 else -0.07), plane.to_screen(0, 0.18)[0, 1]), 0.19, "left" if c < 0 else "right") for c in cuts if plane.x0 < c < plane.x1))
        self.line.draw(*plane.line((z, 0), (z, 0.29)))
        self.words.draw(text(f"z = {plain(self.score.target, 3)}", (np.clip(plane.to_screen(z, 0)[0, 0], plane.left + 0.5, plane.right - 0.5), plane.to_screen(0, 0.3)[0, 1]), 0.22, "center"))
        self.grip.draw(np.array([z]), np.zeros(1))

    def knobs(self):
        def put(d):
            return lambda v: set_slider(d, v)
        return [Knob("significance level", r"\b(?:the )?(?:significance(?: level)?|alpha|level)\b", lambda: self.alpha.target, put(self.alpha), 0.001, 0.3, nudge=None),
                Knob("true effect", r"\b(?:the )?(?:true |real )?(?:effect(?: size)?|difference)\b", lambda: self.effect.target, put(self.effect), 0, 5),
                Knob("test statistic", r"\b(?:the )?(?:test statistic|statistic|z(?:[- ]?(?:score|value))?|score|result|line)\b", lambda: self.score.target, put(self.score), -5, 5, nudge=0.5)]

    def tidy(self, s):
        s = re.sub(r"(\d+(?:\.\d+)?) ?(?:%|percent\b)", lambda m: f"{float(m[1]) / 100:g}", s)
        return re.sub(r"\b1[- ]?(?=tail|side)", "single ", re.sub(r"\b2[- ]?(?=tail|side)", "both ", s))

    def switches(self):
        return [(rf"\b(?:the )?(?:{words})[- ]?(?:tail(?:ed)?|side(?:d)?)s?(?: test)?\b", self.choose(self.tails, value, f"{value} tail{'s' if value == 'both' else ''}"))
                for words, value in (("left|lower", "left"), ("right|upper|1|single", "right"), ("2|both", "both"))]

    def formulas(self):
        p, alpha = self.p_value(), self.alpha.target
        sign = "<" if p < alpha else r"\geq"
        return rf"p = {plain(p, 3)}", rf"p {sign} \alpha = {plain(alpha, 3)}"

    def readout(self):
        sure = self.p_value() < self.alpha.target
        lines = ["surprising: reject $H_0$" if sure else "not surprising enough"] + ([] if sure else ["to reject $H_0$"])
        if self.effect.target:
            power = self.power()
            return [*lines, f"power = {plain(power, 3)}", f"missed: {plain(1 - power, 3)} (type II)"][:4]
        return [*lines, "yellow area = p"]


class Bayes(Chart):
    """What a positive test means, once you count how rare the thing is."""
    kind, title = "bayes", "Bayes' theorem"
    subjects = {"prior", "caught", "alarm"}
    examples = [dict(prior=0.1, caught=0.9, alarm=0.1), dict(prior=0.01, caught=0.99, alarm=0.05), dict(prior=0.5, caught=0.8, alarm=0.3)]
    across = up = False
    formula_size = 0.3
    ACROSS, UP = 40, 25

    def setup(self, params):
        self.accept(params, "prior", "caught", "alarm")
        percent = lambda v: f"{100 * v:.3g}%"
        self.prior = Slider("have it", 0.1, 0, 1, 0.005, percent)
        self.caught = Slider("true positive rate", 0.9, 0, 1, 0.01, percent)
        self.alarm = Slider("false positive rate", 0.1, 0, 1, 0.01, percent)
        self.view = Choice("show", {"1000 people": "people", "areas": "areas"}, "people")
        self.controls = [self.prior, self.caught, self.alarm, self.view]
        self.pieces = [Fill(c, o) for c, o in ((style.ACCENT, 0.95), (style.ACCENT, 0.3), (style.MAIN, 0.95), (style.MAIN, 0.25))]
        self.words = Fill(style.INK)
        self.over = [*self.pieces, self.words]
        self.update(params)

    def update(self, params):
        self.accept(params, "prior", "caught", "alarm")
        for key, dial in (("prior", self.prior), ("caught", self.caught), ("alarm", self.alarm)):
            if key in params:
                if not 0 <= params[key] <= 1:
                    raise RequestError("Those have to be between 0 and 100 percent.")
                set_slider(dial, params[key])

    def framing(self):
        return (0.0, 1.0), (0.0, 1.0)

    def shares(self, now=False):
        prior, caught, alarm = (d.value if now else d.target for d in (self.prior, self.caught, self.alarm))
        return np.array([prior * caught, prior * (1 - caught), (1 - prior) * alarm, (1 - prior) * (1 - alarm)])

    def redraw(self):
        self.plane.grid.draw()
        self.plane.axes.draw()
        left, right, bottom, top = style.PLOT[0] + 0.3, style.PLOT[1] - 0.3, style.PLOT[2] + 0.55, style.PLOT[3] - 0.3
        shares = self.shares(now=True)
        if self.view.value == "people":
            counts = self.people(shares)
            who = np.repeat(np.arange(4), counts)
            seen = np.arange(1000) < 1000 * self.reveal
            wide, high = (right - left) / self.ACROSS, (top - bottom) / self.UP
            r = 0.36 * min(wide, high)
            i = np.arange(1000)
            xs, ys = left + (i // self.UP + 0.5) * wide, top - (i % self.UP + 0.5) * high
            for k, piece in enumerate(self.pieces):
                mine = (who == k) & seen
                piece.set_points(squares(xs[mine], ys[mine], r))
        else:
            prior, caught, alarm = self.prior.value, self.caught.value, self.alarm.value
            split = left + prior * (right - left)
            up = lambda share: bottom + share * (top - bottom) * self.reveal
            full = up(1.0)
            for piece, box in zip(self.pieces, ((left, split, bottom, up(caught)), (left, split, up(caught), full), (split, right, bottom, up(alarm)), (split, right, up(alarm), full))):
                a, b, c, d = box
                piece.draw(*([corners([(a, c), (b, c), (b, d), (a, d), (a, c)])] if b - a > 0.004 and d - c > 0.004 else []))
        n = self.people(self.shares())
        self.words.draw(text(f"yellow have it, blue don't; bright ones test positive: {n[0]} + {n[2]}", (left, style.PLOT[2] + 0.2), 0.22, max_width=right - left))

    @staticmethod
    def people(shares):
        """1000 people split into whole numbers that still add up."""
        return np.diff(np.round(1000 * np.r_[0, np.cumsum(shares)])).astype(int)

    def answer(self):
        shares = self.shares()
        positive = shares[0] + shares[2]
        return shares[0] / positive if positive > 1e-12 else np.nan

    def tidy(self, s):
        # The dials are in percent, but chances are as often given as "0.3".
        s = re.sub(r"(?<![\d.])(0?\.\d+|1/\d+)(?! ?%| percent)", lambda m: f"{100 * _number(m[1]):g}", s)
        return re.sub(r"(\d) ?(?:%|percent\b)", r"\1", s)

    def knobs(self):
        def knob(name, words, dial):
            return Knob(name, words, lambda: 100 * dial.target, lambda v: set_slider(dial, v / 100), 0, 100, nudge=5)
        return [knob("share who have it", r"\b(?:the )?(?:prior(?: probability)?|prevalence|base rate|(?:share |number )?(?:who )?have it)\b", self.prior),
                knob("false positive rate", r"\b(?:the )?(?:false (?:positives?|alarms?)(?: rate)?|specificity)\b", self.alarm),
                knob("true positive rate", r"\b(?:the )?(?:sensitivity|(?:true )?positive rate|accuracy|true positives?)\b", self.caught)]

    def switches(self):
        return [(r"\b(?:show |as |see )?(?:me )?(?:the )?areas?\b", self.choose(self.view, "areas", "as areas")), (r"\b(?:show |as |see )?(?:me )?(?:the )?people\b", self.choose(self.view, "people", "as 1000 people"))]

    def formulas(self):
        a, _, b, _ = self.shares()
        if not np.isfinite(self.answer()):
            return "", r"\mathrm{nobody\ tests\ positive}"
        return r"P(A \mid +) = \frac{P(+ \mid A)\,P(A)}{P(+)}", rf"= \frac{{{plain(a, 3)}}}{{{plain(a, 3)} + {plain(b, 3)}}} = {plain(self.answer(), 3)}"

    def readout(self):
        if not np.isfinite(self.answer()):
            return ["nobody tests positive"]
        return ["of those who test positive,", f"{100 * self.answer():.3g}% really have it"]


def squares(xs, ys, r) -> np.ndarray:
    """Many little squares at once, laid out as pieces.join would."""
    if not len(xs):
        return np.zeros((0, 3))
    ring = np.array([(-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1)], float) * r
    out = np.zeros((len(xs), 10, 3))
    out[:, :9, :2] = ring + np.stack([xs, ys], axis=1)[:, None]
    out[:, 9] = out[:, 8]  # manim's "pen up" marker sits between one shape's end...
    return out.reshape(-1, 3)[:-1]

