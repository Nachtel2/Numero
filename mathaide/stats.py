"""Statistics: summaries, distributions, and reading requests about them.

No drawing here; see visuals/data.py and visuals/chance.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import stats as st

MOST_VALUES = 500


def plain(v: float, digits: int = 4) -> str:
    """A number as it's written in a note."""
    return f"{float(f'{v:.{digits}g}') + 0.0:.10g}".replace("-", "−")


# ---- Summaries --------------------------------------------------------------

def quartiles(values) -> tuple[float, float, float]:
    """As taught in school: the medians of the lower and upper halves, leaving out the middle value."""
    v = np.sort(values)
    half = len(v) // 2
    if half == 0:
        return (float(v[0]),) * 3
    return float(np.median(v[:half])), float(np.median(v)), float(np.median(v[-half:]))


def modes(values) -> list[float]:
    """The most common values; none if nothing repeats."""
    found, counts = np.unique(np.round(values, 6), return_counts=True)
    return [] if counts.max() == 1 else [float(v) for v in found[counts == counts.max()]]


def fences(values) -> tuple[float, float]:
    """Beyond these, a value counts as an outlier."""
    q1, _, q3 = quartiles(values)
    return q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def line_of_fit(xs, ys) -> tuple[float, float, float]:
    """Slope, height at 0, and correlation."""
    dx, dy = xs - xs.mean(), ys - ys.mean()
    across, up = (dx**2).sum(), (dy**2).sum()
    if across < 1e-12:
        return np.nan, np.nan, np.nan
    slope = (dx * dy).sum() / across
    return float(slope), float(ys.mean() - slope * xs.mean()), float((dx * dy).sum() / np.sqrt(across * up)) if up > 1e-12 else 0.0


def correlated(r: float, n: int, seed: int = 4) -> np.ndarray:
    """n points whose correlation is exactly r."""
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=(2, 200))[:, :n]
    a = (a - a.mean()) / a.std()
    b = b - b.mean()
    b = b - a * (a @ b) / (a @ a)
    b = b / b.std() if b.std() > 1e-9 else b
    return np.column_stack([5 + 1.8 * a, 5 + 1.8 * (r * a + np.sqrt(max(0.0, 1 - r * r)) * b)])


# ---- Distributions ----------------------------------------------------------

@dataclass
class Setting:
    label: str
    value: float
    low: float
    high: float
    step: float
    words: str
    more: str = r"(?!)"
    less: str = r"(?!)"


@dataclass
class Distribution:
    title: str
    settings: dict[str, Setting]
    make: Callable                      # settings -> a frozen scipy distribution
    formula: str                        # its density or probability, in LaTeX
    discrete: bool = False
    needs: Callable = field(default=lambda d: None)  # why these settings are impossible, if they are


P = Setting("chance $p$", 0.5, 0, 1, 0.01, r"\b(?:the )?(?:probability|chance|success rate|p)\b(?: of (?:success|heads))?")
_freedom = r"\b(?:the )?(?:degrees? of freedom|freedom|d\.?f\.?)\b"


def _with(setting: Setting, **changes) -> Setting:
    return Setting(**(vars(setting) | changes))


DISTRIBUTIONS = {
    "normal": Distribution("Normal distribution", {
        "mean": Setting(r"mean $\mu$", 0, -10, 10, 0.1, r"\b(?:the |its )?(?:mean|average|mu|mew|cent(?:er|re)|middle|peak|curve)\b"),
        "sd": Setting(r"standard deviation $\sigma$", 1, 0.1, 5, 0.1, r"\b(?:the |its )?(?:standard deviations?|std\.?(?: ?dev)?|s\.?d\.?|sigma|spread|width)\b",
                      r"\b(?:wider|flatter|fatter|widen)\b", r"\b(?:narrower|thinner|skinnier|narrow)\b")},
        lambda mean, sd: st.norm(mean, sd), r"\frac{1}{\sigma\sqrt{2\pi}}\, e^{-\frac{1}{2}\left(\frac{x-\mu}{\sigma}\right)^2}"),
    "uniform": Distribution("Uniform distribution", {
        "low": Setting("lowest", 0, -10, 10, 0.1, r"\b(?:the )?(?:lowest|minimum|lower (?:end|limit)|start)\b"),
        "high": Setting("highest", 4, -10, 10, 0.1, r"\b(?:the )?(?:highest|maximum|upper (?:end|limit)|end)\b")},
        lambda low, high: st.uniform(low, high - low), r"\frac{1}{b-a}",
        needs=lambda d: "The highest value has to be above the lowest." if d["high"] - d["low"] < 1e-9 else None),
    "exponential": Distribution("Exponential distribution", {
        "rate": Setting(r"rate $\lambda$", 1, 0.1, 5, 0.1, r"\b(?:the )?(?:rate|lambda)\b")},
        lambda rate: st.expon(scale=1 / rate), r"\lambda e^{-\lambda x}"),
    "t": Distribution("Student's t distribution", {
        "df": Setting("degrees of freedom", 3, 1, 30, 1, _freedom)},
        lambda df: st.t(df), r"c\left(1+\frac{x^2}{\nu}\right)^{-(\nu+1)/2}"),
    "chi": Distribution("Chi-squared distribution", {
        "df": Setting("degrees of freedom", 4, 1, 30, 1, _freedom)},
        lambda df: st.chi2(df), r"c\, x^{k/2-1} e^{-x/2}"),
    "f": Distribution("F distribution", {
        "df1": Setting("freedom, top", 5, 1, 30, 1, r"\b(?:the )?(?:first|top|numerator) (?:degrees? of freedom|df)\b"),
        "df2": Setting("freedom, bottom", 10, 1, 60, 1, r"\b(?:the )?(?:second|bottom|denominator) (?:degrees? of freedom|df)\b")},
        lambda df1, df2: st.f(df1, df2), r"c\, x^{a/2-1}\left(1+\frac{a}{b}x\right)^{-(a+b)/2}"),
    "gamma": Distribution("Gamma distribution", {
        "shape": Setting(r"shape $\alpha$", 3, 0.5, 20, 0.1, r"\b(?:the )?(?:shape|alpha)\b"),
        "rate": Setting(r"rate $\beta$", 1, 0.1, 5, 0.1, r"\b(?:the )?(?:rate|beta)\b")},
        lambda shape, rate: st.gamma(shape, scale=1 / rate), r"\frac{\beta^\alpha}{\Gamma(\alpha)}\, x^{\alpha-1} e^{-\beta x}"),
    "beta": Distribution("Beta distribution", {
        "a": Setting(r"$\alpha$", 2, 0.5, 20, 0.1, r"\b(?:the )?alpha\b"), "b": Setting(r"$\beta$", 5, 0.5, 20, 0.1, r"\b(?:the )?beta\b")},
        lambda a, b: st.beta(a, b), r"c\, x^{\alpha-1}(1-x)^{\beta-1}"),
    "lognormal": Distribution("Log-normal distribution", {
        "sd": Setting(r"spread $\sigma$", 0.6, 0.1, 1.5, 0.05, r"\b(?:the )?(?:standard deviation|sigma|spread)\b", r"\bwider\b", r"\bnarrower\b")},
        lambda sd: st.lognorm(sd), r"\frac{1}{x\sigma\sqrt{2\pi}}\, e^{-\frac{(\ln x)^2}{2\sigma^2}}"),
    "binomial": Distribution("Binomial distribution", {
        "n": Setting("tries $n$", 10, 1, 100, 1, r"\b(?:the )?(?:number of )?(?:trials?|tries|flips?|tosses|coins?|attempts?|n)\b"), "p": P},
        lambda n, p: st.binom(int(round(n)), p), r"\binom{n}{k}\, p^k (1-p)^{n-k}", True),
    "poisson": Distribution("Poisson distribution", {
        "rate": Setting(r"average $\lambda$", 4, 0.1, 30, 0.1, r"\b(?:the )?(?:rate|lambda|mean|average)\b")},
        lambda rate: st.poisson(rate), r"\frac{\lambda^k e^{-\lambda}}{k!}", True),
    "geometric": Distribution("Geometric distribution", {"p": _with(P, value=0.3, low=0.05)},
        lambda p: st.geom(p), r"(1-p)^{k-1}\, p", True),
}
NAMED = [  # tried in order
    ("lognormal", r"\blog[- ]?normal\b|\bln[- ]?normal\b"), ("binomial", r"\bbinomial\b|\bbernoulli\b"), ("poisson", r"\bpoiss?on\b"),
    ("geometric", r"\bgeometric (?:distribution|probabilit\w+|random)\b"), ("uniform", r"\buniform\b"), ("exponential", r"\bexponential (?:distribution|random|density|decay distribution)\b"),
    ("chi", r"\bchi[- ]?(?:squared?|\^2|sq)\b(?! test)|\bchi distribution\b"), ("gamma", r"\bgamma (?:distribution|density)\b|\bskewed (?:distribution|curve)\b"), ("beta", r"\bbeta (?:distribution|density)\b"),
    ("f", r"\bf[- ]distribution\b"), ("t", r"\bt[- ]?(?:distribution|curve)\b|\bstudents?\b(?: s)?(?: t)? (?:t\b|distribution)"),
    ("normal", r"\bnormal\b(?=.*\b(?:mean|deviation)\b)|\b(?:normal (?:distributions?|curves?|density|model|random)|bell[- ]?(?:shaped )?curves?|gaussians?|z[- ]?scores?|z[- ]?table|empirical rule|68\W+95\b.*?99(?:\.7)?|"
               r"normal(?= ?$))\b"),
    ("", r"\b(?:probability (?:distributions?|density)|pdf|cdf|cumulative distribution|(?<!sampling )(?<!frequency )distributions?)\b"),
]

NUM = r"(-?\s?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?)"
_is = r"(?:\s*(?:of|=|is|equals?|to|at|being|equal to))*\s*"


def value(text: str) -> float:
    top, _, bottom = text.replace(" ", "").partition("/")
    return float(top) / (float(bottom) if bottom and float(bottom) else 1)


def read_settings(s: str, wanted: dict[str, Setting]) -> tuple[dict, str]:
    """Settings given by name, and the sentence without them."""
    out = {}
    for key, setting in wanted.items():
        words = setting.words
        m = re.search(rf"(?:{words}){_is}{NUM}( ?%| percent)?(?![\w.])", s) or re.search(rf"(?<![\w.]){NUM}( ?%| percent)? (?:{words})", s)
        if m:
            out[key] = value(m[1]) / (100 if m[2] else 1)
            s = f"{s[:m.start()]} , {s[m.end():]}"
    return out, s


def read_part(s: str) -> tuple | None:
    """Which part of a distribution is meant: ("between", 1, 2), ("below", 3, strictly)..."""
    sd = r"(?:standard deviations?|std\.?(?: ?dev)?s?|s\.?d\.?s?|sigmas?)"
    if m := re.search(rf"\bwithin (?:about )?{NUM} {sd}\b", s) or re.search(rf"(?:\+ ?/ ?-|±) ?{NUM} {sd}\b", s):
        return "within", value(m[1])
    if m := re.search(rf"\bmiddle {NUM} ?(?:%|percent)", s):
        return "middle", value(m[1]) / 100
    if m := re.search(rf"\b(top|highest|upper|largest) {NUM} ?(?:%|percent)", s):
        return "top", value(m[2]) / 100
    if m := re.search(rf"\b(?:bottom|lowest|lower|smallest) {NUM} ?(?:%|percent)", s) or re.search(rf"{NUM}(?:st|nd|rd|th)? percentile", s) \
            or re.search(rf"\bpercentile {NUM}", s):
        return "bottom", value(m[1]) / 100
    if m := re.search(rf"\b(?:between|from) {NUM} (?:and|to) {NUM}(?![\w.])", s) or re.search(rf"{NUM} ?< ?(?:x|k|z) ?< ?{NUM}", s):
        return ("between", *sorted((value(m[1]), value(m[2]))))
    if m := re.search(rf"\b(?:exactly|equals?|equal to|getting) {NUM}(?! (?:or|to|and)\b)(?![\w.])", s) or re.search(rf"\b{NUM} (?:heads|tails|successes)\b(?! or)", s):
        if not re.search(r"\b(?:at least|at most|more|less|fewer)\b", s):
            return "exactly", value(m[1])
    if m := re.search(rf"{NUM} (?:\w+ )?or (more|fewer|less|higher|lower|above|below|greater)", s):
        return ("above" if m[2] in ("more", "higher", "above", "greater") else "below"), value(m[1]), False
    if m := re.search(rf"\b(less than|fewer than|below|under|smaller than|at most|no more than|up to|(?:to the )?left of)(?: or equal to)? {NUM}(?![\w.])", s) \
            or re.search(rf"\b(?:x|k|z) ?(<=?|≤) ?{NUM}(?![\w.])", s):
        return "below", value(m[2]), m[1] not in ("at most", "no more than", "up to", "<=", "≤") and "or equal" not in m[0]
    if m := re.search(rf"\b(greater than|more than|above|bigger than|larger than|at least|no less than|no fewer than|(?:to the )?right of)(?: or equal to)? {NUM}(?![\w.])", s) \
            or re.search(rf"\b(?:x|k|z) ?(>=?|≥) ?{NUM}(?![\w.])", s):
        return "above", value(m[2]), m[1] not in ("at least", "no less than", "no fewer than", ">=", "≥") and "or equal" not in m[0]
    return None


# ---- Reading requests -------------------------------------------------------

CHARTS = [
    ("histogram", r"\bhistograms?\b|\bfrequenc(?:y|ies)(?: (?:tables?|distributions?|charts?|graphs?|diagrams?))?\b"),
    ("box", r"\bbox(?:es)?[- ]?(?:and|&|n)?[- ]?(?:whiskers?)?[- ]?(?:plots?|charts?|graphs?|diagrams?|whiskers?)\b|\b(?:inter)?[- ]?quartiles?(?: ranges?)?\b|\biqr\b|\b(?:5|five)[- ]number summar(?:y|ies)\b|\boutliers?\b"),
    ("pie", r"\bpie(?: ?(?:charts?|graphs?|diagrams?))?\b"),
    ("line", r"\b(?:line|time)[- ](?:graphs?|charts?|plots?|series)\b"),
    ("bars", r"\b(?:bar|column)[- ]?(?:graphs?|charts?|plots?|diagrams?)\b"),
    ("spread", r"\b(?:standard )?deviations?\b|\bvariances?\b|\bstd\.?(?: ?dev)?\b|\bspread (?:of|out|in|between)\b|\b(?:the|show) spread\b|\bspread\b(?=\s*$)"),
    ("dots", r"\b(?:dot|line) ?plots?\b|\b(?:means?|medians?|modes?|averages?)\b|\bcentral tendency\b|\brange of (?=.*\d.*\d)"),
    ("", r"\bstatistics\b|\bdata ?(?:sets?)?\b|\b(?:charts?|averages)\b"),
]
NOT_STATS = r"\b(?:taylor|maclaurin|fourier|riemann|integrals?|integrat\w+|derivatives?|differentiat\w+|tangents?|secants?|slopes?|(?<!central )(?<!upper )(?<!lower )limits?)\b(?! of best)|\bmean value\b|\bi mean\b|\baverage (?:rate|value|slope|speed)\b|\bvectors?\b|\bmatri|\beigen"
ABOUT = [
    ("bayes", {}, r"\bbayes\w*\b|\bfalse (?:positives?|negatives?)\b|\bconditional probabilit\w+\b|\b(?:medical|disease|drug) tests?\b|\bbase rates?\b"),
    ("sampling", {"about": "means"}, r"\bcentral limit\b|\bclt\b|\bsampling distributions?\b|\bsample means?\b|\bstandard error\b|\bsample averages?\b"),
    ("sampling", {"about": "intervals"}, r"\bconfidence (?:intervals?|levels?)\b|\bmargins? of error\b"),
    ("test", {}, r"\b(?:hypothes[ie]s|significance|z|t|statistical|1[- ]tailed|2[- ]tailed) ?-?tests?(?:ing)?\b|\bp[- ]?values?\b|\bnull hypothesis\b|\bstatistical(?:ly)? significan\w+\b|"
                 r"\b(?:statistical power|power of (?:a|the) test|type (?:1|2|i|ii) errors?|critical (?:regions?|values?)|rejection regions?)\b"),
    ("sampling", {"about": "dice"}, r"\b(?:sums? of |roll(?:ing|s)? |throw(?:ing|s)? )?(?:(?:a|\d+|some|the) )?(?:dice|die)\b(?: rolls?)?|\b(?:chances?|probability|odds) of (?:rolling|throwing)\b"),
    ("sampling", {"about": "flips"}, r"\blaws? of (?:large numbers|averages)\b|\b(?:coins?|flip(?:s|ping)?|toss(?:es|ing)?|expected values?|heads)\b"),
    ("scatter", {}, r"\bscatter ?-?(?:plots?|graphs?|charts?|diagrams?)?\b|\bcorrelat\w+\b|\bregressions?\b|\b(?:line|curve) of (?:best )?fit\b|\bbest[- ]fit(?:ting)?(?: lines?)?\b|"
                    r"\bleast squares\b|\bresiduals?\b|\btrend ?lines?\b|\br ?(?:\^ ?2|squared)\b"),
]
_CHOICES = r"\b(?:distances?|squares?|band)\b"


MISSING = [(r"\bstem[- ](?:and|&|n)[- ]leaf\b", "I can't draw stem-and-leaf plots. A histogram or dot plot shows the same thing."), (r"\bvenn\b", "I can't draw Venn diagrams yet."),
           (r"\brandom walks?\b", "I can't draw random walks yet. Try the law of large numbers."), (r"\b(?:permutations?|combinations of|factorials?)\b", "I can't show counting yet. Try a binomial distribution.")]


class StatsError(ValueError):
    """Asked for something that isn't here; the message is shown to the user."""


def read_stats(s: str, find_function: Callable) -> tuple[str, dict] | None:
    """(kind, params) for a request about statistics; None for anything else.

    `find_function` reads the function of x in a sentence, if there is one.
    """
    s = s.replace("*", " times ") if not re.search(r"\bx\b", s) else s
    s = re.sub(r"\bwhat (?:do|does|is)\b(.*)\bmean\b(?=\s*$)", r" \1 ", s)
    if re.search(NOT_STATS, s):
        return None
    for pattern, message in MISSING:
        if re.search(pattern, s):
            raise StatsError(message)
    for kind, params, pattern in ABOUT:
        if re.search(pattern, s):
            found = _read_about(kind, dict(params), s)
            if found:
                return found
    for name, pattern in NAMED:
        if m := re.search(pattern, s):
            if not name:  # some distribution or other: the one on screen, or an example
                return "distribution", {"cumulative": True} if re.search(r"\b(?:cdf|cumulative)\b", s) else {}
            dist = DISTRIBUTIONS[name]
            rest = re.sub(rf"\bwithin (?:about )?{NUM} [a-z.]+\b(?: deviations?)?|\bmiddle {NUM} ?(?:%|percent)", " , ", f"{s[:m.start()]} , {s[m.end():]}")
            settings, rest = read_settings(rest, dist.settings)
            if "z" in m[0] and "score" in m[0] and (z := re.search(NUM, rest)) and not read_part(rest):
                return "distribution", {"name": name, "part": ("below", value(z[1]), True)}
            if name == "uniform" and not settings and (ends := re.search(rf"\b(?:from|between) {NUM} (?:to|and) {NUM}", rest)):
                settings, rest = {"low": value(ends[1]), "high": value(ends[2])}, rest.replace(ends[0], " ")
            params = {"name": name} | ({"settings": settings} if settings else {})
            if (part := read_part(s if re.search(r"\b(?:within|middle)\b", s) else rest)) is not None:
                params["part"] = part
            if re.search(r"\bempirical rule\b|\b68\b.*\b95\b", s):
                params["rule"] = True
            if re.search(r"\b(?:cdf|cumulative)\b", s):
                params["cumulative"] = True
            if name != "normal" and re.search(r"(?<!log)(?<!log[- ])(?<!ln )\b(?:normal|bell)\b", s):
                params["compare"] = True
            return "distribution", params
    for chart, pattern in CHARTS:
        if m := re.search(pattern, s):
            params = _read_data(chart, m, s, find_function)
            if chart == "line" and "function" in params:
                return None  # "a line graph of x^2" is just its graph
            return "data", params
    return None


def _read_about(kind: str, params: dict, s: str) -> tuple[str, dict] | None:
    def count(words):
        m = re.search(rf"\b(\d+) (?:\w+ )?(?:{words})\b", s) or re.search(rf"\b(?:{words}) (?:of|size|=|is)+ ?(\d+)\b", s)
        return int(m[1]) if m else None

    percent = re.search(rf"{NUM} ?(?:%|percent)", s)
    if kind == "test" and re.search(r"\b(?:power|type (?:2|ii))\b", s):
        params["effect"] = 2.5
    if kind == "sampling":
        about = params["about"]
        if about == "flips":
            flips = count(r"coins?|flips?|toss(?:es)?|times")
            heads = read_part(s)
            if flips and (heads or re.search(r"\bcoins\b|\bheads\b", s)) and flips <= 100:
                fair, _ = read_settings(s, {"p": DISTRIBUTIONS["binomial"].settings["p"]})
                fair = {k: v for k, v in fair.items() if 0 <= v <= 1}  # "the probability of 3 heads"
                return "distribution", {"name": "binomial", "settings": {"n": flips} | fair} | ({"part": heads} if heads else {})
            if re.search(r"\bdie\b|\bexpected values?\b", s):
                params["what"] = "die"
            if flips:
                params["trials"] = flips
        elif about == "dice":
            if n := count(r"dice|die"):
                params["dice"] = n
            if n := count(r"times|rolls?|throws?"):
                params["trials"] = n
            if m := re.search(r"\b(?:roll(?:ing)?|get(?:ting)?|throw(?:ing)?|sum of|total of|a|an) (?:a |an )?(?:sum of |total of )?(\d+)\b(?! ?(?:dice|die|times|rolls))", s):
                if re.search(r"\b(?:probability|chances?|odds|likely|sum|total)\b", s):
                    params["total"] = int(m[1])
        elif about == "means":
            if m := re.search(r"\b(?:samples? (?:of |size )+(?:size )?|n ?= ?)(\d+)\b", s):
                params["n"] = int(m[1])
            for name, words in (("skewed", r"skew\w*|exponential"), ("uniform", r"uniform|flat"), ("humps", r"bimodal|2 (?:humps?|peaks?)|humps?"), ("dice", r"dice|die")):
                if re.search(rf"\b(?:{words})\b", s):
                    params["what"] = name
        elif about == "intervals":
            if percent:
                params["level"] = value(percent[1])
            if m := re.search(r"\b(?:samples? (?:of |size )+(?:size )?|n ?= ?)(\d+)\b", s):
                params["n"] = int(m[1])
    elif kind == "test":
        if m := re.search(rf"\b(?:z|t|statistic|score)(?:[- ]?(?:score|value|statistic))?{_is}{NUM}(?![\w.%])", s):
            params["z"] = value(m[1])
        if m := re.search(rf"\b(?:alpha|significance(?: level)?|level){_is}{NUM}( ?%| percent)?", s) or re.search(rf"{NUM}( ?%| percent) (?:significance|level)", s):
            params["alpha"] = value(m[1]) / (100 if m[2] else 1)
        if m := re.search(r"\b(left|right|lower|upper|2|1)[- ](?:tail|side)(?:ed)?\b", s):
            params["tails"] = {"left": "left", "lower": "left", "2": "both"}.get(m[1], "right")
    elif kind == "scatter":
        points = [(value(a), value(b)) for a, b in re.findall(rf"\(\s*{NUM}\s*,\s*{NUM}\s*\)", s)]
        if points:
            params["pairs"] = points
        if m := re.search(rf"\b(?:correlat\w+|r)(?: coefficient)?{_is}{NUM}(?![\w.])", s):
            params["r"] = value(m[1])
        elif m := re.search(r"\b(?:(strong|weak|perfect|moderate) )?(positive|negative|-|no|zero|0)\s*(?:linear )?correlation\b|\b(strong|weak|perfect|moderate) (?:linear )?correlation\b", s):
            size = {"strong": 0.9, "weak": 0.3, "perfect": 1.0, "moderate": 0.6}.get(m[1] or m[3], 0.8)
            params["r"] = 0.0 if m[2] in ("no", "zero", "0") else -size if m[2] in ("negative", "-") else size
        if n := count("points?"):
            params["count"] = n
        if re.search(r"\bresiduals?\b", s):
            params["fit"] = "gaps"
        elif re.search(r"\bleast squares\b", s):
            params["fit"] = "squares"
        elif re.search(r"\bcorrelat|\bscatter", s) and not re.search(r"\bfit\b|\bline\b|\bregress", s):
            params["fit"] = "none"
    elif kind == "bayes":
        for key, words in (("prior", r"prior|prevalence|base rate|have it|sick"), ("caught", r"sensitivity|true positives?(?: rate)?|accura\w+|catches"), ("alarm", r"false positives?(?: rate)?|false alarms?")):
            if m := re.search(rf"\b(?:{words}){_is}{NUM}( ?%| percent)?", s) or re.search(rf"{NUM}( ?%| percent) (?:\w+ )?(?:{words})", s):
                params[key] = value(m[1]) / (100 if m[2] or value(m[1]) > 1 else 1)
    return kind, params


# Words that introduce data without being the name of anything in it.
FILL = set("""a an the of for with and or show me us give draw make create plot graph chart data values value numbers number points point set list showing using use where
    that this these those are is was were be at to in on by from between as please can could you i want see let lets now it its bar bars box pie line histogram compare comparing people
    has have had got get in into find calculate compute what whats some my our your sample population variance deviation standard mean median mode average percent each their there times
    do does did sold count counts total like called named label labels labelled spread how about then also just new""".split())


def _read_names(s: str) -> tuple[list[str], list[float]] | None:
    """ "apples 5, oranges 3" or "5 apples and 3 oranges"."""
    pieces = re.findall(rf"{NUM}(?![\w.])|([a-z][a-z'&-]*)", s)
    words, items, first = [], [], None
    for number, word in pieces:
        if word:
            words.append(word)
        else:
            items.append((words, value(number)))
            words = []
    names_first = [" ".join(_name(w)) for w, _ in items]
    after = [items[i + 1][0] if i + 1 < len(items) else words for i in range(len(items))]
    names_after = [" ".join(_name(w, True)) for w in after]
    first = names_first if all(names_first) else names_after if all(names_after) else None
    if not first or len(items) < 2:
        return None
    return [n.capitalize() for n in first], [v for _, v in items]


def _name(words: list[str], after=False) -> list[str]:
    if words and len(words[-1]) == 1 and not after:
        return [words[-1]]  # grades: "a 3, b 5"
    words = [w for w in words if w not in FILL]
    return words[:2] if after else words[-2:]


def _read_data(chart: str, m, s: str, find_function) -> dict:
    params: dict = {"chart": chart} if chart else {}
    if chart == "spread":
        if re.search(r"\bsample\b", s):
            params["sample"] = True
        if re.search(r"\bvariances?\b|\bsquares\b", s):
            params["view"] = "squares"
    # "between x^n points", "for x^2": the n is there to be played with
    rest = f"{s[:m.start()]} , {s[m.end():]}"
    for _, pattern in CHARTS:
        rest = re.sub(pattern, " , ", rest)
    rest = re.sub(r"\bx ?\^ ?n(?:th)?\b", "x^2", rest)
    if bins := re.search(r"(?<![\w.^])(?:with |using |into |in )?(?<![\w.^])(\d+) (?:bins?|bars?|classes|buckets?|groups?|intervals?)\b", rest):
        params["bins" if chart == "histogram" else "count"] = int(bins[1])
        rest = rest.replace(bins[0], " , ")
    if re.search(r"(?<![a-z])x(?![a-z])|\b(?:sin|cos|sqrt|ln|e\^|squares|cubes)\b", rest):
        if over := re.search(rf"\b(?:for |with |where |at )?(?:x ?(?:=|is|in|goes|going|runs|running)? ?)?(?:from|between|=) ?{NUM} ?(?:to|and|through|up to|-) ?{NUM}(?![\w.])", rest):
            params["over"] = tuple(sorted((value(over[1]), value(over[2]))))
            rest = rest.replace(over[0], " , ")
        if many := re.search(r"(?<![\w.^])(?:at |with |using |the |first )*(?<![\w.^])(\d+) (?:\w+ )?(?:points?|values?|numbers?|samples?)\b", rest):
            params["count"] = int(many[1])
            rest = rest.replace(many[0], " , ")
        if first := re.search(r"\bfirst (\d+)\b", rest):
            params["count"] = int(first[1])
            rest = rest.replace(first[0], " ")
        rest = re.sub(r"\b(?:points?|values?|numbers?|data)\b", " ", rest)
        rest = re.sub(r"\bsquares\b", "x^2", re.sub(r"\bcubes\b", "x^3", rest))
        function = find_function(rest, True)
        if function is not None and function.free_symbols:
            params["function"] = function
            params.pop("bins" if chart != "histogram" else "", None)
            return params
    rest = re.sub(r"(?<=\d),(?=\d{3}\b)", "", rest) if not re.search(r"\d,\d+,", rest) else rest
    if named := _read_names(rest):
        params["names"], params["values"] = named
        params.pop("count", None)
        return params
    numbers = [value(v) for v in re.findall(NUM, rest)]
    if len(numbers) >= 2:
        params["values"] = numbers
        params.pop("count", None)
    return params
