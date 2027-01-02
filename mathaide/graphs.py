"""Reading requests for graphs of more than one function of x.

Several curves together, piecewise functions, parametric and polar curves, curves
and regions given by equations, surfaces, contour maps, curves in space, vector and
slope fields, the complex plane, number lines, Venn diagrams and fractals.

No drawing here; see visuals/curves.py, relations.py, fields.py, surfaces.py and planes.py.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np
import sympy as sp

from mathaide.analysis import x

y, z, t, u, v = sp.symbols("y z t u v", real=True)
theta = sp.Symbol("theta", real=True)
w = sp.Symbol("z")  # a complex number, unlike the height z
PI = sp.pi

XY, SPACE = {"x": x, "y": y}, {"x": x, "y": y, "z": z}
COMPLEX = {"z": w, "i": sp.I, "conj": sp.conjugate, "conjugate": sp.conjugate}
MOST_CURVES = 8


class GraphError(ValueError):
    """What was asked for can't be drawn; the message is shown to the user."""


class Many:
    """A real function of several variables, evaluated on whole arrays; nan where it's undefined."""

    def __init__(self, expr, *symbols):
        self.expr, self.symbols = sp.sympify(expr), symbols
        self._run = sp.lambdify(symbols, self.expr, modules=["scipy", "numpy"])

    def __call__(self, *values) -> np.ndarray:
        values = [np.asarray(value, float) for value in values]
        with np.errstate(all="ignore"):
            out = np.asarray(self._run(*values))
        if np.iscomplexobj(out):
            out = np.where(np.abs(out.imag) < 1e-9, out.real, np.nan)
        out = np.broadcast_to(out.astype(float), np.broadcast_shapes(*(value.shape for value in values)))
        return np.where(np.isfinite(out), out, np.nan)

    def slope(self, symbol) -> "Many":
        return Many(sp.diff(self.expr, symbol), *self.symbols)


def latex(expr) -> str:
    """LaTeX that mathtext can typeset."""
    if isinstance(expr, sp.Piecewise):
        return r",\ \ ".join(latex(e) + (r"\ \mathrm{otherwise}" if c == True else rf"\ (\,{latex(c)}\,)") for e, c in expr.args)  # noqa: E712
    if isinstance(expr, sp.And):
        return latex(expr.args[0]) + r"\ \mathrm{and}\ " + latex(expr.args[1])
    out = sp.latex(expr, ln_notation=True)
    return re.sub(r"\\left\(([^\\]*?)\s*\\right\)", r"(\1)", out)


# ---- Things with names ------------------------------------------------------

_t = t
TURN = (0, 2 * PI)
CURVES = [  # words, title, (x, y), range of t
    (r"lissajous", "Lissajous curve", (3 * sp.sin(3 * t), 2 * sp.sin(2 * t)), TURN),
    (r"cycloid(?! \w*oid)", "Cycloid", (t - sp.sin(t), 1 - sp.cos(t)), (0, 4 * PI)),
    (r"epicycloid", "Epicycloid", (4 * sp.cos(t) - sp.cos(4 * t), 4 * sp.sin(t) - sp.sin(4 * t)), TURN),
    (r"astroid|hypocycloid", "Astroid", (3 * sp.cos(t) ** 3, 3 * sp.sin(t) ** 3), TURN),
    (r"deltoid", "Deltoid", (2 * sp.cos(t) + sp.cos(2 * t), 2 * sp.sin(t) - sp.sin(2 * t)), TURN),
    (r"spirograph|hypotrochoid", "Spirograph", (2 * sp.cos(t) + sp.Rational(5, 4) * sp.cos(2 * t / 3), 2 * sp.sin(t) - sp.Rational(5, 4) * sp.sin(2 * t / 3)), (0, 6 * PI)),
    (r"butterfly", "Butterfly curve", (sp.sin(t) * (sp.exp(sp.cos(t)) - 2 * sp.cos(4 * t) - sp.sin(t / 12) ** 5),
                                       sp.cos(t) * (sp.exp(sp.cos(t)) - 2 * sp.cos(4 * t) - sp.sin(t / 12) ** 5)), (0, 12 * PI)),
    (r"heart(?: shaped?)?", "Heart curve", (3 * sp.sin(t) ** 3, (13 * sp.cos(t) - 5 * sp.cos(2 * t) - 2 * sp.cos(3 * t) - sp.cos(4 * t)) / 5), TURN),
]
POLAR = [  # words, title, r, range of theta or None to work it out
    (r"cardioid", "Cardioid", 2 - 2 * sp.cos(theta), None), (r"limacon|limaçon", "Limaçon", 1 + 2 * sp.cos(theta), None),
    (r"lemniscate|figure (?:8|eight)|infinity (?:curve|symbol)", "Lemniscate", 3 * sp.sqrt(sp.cos(2 * theta)), None),
    (r"(?:logarithmic|golden|equiangular) spiral", "Logarithmic spiral", sp.exp(theta / 6) / 4, (-2 * PI, 6 * PI)),
    (r"(?:fermat s?|parabolic) ?spiral", "Fermat's spiral", sp.sqrt(theta), (0, 6 * PI)), (r"hyperbolic spiral", "Hyperbolic spiral", 4 / theta, (PI / 4, 8 * PI)),
    (r"(?:archimede\w* )?spiral(?: of archimedes)?", "Archimedean spiral", theta / 4, (0, 6 * PI)),
]
SPACE_CURVES = [
    (r"(?:conical|cone) (?:helix|spiral)", "Conical spiral", (t * sp.cos(4 * t) / 2, t * sp.sin(4 * t) / 2, t - 2), (0, 4)),
    (r"helix|corkscrew|coil|3d spiral|spring", "Helix", (2 * sp.cos(t), 2 * sp.sin(t), t / 5), (-4 * PI, 4 * PI)),
    (r"trefoil(?: knot)?|knot", "Trefoil knot", (sp.sin(t) + 2 * sp.sin(2 * t), sp.cos(t) - 2 * sp.cos(2 * t), -sp.sin(3 * t)), TURN),
    (r"twisted cubic", "Twisted cubic", (t, t**2, t**3), (sp.Rational(-3, 2), sp.Rational(3, 2))),
    (r"(?:toroidal|torus) (?:spiral|helix|coil|curve)", "Toroidal spiral", ((2 + sp.cos(12 * t) / 2) * sp.cos(t), (2 + sp.cos(12 * t) / 2) * sp.sin(t), sp.sin(12 * t) / 2), TURN),
    (r"viviani\w*(?: s)?(?: curve)?", "Viviani's curve", (1 + sp.cos(t), sp.sin(t), 2 * sp.sin(t / 2)), (0, 4 * PI)),
]
HEIGHTS = [
    (r"monkey saddle", "Monkey saddle", (x**3 - 3 * x * y**2) / 9), (r"saddle|hyperbolic paraboloid", "Saddle", (x**2 - y**2) / 4),
    (r"(?:elliptic )?paraboloid|bowl", "Paraboloid", (x**2 + y**2) / 4), (r"ripples?|sombrero|mexican hat", "Ripples", 2 * sp.cos(2 * sp.sqrt(x**2 + y**2)) / (1 + sp.sqrt(x**2 + y**2))),
    (r"(?:gaussian|bell) (?:surface|hump|bump|hill)|hill|bump", "Hill", 3 * sp.exp(-(x**2 + y**2) / 2)), (r"egg ?(?:box|carton|crate)", "Egg box", sp.sin(2 * x) * sp.cos(2 * y) / 2),
]
SHEETS = [  # surfaces no single height describes: words, title, (x, y, z), range of u, range of v
    (r"m(?:ö|o|oe)bius(?: strip| band| loop)?", "Möbius strip", ((2 + v * sp.cos(u / 2)) * sp.cos(u), (2 + v * sp.cos(u / 2)) * sp.sin(u), v * sp.sin(u / 2)), TURN, (-0.8, 0.8)),
    (r"helicoid|spiral (?:staircase|ramp)", "Helicoid", (v * sp.cos(u), v * sp.sin(u), u / 3), (-2 * PI, 2 * PI), (-2, 2)),
    (r"catenoid", "Catenoid", (sp.cosh(v) * sp.cos(u), sp.cosh(v) * sp.sin(u), v), TURN, (-1.6, 1.6)),
    (r"hyperboloid", "Hyperboloid", (sp.cosh(v) * sp.cos(u), sp.cosh(v) * sp.sin(u), 1.3 * sp.sinh(v)), TURN, (-1.3, 1.3)),
    (r"ellipsoid", "Ellipsoid", (3 * sp.cos(u) * sp.sin(v), 2 * sp.sin(u) * sp.sin(v), 1.4 * sp.cos(v)), TURN, (0, PI)),
    (r"klein(?: bottle)?", "Klein bottle", ((2 + sp.cos(u / 2) * sp.sin(v) - sp.sin(u / 2) * sp.sin(2 * v)) * sp.cos(u), (2 + sp.cos(u / 2) * sp.sin(v) - sp.sin(u / 2) * sp.sin(2 * v)) * sp.sin(u),
                                            sp.sin(u / 2) * sp.sin(v) + sp.cos(u / 2) * sp.sin(2 * v)), TURN, TURN),
    (r"sea ?shell|snail", "Seashell", (sp.exp(u / 8) * (1 + sp.cos(v)) * sp.cos(u) / 6, sp.exp(u / 8) * (1 + sp.cos(v)) * sp.sin(u) / 6, 2 - sp.exp(u / 8) * (1.6 + sp.sin(v)) / 4), (0, 6 * PI), TURN),
]
RELATIONS = [
    (r"folium(?: of descartes)?", "Folium of Descartes", (x**3 + y**3 - 3 * x * y, "=", 0.0)), (r"elliptic curves?", "Elliptic curve", (y**2 - x**3 + 2 * x, "=", 1.0)),
    (r"squircle|super ?ellipse", "Squircle", (x**4 + y**4, "=", 16.0)), (r"conics?(?: sections?)?", "Conic section", (x**2 / 4 + y**2, "=", 4.0)),
    (r"cassini ovals?", "Cassini oval", ((x**2 + y**2) ** 2 - 8 * (x**2 - y**2), "=", 4.0)),
]
FIELDS = [
    (r"rotation\w*|rotating|swirl\w*|whirlpool|vortex|circular", "Rotation", (-y, x)), (r"sources?|outward|diverging|expanding", "Source", (x, y)), (r"sinks?|inward|converging", "Sink", (-x, -y)),
    (r"saddle", "Saddle", (x, -y)), (r"spiral\w*", "Spiral", (-y - x / 3, x - y / 3)), (r"shear\w*", "Shear", (y, sp.Integer(0))),
    (r"dipole|magnet\w*", "Dipole", (3 * x * y / (x**2 + y**2 + 0.1) ** 2, (2 * y**2 - x**2) / (x**2 + y**2 + 0.1) ** 2)),
    (r"damped pendulum", "Damped pendulum", (y, -sp.sin(x) - y / 4)), (r"pendulum", "Pendulum", (y, -sp.sin(x))),
    (r"predator\w*|lotka\w*(?: ?-?volterra)?", "Predators and prey", (x * (1 - y / 2), y * (x / 2 - 1))), (r"van der pol(?: oscillator)?", "Van der Pol oscillator", (y, (1 - x**2) * y - x)),
    (r"waves?|changing|time[- ]varying|moving", "A field that changes with time", (sp.sin(y + t), sp.cos(x + t))),
]
SLOPES = [(r"logistic(?: growth| equation)?", y * (1 - y / 3)), (r"exponential (?:growth|equation)|growth", y / 2), (r"(?:exponential )?decay|cooling", -y / 2)]


# ---- Pieces of maths in a sentence ------------------------------------------

FUNCTION_NAMES = r"arcsin|arccos|arctan|asin|acos|atan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|exp|ln|sqrt|abs"
SPARE = re.compile(
    r"\b(?:please|can|could|would|you|i|we|want|like|need|to see|see|me|us|show|give|make|draw|plot|graph|sketch|display|create|visuali[sz]e|let'?s?|look at|now|then|just|also|the|an?|of|for|its?|this|that|"
    r"curves?|functions?|graphs?|plots?|equations?|relations?|called|given by|defined by|described by|where|with|in|on|as|is|by|what|does|do|look like|looks like|together|both|picture|diagram|example|another|new|"
    r"different|some|same|axes|plane|solutions?|solve|set)\b", re.I)
Y = r"(?<![a-z])y(?![a-z])"
NUM = r"(-?\s*(?:(?:\d+\.?\d*|\.\d+)\s*(?:pi|e\b)?|pi|e\b)(?:\s*/\s*\d+)?)"


class Reader:
    """One request, and the ways of finding maths in it."""

    def __init__(self, s: str, expression: Callable, function: Callable):
        self.s, self.expression, self.function = s, expression, function

    def maths(self, text: str, letters: dict):
        """What some text says as maths in these letters, or None if there's anything else in it."""
        text = re.sub(r"\|([^|]+)\|", r"abs(\1)", text)
        spare = SPARE if "i" not in letters else re.compile(SPARE.pattern.replace("|i|", "|"), re.I)
        text = re.sub(r"\s+", " ", spare.sub(" ", text)).strip(" ,;:.")
        if not text or not re.search(r"[a-z\d]", text):
            return None
        try:
            return self.expression(text, letters)
        except ValueError:
            return None

    def named(self, table):
        return next((row for row in table if re.search(rf"\b(?:{row[0]})\b", self.s)), None)

    def value(self, text: str) -> float:
        found = self.maths(text, {})
        if found is None:
            raise GraphError("I couldn't read that number.")
        return float(found)

    def take_span(self, letters=r"t|theta|x|u"):
        """ "from 0 to 2 pi", "for 0 < t < 4", "over 3 turns"."""
        turns = re.search(r"\b(?:for|over|with) (\d+) (?:full )?(?:turns?|revolutions?|loops?)\b", self.s)
        m = turns or re.search(rf"\b(?:for |with |where |as |over |and )*(?:(?:{letters})\b ?(?:goes|going|runs|running|ranges|ranging|=|in|is)? ?)?(?:from|between) {NUM} ?(?:to|and) {NUM}(?= |,|$)", self.s) \
            or re.search(rf"\b(?:for |with |where )?{NUM} ?<=? ?(?:{letters}) ?<=? ?{NUM}(?= |,|$)", self.s)
        if not m:
            return None
        self.s = f"{self.s[:m.start()]} , {self.s[m.end():]}"
        a, b = (0.0, 2 * np.pi * int(m[1])) if turns else (self.value(m[1]), self.value(m[2]))
        if a == b:
            raise GraphError("That range has no width.")
        return min(a, b), max(a, b)

    def tuples(self) -> list[list[str]]:
        """Every "(a, b)" with commas of its own, as its parts."""
        found, stack = [], []
        for i, c in enumerate(self.s):
            if c in "([<":
                stack.append((i, []))
            elif c == "," and stack:
                stack[-1][1].append(i)
            elif c in ")]>" and stack:
                start, commas = stack.pop()
                if commas:
                    ends = [start, *commas, i]
                    found.append([self.s[a + 1:b].strip() for a, b in zip(ends, ends[1:])])
        return found

    def after_equals(self, *names: str) -> list[str] | None:
        """The right-hand sides of "x = ..., y = ..."."""
        at = [re.search(rf"(?<![a-z]){name}(?: ?\( ?\w ?\))? ?= ?", self.s) for name in names]
        if not all(at) or any(a.start() > b.start() for a, b in zip(at, at[1:])):
            return None
        ends = [*(m.start() for m in at[1:]), len(self.s)]
        return [re.sub(r"[\s,;]*(?:\band\b)?[\s,;]*$", "", self.s[m.end():end]) for m, end in zip(at, ends)]

    def parts(self, count: int, letters: dict, *names: str):
        """`count` expressions given as "(a, b)" or "x = a, y = b"."""
        rows = [row for row in self.tuples() if len(row) == count]
        if sides := self.after_equals(*names):
            rows.append(sides)
        for row in rows:
            read = [self.maths(one, letters) for one in row]
            if all(one is not None for one in read):
                return tuple(read)
        return None


COMPARE = [(r"(?:is )?(?:greater|more|bigger|larger) than or (?:equal|equals)(?: to)?|(?:is )?at least|≥|=>", ">="), (r"(?:is )?(?:less|smaller|fewer) than or (?:equal|equals)(?: to)?|(?:is )?at most|≤|=<", "<="),
           (r"(?:is )?(?:greater|more|bigger|larger) than|(?:is )?above", ">"), (r"(?:is )?(?:less|smaller) than|(?:is )?below", "<")]
OPS = {"<": sp.Lt, "<=": sp.Le, ">": sp.Gt, ">=": sp.Ge}


def in_symbols(s: str) -> str:
    for words, sign in COMPARE:
        s = re.sub(rf"\s*(?<![a-z])(?:{words})(?![a-z])\s*", f" {sign} ", s)
    s = re.sub(r"\bf of z\b", "f(z)", s)
    return re.sub(r"\bequals?(?: to)?\b", "=", s)


def comparisons(r: Reader, text: str, letters: dict) -> list[tuple] | None:
    """ "0 < x <= 2" as [(left - right, sign), ...]; None if it isn't one."""
    bits = re.split(r"\s*(<=|>=|<|>)\s*", text)
    if len(bits) < 3:
        return None
    sides = [r.maths(side, letters) for side in bits[0::2]]
    if any(side is None for side in sides):
        return None
    return [(a, op, b) for a, op, b in zip(sides, bits[1::2], sides[1:])]


# ---- Each kind of graph -----------------------------------------------------

def read_fractal(r: Reader):
    if not re.search(r"\b(?:mandelbrot|julia|fractals?)\b|\bnewton s? ?(?:fractal|basins?)", r.s):
        return None
    which = "julia" if "julia" in r.s else "newton" if "newton" in r.s else "mandelbrot"
    params: dict = {"fractal": which}
    if which == "julia":
        value = r.maths(re.sub(r"\b(?:julia|set|sets|fractals?|c)\b|=", " ", r.s), COMPLEX)
        if value is not None and not value.free_symbols:
            params["c"] = complex(value)
    if which == "newton":
        poly = r.maths(re.sub(r"\bnewton(?:'? ?s)?\b|\b(?:fractals?|basins?|roots?|of|for|with)\b|\bf ?\( ?z ?\) ?=|= ?0\b", " ", r.s), COMPLEX | {"x": w})
        if poly is not None and poly.free_symbols:
            if not poly.is_polynomial(w) or not 2 <= sp.degree(poly, w) <= 5:
                raise GraphError("Newton's fractal needs a polynomial of degree 2 to 5, such as z^3 - 1.")
            params["roots"] = [complex(root) for root in np.roots([complex(c) for c in sp.Poly(poly, w).all_coeffs()])]
        elif poly is None and re.search(r"\b(?:of|for) .*(?<![a-z])[xz](?![a-z])", r.s):
            raise GraphError("Newton's fractal needs a polynomial, such as z^3 - 1.")
        elif m := re.search(r"\b([2-5]) roots\b", r.s):
            params["roots"] = [complex(np.exp(2j * np.pi * k / int(m[1]))) for k in range(int(m[1]))]
    return "fractal", params


SET_WORDS = r"\bvenn\b|\b\d+ sets\b|[∪∩]|\bunion\b(?= of| [a-e]\b|\W*$)|^\W*(?:show |shade |draw )?[a-e] (?:-|and not|and|or|without) [a-e]\W*$|\bintersect(?:ion|s)?\b|\bsymmetric difference\b|\bcomplement\b|\bset difference\b|\bdisjoint\b"
OPERATIONS = [
    (r"neither\b.*|outside (?:both|all|everything|the circles)|nothing", "neither"), (r"(?:exactly|just|only) 1(?: of them| set)?|1 but not both|either.* but not both|symmetric difference|exclusive or|xor|not both", "one"),
    (r"(?:exactly|just|only) 2(?: of them| sets)?", "two"), (r"(?:exactly|just|only) 3(?: of them| sets)?", "three"), (r"(?:exactly|just|only) 4(?: of them| sets)?", "four"),
    (r"in all [2-5]|all [2-5](?: sets| circles)?|everything in common", "all"),
    (r"union|either|everything|at least 1", "any"), (r"intersections?|overlap|both|in common|middle", "all"),
]


def read_venn(r: Reader):
    if not re.search(SET_WORDS, r.s) or re.search(r"\bx\b|\bplanes?\b|\blines?\b", r.s):
        return None
    params: dict = {}
    s = re.sub(r"\b(?:venn )?diagrams?\b|\bvenn\b", " , ", r.s)
    if m := re.search(r"\b(\d+)[- ](?:sets?|circles?|way)\b", s):
        if not 2 <= int(m[1]) <= 5:
            raise GraphError("I can draw Venn diagrams of 2 to 5 sets.")
        params["sets"] = list("ABCDE"[:int(m[1])])
        s = s.replace(m[0], " ")
    s = s.replace("∪", " union ").replace("∩", " intersect ")
    letters = re.findall(r"(?<![a-z'])([a-e])(?![a-z'])", re.sub(r"\ba (?=(?:venn|diagram|union|set)\b)", " ", s) if not re.search(r"\b[b-e]\b", s) else s)
    if "venn" in r.s and not re.search(SET_WORDS.replace(r"\bvenn\b|", "") + r"|\bnot\b|\bonly\b|\bboth\b|\bneither\b|\bminus\b", s) and (m := re.search(r"\b(?:of|for|with|between|comparing|showing|about|sets?|,)\s+((?!,)[a-z][\w' ]*?(?:,| and | vs | versus ).+)", s)):
        names = [re.sub(r"^(?:the|a|an|sets?|circles?|labell?ed) ", "", n.strip()) for n in re.split(r",\s*(?:and )?|\band\b|\bvs\b|\bversus\b", m[1]) if n.strip()]
        if len(names) > 5:
            raise GraphError("I can draw Venn diagrams of 2 to 5 sets.")
        if len(names) >= 2 and (not set(names) <= set("abcde") or names == list("abcde"[:len(names)])):
            params["sets"] = [n[:1].upper() + n[1:] for n in names]
            return "venn", params
    if len(set(letters)) >= 2 or set(letters) & set("cde") or (letters and re.search(r"\b(?:only|just|not|complement)\b", s)):
        if letters_in(" ".join(letters)) > 2:
            params.setdefault("sets", list("ABCDE"[:letters_in(" ".join(letters))]))
        params["region"] = " ".join(re.findall(r"(?<![a-z'])[a-e](?![a-z'])|\band\b|\bor\b|\bnot\b|\bonly\b|\bjust\b|\bunion\b|\bintersect(?:ion|s|ed)?\b|\bminus\b|(?<!\w)-|\bwithout\b|\bcomplement\b|\bsymmetric difference\b|\bdifference\b|\bneither\b|\bnor\b|\bboth\b|[()]", s))
    else:
        for words, name in OPERATIONS:
            if re.search(rf"\b(?:{words})", s):
                params["region"] = name
                break
    return "venn", params


def letters_in(said: str) -> int:
    """How many sets a phrase needs: 3 for "a and c"."""
    return max(("abcde".index(c) + 1 for c in re.findall(r"(?<![a-z'])[a-e](?![a-z'])", said.lower())), default=0)


def region_of(said: str, count: int) -> Callable:
    """Which parts of the diagram a phrase means, as a test of (in a, in b, in c...)."""
    simple = {"neither": lambda *s: not any(s), "one": lambda *s: sum(s) == 1, "two": lambda *s: sum(s) == 2, "three": lambda *s: sum(s) == 3, "four": lambda *s: sum(s) == 4,
              "all": lambda *s: all(s), "any": lambda *s: any(s)}
    if said in simple:
        return simple[said]
    letters, one = "abcde"[:count], "([a-e])"
    s = re.sub(rf"\b(?:only|just) {one}\b(?! (?:and|or))|\b{one} only\b", lambda m: "( " + " and ".join([m[1] or m[2], *(f"not {c}" for c in letters if c != (m[1] or m[2]))]) + " )", said)
    s = re.sub(rf"\b(?:only|just) ((?:{one},? (?:and )?)+{one})$", lambda m: "( " + " and ".join(c if c in re.findall(r"\b[a-e]\b", m[1]) else f"not {c}" for c in letters) + " )", s)
    s = re.sub(rf"\bneither {one} (?:n?or|and) {one}", r"not ( \1 or \2 )", s)
    s = re.sub(rf"\b(?:union|intersect(?:ion|s|ed)?|symmetric difference|difference)\b(?: of)? {one} (?:and|or) {one}",
               lambda m: f"{m[1]} {'or' if m[0].startswith('union') else 'and' if m[0].startswith('inter') else '^' if m[0].startswith('sym') else 'minus'} {m[2]}", s)
    s = re.sub(r"\bcomplement\b(?: of)? (\( .*? \)|\b[a-e]\b)", r"not \1", s)
    s = re.sub(r"\b([a-e]) complement\b", r"not \1", s)
    s = re.sub(r"\bunion\b", "or", re.sub(r"\bintersect(?:ion|s|ed)?\b", "and", s))
    s = re.sub(r"\bsymmetric difference\b", "^", re.sub(r"\b(?:minus|without|difference)\b|-|(?<=\b[a-e]) not\b", "and not", s))
    s = re.sub(r"\b(?:both|only|just)\b", " ", s).replace("and and", "and")
    if re.sub(r"\b(?:[a-e]|and|or|not)\b|[\^() ]", "", s):
        raise GraphError("I couldn't tell which part of the diagram you mean. Try: a intersect b")
    try:
        code = compile(s.strip(), "<region>", "eval")
        run = lambda *sets: bool(eval(code, {"__builtins__": {}}, dict(zip("abcde", sets))))  # noqa: E731, S307 - only a to e, and, or, not, ^ and brackets
        run(*[True] * count)
    except Exception as problem:
        raise GraphError("I couldn't tell which part of the diagram you mean. Try: a intersect b") from problem
    return run


def read_number_line(r: Reader):
    asked = re.search(r"\bnumber ?lines?\b|\bunit interval\b", r.s)
    if not asked and (re.search(Y + r"|(?<![a-z])z(?![a-z])", r.s) or not re.search(r"[<>]", r.s)):
        return None
    s = re.sub(r"\b(?:real )?number ?lines?\b|\binequalit(?:y|ies)\b|\binterval\b", " ", r.s)
    truth = []
    for clause in re.split(r"\b(or)\b|\b(and)\b(?=.*[<>])", s):
        if clause in ("or", "and"):
            truth.append(clause)
        elif clause and (found := comparisons(r, clause, {"x": x})):
            truth.append(found)
    if truth and isinstance(truth[-1], list) and isinstance(truth[0], list) and len(truth) % 2:
        if any(a.free_symbols | b.free_symbols for part in truth[0::2] for a, _, b in part):
            return "numberline", {"inequality": truth}
    if not asked:
        return None
    if m := re.search(rf"([(\[])\s*{NUM}\s*,\s*{NUM}\s*([)\]])", s) if not re.search(r"\bpoints?\b", s) else None:
        a, b = r.value(m[2]), r.value(m[3])
        if a < b:
            return "numberline", {"inequality": [[(sp.Float(a), "<=" if m[1] == "[" else "<", x), (x, "<=" if m[4] == "]" else "<", sp.Float(b))]]}
    if m := re.search(rf"\bfrom {NUM} to {NUM}(?= |,|$)", s):
        ends = tuple(sorted((r.value(m[1]), r.value(m[2]))))
        rest = [r.value(n) for n in re.findall(NUM, s.replace(m[0], " ")) if re.search(r"\d|pi|e", n)]
        return "numberline", {"view": ends, "points": rest}
    if "unit interval" in asked[0]:
        return "numberline", {"view": (0.0, 1.0), "points": []}
    points = [r.value(n) for n in re.findall(rf"(?<![\w.]){NUM}(?![\w.])", s) if re.search(r"\d|pi|e", n)]
    return "numberline", {"points": points} if points else {}


def read_complex(r: Reader):
    asked = re.search(r"\bcomplex (?:planes?|numbers?|functions?|maps?|mapping|transformations?)\b|\bargand\b|\bconformal\b|\broots of unity\b|\b[wf] ?\( ?z ?\)|(?<![a-z])w ?= ?.*\bz\b", r.s)
    if m := re.search(r"\b(\d+)(?: \w+)? roots of unity\b", r.s):
        n = int(m[1])
        if not 1 <= n <= 24:
            raise GraphError("I can show up to 24 roots of unity.")
        return "complex", {"numbers": [complex(np.round(np.exp(2j * np.pi * k / n), 12)) for k in range(n)], "circle": True}
    s = re.sub(r"\bcomplex\b|\bplanes?\b|\bnumbers?\b|\bmaps?\b|\bmapping\b|\btransformations?\b|\bargand\b|\bconformal\b|\bdiagram\b|\broots? of unity\b|[wf] ?\( ?z ?\) ?=?|(?<![a-z])w ?=", " ", r.s)
    s = re.sub(r"(\d|\)) ?i\b", r"\1*i", s)
    if asked or re.search(r"\d ?i\b|\bi\b.*[+*/^-]|[+-] ?i\b", r.s):
        whole = r.maths(re.sub(r"\bz ?=", " ", s), COMPLEX)
        if whole is not None and whole.has(w):
            return "complex", {"map": whole}
        bits = [r.maths(re.sub(r"\bz ?=", " ", bit), COMPLEX) for bit in re.split(r",|\band\b", s) if bit.strip()]
        numbers = [complex(b) for b in bits if b is not None and not b.free_symbols]
        if numbers and all(b is not None for b in bits if b != "") and (asked or whole is not None or any(n.imag for n in numbers)):
            return "complex", {"numbers": numbers}
    return ("complex", {"circle": True, "numbers": [complex(np.round(np.exp(2j * np.pi * k / 5), 12)) for k in range(5)]} if "unity" in r.s else {}) if asked else None


def read_field(r: Reader):
    slope = re.search(r"\b(?:slope|direction) fields?\b|\bdy ?/ ?d[xt] ?=?|(?<![a-z])y ?' ?=|\bdifferential equations?\b|\bodes?\b", r.s)
    flow = re.search(r"\bvector fields?\b|\bfields?\b|\bstream ?lines?\b|\bflow(?:s|ing)?\b|\bphase (?:portrait|plane)s?\b", r.s)
    gradient = re.search(r"\bgradient(?: vector)?(?: fields?)?\b", r.s)
    if slope:
        rest = re.sub(r"\b(?:slope|direction) fields?\b|\bdy ?/ ?d[xt]\b ?=?|(?<![a-z])y ?' ?=|\bdifferential equations?\b|\bodes?\b|=", " ", r.s)
        params: dict = {}
        if m := re.search(rf"\b(?:through|start(?:s|ing)? (?:at|from)|at|from|passing through)(?: the)?(?: point)? \(? ?{NUM} ?, ?{NUM} ?\)?|\by ?\( ?{NUM} ?\) ?=? ?{NUM}", rest):
            params["start"] = (r.value(m[1] or m[3]), r.value(m[2] or m[4]))
            rest = rest.replace(m[0], " ")
        found = r.maths(rest, XY | ({} if re.search(r"dx", r.s) else {"t": x}))
        if found is not None:
            params["slope"] = found
        elif named := r.named(SLOPES):
            params["slope"] = named[1]
        return "slopes", params
    if gradient and (flow or re.search(Y, r.s)):
        found = r.maths(re.sub(r"\bgradient(?: vector)?(?: fields?)?\b|\bfields?\b|\bz ?=|f ?\( ?x ?, ?y ?\) ?=?", " ", r.s), XY)
        return "field", {"gradient": found} if found is not None else {"of": "gradient"}
    if not flow and not re.search(r"\bpredator|\blotka|\bvan der pol|\bpendulum\b", r.s):
        return None
    three = re.search(r"\b3 ?-?d(?:imensional)?\b", r.s)
    params = {}
    parts = r.parts(3, SPACE, "p", "q", "r") or r.parts(2, XY | {"t": t}, "p", "q") or r.parts(2, XY | {"t": t}, r"dx ?/ ?dt", r"dy ?/ ?dt")
    if parts is None and (m := re.search(r"(?:field|flow|=|,|of) (.+?) ?i(?:[- ]?hat)? ?([+-]) ?(.*?) ?j(?:[- ]?hat)?\b(?: ?([+-]) ?(.*?) ?k(?:[- ]?hat)?\b)?", r.s)):
        letters = SPACE if m[4] else XY | {"t": t}
        sides = [r.maths(m[1], letters), r.maths((m[3] or "1") if m[3].strip() else "1", letters)] + ([r.maths(m[5] or "1", letters)] if m[4] else [])
        if all(side is not None for side in sides):
            parts = tuple(-side if sign == "-" else side for side, sign in zip(sides, ("+", m[2], m[4])))
    if parts:
        params["field"] = parts
    elif three:
        params["field"] = (-y, x, z / 2)
    elif named := r.named(FIELDS):
        params |= {"field": named[2], "name": named[1]}
    elif re.search(r"\btime\b|\bchang(?:es|ing)\b", r.s):
        params |= {"field": (sp.sin(y + t), sp.cos(x + t)), "name": "A field that changes with time"}
    if re.search(r"\bstream ?lines?\b|\bflow", r.s):
        params["show"] = "flow"
    return "field", params


def read_space(r: Reader):
    """Surfaces, contour maps and curves in three dimensions."""
    span = None
    three = re.search(r"\b(?:3 ?-?d|3 ?-?dimension\w*|space)\b", r.s)
    contour = re.search(r"\bcontours?(?: (?:maps?|plots?|lines?|diagrams?|graphs?))?\b|\blevel (?:curves?|sets?|lines?)\b|\btopographic\w*(?: maps?)?\b|\biso(?:lines?|bars?)\b", r.s)
    surface = re.search(r"\bsurfaces?\b(?! area)|\bheight ?maps?\b", r.s)
    curve = re.search(r"\b(?:space curves?|curves? in (?:3 ?-?d|space))\b", r.s) or (three and re.search(r"\bcurves?\b|\bparametric\b|\bspiral\b", r.s) and not surface)
    if re.search(r"\(.*,.*,.*\)|\bz ?= ?", r.s):
        before = r.s
        span = r.take_span("t")
        if parts := r.parts(3, {"t": t}, "x", "y", "z"):
            if any(part.free_symbols for part in parts):
                return "spacecurve", {"path": parts} | ({"span": span} if span else {})
        r.s = before
        if parts := r.parts(3, {"u": u, "v": v}, "x", "y", "z"):
            if any(part.free_symbols for part in parts):
                return "surface", {"sheet": parts}
    if named := r.named(SPACE_CURVES if curve or not surface else []):
        if named[1] != "Trefoil knot" or "knot" in r.s:
            span = span or r.take_span("t")
            return "spacecurve", {"path": named[2], "name": named[1], "span": span or tuple(float(e) for e in named[3])}
    if not contour and (named := r.named(SHEETS)):
        return "surface", {"sheet": named[2], "name": named[1], "ranges": [tuple(float(e) for e in named[3]), tuple(float(e) for e in named[4])]}
    if curve:
        return "spacecurve", {}
    named = r.named(HEIGHTS) if contour or surface or three or re.search(r"\b(?:saddle|paraboloid|sombrero|mexican hat|ripples|egg ?(?:box|carton|crate))\b", r.s) else None
    if named:
        if named[1] == "Paraboloid":  # "with a = 1 and b = 2"
            sizes = {m[1]: sp.Rational(m[2]) for m in re.finditer(r"\b([ab]) ?(?:=|equals?(?: to)?|is|of|as) ?(-?\d*\.?\d+)", r.s)}
            named = (*named[:2], sizes.get("a", sp.Rational(1, 4)) * x**2 + sizes.get("b", sp.Rational(1, 4)) * y**2)
        return "contour" if contour else "surface", {"height": named[2]} | ({} if contour else {"name": named[1]})
    rest = re.sub(r"\bz ?=|\bf ?\( ?x ?, ?y ?\) ?=?|\b3 ?-?d(?:imensional)?\b|\bsurfaces?\b|\bheight ?maps?\b|\blevel (?:curves?|sets?|lines?)\b|\bcontours?(?: (?:maps?|plots?|lines?|diagrams?|graphs?))?\b|\btopographic\w*(?: maps?)?\b|\biso(?:lines?|bars?)\b", " ", r.s)
    told = contour or surface or re.search(r"\bz ?=.*(?<![a-z])[xy](?![a-z])|\bf ?\( ?x ?, ?y ?\)", r.s) or (three and re.search(r"\b(?:graph|plot|function|surface|chart)\b", r.s))
    if not told and re.search(r"[=<>]", rest):
        return None
    height = r.maths(rest, XY)
    if height is not None and (height.has(y) or (told and height.has(x))):
        return "contour" if contour else "surface", {"height": height}
    if not told:
        return None
    if re.search(r"\b[xy]\b", rest) or re.search(r"\b(?:shapes?|vectors?|bar|bars|pie)\b", r.s):
        if re.search(r"\bz ?=|\bf ?\( ?x ?, ?y", r.s):
            raise GraphError("I couldn't read that as a function of x and y.")
        return None if not contour and not surface else ("contour" if contour else "surface", {})
    return "contour" if contour else "surface", {}


def read_flat(r: Reader):
    """Parametric and polar curves."""
    polar = re.search(r"\bpolar\b|\bpetals?\b|(?<![a-z])r(?: ?\( ?theta ?\))? ?(?:\^ ?2 ?)?= ?(?:.*theta|[^,]*(?<![a-z])[tx](?![a-z]))", r.s)
    if m := re.search(r"\brose\b|\bpetals?\b", r.s):
        found = re.search(r"\b(\d+)[- ]?(?:petals?|petall?ed|leaf|leaved)", r.s)
        petals = int(found[1]) if found else 5
        if not 1 <= petals <= 24:
            raise GraphError("I can draw a rose with up to 24 petals.")
        k = petals if petals % 2 else petals // 2 if petals % 4 == 0 else None
        shape = 3 * sp.cos(k * theta) if k else 3 * sp.Abs(sp.cos(sp.Rational(petals, 2) * theta))
        return "polar", {"radius": shape, "name": f"Rose with {petals} petal{'s' * (petals != 1)}"}
    if named := r.named(POLAR):
        span = r.take_span()
        return "polar", {"radius": named[2], "name": named[1]} | ({"span": span} if span else {"span": tuple(float(e) for e in named[3])} if named[3] else {})
    if polar:
        span = r.take_span()
        m = re.search(r"(?<![a-z])r(?: ?\( ?theta ?\))? ?(\^ ?2)? ?= ?(.*)", r.s)
        radius = r.maths(re.sub(r"\bpolar\b|\bcoordinates?\b", " ", m[2] if m else r.s), {"theta": theta, "t": theta, "x": theta})
        if radius is not None:
            return "polar", {"radius": sp.sqrt(radius) if m and m[1] else radius} | ({"span": span} if span else {})
        return "polar", {}
    asked = re.search(r"\bparametric\b|\bparameteri[sz]\w+\b", r.s)
    found = r.named(CURVES)
    if found and (found[1] not in ("Heart curve", "Butterfly curve") or re.search(r"\b(?:curve|parametric|graph|equation|plot|shape|function|heart)\b", r.s)):
        span = r.take_span()
        return "parametric", {"path": found[2], "name": found[1], "span": span or tuple(float(e) for e in found[3])}
    if asked or re.search(r"(?<![a-z])t(?![a-z])", r.s):
        span = r.take_span("t")
        parts = r.parts(2, {"t": t}, "x", "y")
        if parts and any(part.free_symbols for part in parts):
            return "parametric", {"path": parts} | ({"span": span} if span else {})
        if asked:
            return "parametric", {}
    return None


def read_relation(r: Reader):
    """Curves and regions given by equations and inequalities in x and y."""
    if named := r.named(RELATIONS):
        if not re.search(Y, r.s):
            return "implicit", {"relations": [named[2]], "name": named[1]}
    asked = re.search(r"\bimplicit\b", r.s)
    s = re.sub(r"\bimplicit(?:ly)?\b|\b(?:circle|ellipse|hyperbola|parabola|line|region|shade|system|area|inequalit(?:y|ies)|vertical|satisfying|points?)\b", " ", r.s)
    if re.search(r"[<>]", s) and re.search(Y, s):
        found = []
        for clause in re.split(r",|\band\b", s):
            if clause.strip(" ,"):
                rows = comparisons(r, clause, XY)
                if rows is None:
                    return None
                found += [(a - b, op, 0.0) for a, op, b in rows]
        return "implicit", {"relations": found} if found else None
    found = []
    if "=" in s and re.search(Y + r"|^\W*(?:\w+ )*x ?= ?-?[\d.]+\W*$", s):
        for clause in re.split(r",|\band\b", s):
            sides = clause.split("=")
            if len(sides) != 2:
                return None
            a, b = (r.maths(side, XY) for side in sides)
            if a is None or b is None or not (a - b).free_symbols:
                return None
            if (a == y and not b.has(y)) or (b == y and not a.has(y)):
                if not found and len(re.split(r",|\band\b", s)) == 1:
                    return None  # an ordinary function of x
            if a == x and not b.free_symbols and not re.search(r"\b(?:plot|graph|draw|show|sketch|line)\b", r.s):
                return None
            found.append((a, "=", float(b)) if not b.free_symbols else (b, "=", float(a)) if not a.free_symbols else (a - b, "=", 0.0))
        if len(found) > 1 and all((e.coeff(y, 1) in (1, -1) and sp.diff(e, y) in (1, -1)) for e, _, _ in found):
            return None  # "y = x and y = x^2" are functions
        if found:
            return "implicit", {"relations": found}
    return ("implicit", {}) if asked else None


NOT_SEVERAL = (r"\b(?:taylor|maclaurin|fourier|limits?|tangents?|derivatives?|secants?|slopes?|matri\w+|vectors?|integrals?|integrate|riemann|sums?|rectangles|compos\w+|product|quotient|"
               r"standard deviation|mean|median|probability|distribution|histogram|scatter|line of best fit|values|points?|series|approx\w+|error|instead|approach\w*|change|replace|swap|switch|into)\b")


def read_piecewise(r: Reader):
    asked = re.search(r"\bpiece ?-?wise\b", r.s)
    s = re.sub(r"\bpiece ?-?wise\b|\bfunction\b|\bf ?\( ?x ?\) ?=?|\by ?=(?! ?=)", " ", r.s)
    rows, at = [], 0
    for m in re.finditer(r"\b(?:if|when|for|where)\b ((?:(?!\bif\b|\bwhen\b|\bfor\b|,|;|\band\b(?! x ?[<>])).)*)|\b(?:otherwise|else|everywhere else)\b", s):
        body = r.maths(re.sub(r"^[\s,;]*(?:and )?", "", s[at:m.start()]), {"x": x})
        at = m.end()
        if m[1] is None:
            condition = sp.true
        else:
            parts = [comparisons(r, part, {"x": x}) for part in re.split(r"\band\b", m[1])]
            if any(part is None for part in parts):
                return ("piecewise", {}) if asked and not rows else None
            condition = sp.And(*(OPS[op](a, b) for part in parts for a, op, b in part))
        if body is None or condition == sp.false:
            return ("piecewise", {}) if asked and not rows else None
        rows.append((body, condition))
    if not rows or (rows[0][1] == sp.true):
        return ("piecewise", {}) if asked else None
    return "piecewise", {"function": sp.Piecewise(*rows, evaluate=False)}


def read_several(r: Reader):
    between = re.search(r"\b(?:shade |fill |find |show )?(?:the )?(?:area|region|space)(?: enclosed| trapped| bounded)? (?:between|by)\b", r.s)
    if re.fullmatch(r"\W*(?:(?:show|plot|graph|draw|give|another|me|some|the|graphs? of) )*(?:several|multiple|many|a few|a couple of|2|3|more than 1) (?:functions|curves|graphs|function graphs)(?: together| at once| on the same (?:graph|axes|plot))?\W*", r.s):
        return "several", {}
    if re.search(NOT_SEVERAL, r.s):
        return None
    span = r.take_span("x")
    s = r.s[between.end():] if between else r.s
    more = re.match(r"\W*(?:and |also |now |then |please |can you )*(?:add|also|overlay|include|put|plus)\b", s) and not between
    if more:
        s = re.sub(r"^\W*(?:and |also |now |then |please |can you )*(?:add|also|overlay|include|put|plus)\b(?: plot| graph| draw| show| add)?", " ", s)
        s = re.sub(r"\b(?:to|on|onto|in|with|over|on top of) (?:it|this|that|the (?:graph|plot|curve|axes|same \w+)|top)\b.*$|\btoo\b|\bas well\b|\balso\b", " ", s)
    s = re.sub(r"\b(?:compare|curves|functions|graphs of|on the same (?:graph|axes|plot|plane|grid)|together|at once|both|at the same time|side by side|intersections? of|where do|meet|cross|intersect)\b", " ", s)
    s = re.sub(r"\b(?:a |straight )+line\b(?! graph)", " (x/2 + 1) ", s)
    pieces = [piece for piece in re.split(r",\s*(?:and\b)?|\band\b|\bvs\b\.?|\bversus\b|\bagainst\b|\balongside\b|\bwith\b", s) if piece.strip(" ,")]
    if len(pieces) < (1 if more else 2) or len(pieces) > 12:
        return None
    found = []
    for piece in pieces:
        flat = re.fullmatch(rf"\W*(?:(?:the|a) )?(?:line )?y ?= ?{NUM}\W*", piece)
        try:
            one = sp.sympify(r.value(flat[1])) if flat else self_contained(r, piece)
        except ValueError:
            return None
        if one is None or not (one.has(x) or flat):
            return None
        found.append(one)
    if len(found) > MOST_CURVES:
        raise GraphError(f"I can plot up to {MOST_CURVES} functions together.")
    if more:
        return "several", {"more": found}
    return "several", {"functions": found} | ({"show": "area"} if between else {}) | ({"interval": span} if span else {})


def self_contained(r: Reader, piece: str):
    return r.function(re.sub(r"\|([^|]+)\|", r"abs(\1)", piece), False)


READERS = (read_fractal, read_venn, read_field, read_complex, read_space, read_flat, read_piecewise, read_number_line, read_relation, read_several)


def read_graph(s: str, expression: Callable, function: Callable) -> tuple[str, dict] | None:
    """(kind, params) if a request is for one of these graphs, else None."""
    s = in_symbols(s.replace("θ", "theta").replace("²", "^2").replace("³", "^3"))
    s = re.sub(r"\bthat a\b", "theta", s)
    for read in READERS:
        if (found := read(Reader(s, expression, function))) is not None:
            return found
    return None
