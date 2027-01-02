"""Turn a plain-English request into a structured one.

This is the seam between "what was asked for" and "what gets drawn". Typed text
comes through here today; transcribed speech can use exactly the same path.
A request only lists what was actually said, so "degree 9" on its own is an
adjustment to whatever is already on screen, and "show me a taylor series" has
no parameters at all: the stage fills those in from the visual's examples.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor, implicit_multiplication_application, parse_expr, standard_transformations,
)

from mathaide.analysis import x
from mathaide.constants import entries, in_numbers, mentions_i, read_constants, spelled_out
from mathaide.counting import CountError, read_counting
from mathaide.examples import LARGEST, as_rows, describe, grow, matrix_examples
from mathaide.graphs import GraphError, read_graph
from mathaide.groups import read_group
from mathaide.learning import LearnError, read_learning
from mathaide.shapes import ShapeError, read_shape
from mathaide.stats import StatsError, read_stats


class RequestError(ValueError):
    """The request couldn't be understood; the message is shown to the user."""


class NotUnderstood(RequestError):
    """It may not have been a request at all."""


@dataclass
class Request:
    kind: str | None = None
    params: dict = field(default_factory=dict)
    fresh: bool = False    # "another one", "a different example"
    context: bool = False  # "now show the tangent line": about what's on screen


KINDS = [
    ("fourier", r"\b(fourier|harmonics?|(square|triang\w+|saw ?tooth) waves?|saw ?tooth)\b"),
    ("matrix", r"\b(matri(x|ces)|eigen ?\w+|determinants?|transformations?|rotations?|rotat(e|ing)|shear\w*|reflect\w*|scal(e|ing) by|"
               r"stretch\w*)\b|\b(inverse|transpose)( of (it|this|that))?\s*$"),
    ("vector", r"\b(vectors?|(dot|cross) products?|linear combinations?|projections?|span)\b"),
    ("limit", r"\b(limits?|approach(es|ing)?)\b"),
    ("taylor", r"\b(taylor|maclaurin|power series)\b"),
    ("riemann", r"\b(riemann|integrals?|integrat\w+|areas?)\b"),
    ("tangent", r"\b(tangents?|secants?|derivatives?|differentiat\w+|slopes?|gradients?)\b"),
    ("plot", r"\b(plot|graph|draw)\b"),
]
# Used only when nothing above matched and nothing specific was asked for.
HINTS = [
    ("limit", r"\b(epsilon|delta)\b"),
    ("riemann", r"\brectangles\b"),
    ("taylor", r"\b(series|approximations?)\b"),
    ("plot", r"\b(functions?|curves?)\b"),
    ("any", r"\b(something|anything|surprise|whatever)\b"),
]
FRESH = r"\b(another|different|examples?|new|random|else)\b"
CONTEXT = r"\b(the|this|that|its|it|same|now|again)\b"
HELP = ("I can show Taylor and Fourier series, limits, derivatives, integrals, vectors, matrices, shapes, statistics, and graphs: curves, equations, polar, surfaces, contour maps, vector fields, the complex plane, number lines, Venn diagrams and fractals. "
        "I can also highlight parts, add points and boundaries, and focus on an interval. Try: show me a limit")

NUM = r"(-?\s*(?:(?:\d+\.?\d*|\.\d+)\s*(?:pi|e\b)?|pi|e\b)(?:\s*/\s*\d+)?)"
INFINITY = r"[-+]?\s*(?:infinity|inf|∞)"
PLAIN = r"-?\s?(?:\d+\.?\d*|\.\d+)(?:/\d+)?"
LINEAR = rf"[(\[<]\s*{PLAIN}\s*,\s*{PLAIN}|\[\s*\["
# Kinds of matrix and vector people ask for by name, tried in order.
KINDS_OF_MATRIX = [
    (r"(?<!non)(?<!non[- ])(?<!not )\binvertible\b|\bnon[- ]?singular\b", ((2, 1), (1, 1))),
    (r"\b(singular|degenerate|non-? ?invertible|not invertible|dependent)\b", ((1, 2), (0.5, 1))),
    (r"\bdiagonal\b", ((2, 0), (0, 3))), (r"\bstretch\w*\b", ((2, 0), (0, 1))),
    (r"\bsymmetric(al)?\b", ((2, 1), (1, 2))), (r"\btriangular\b", ((2, 1), (0, 1))),
    (r"\bprojection\b", ((1, 0), (0, 0))), (r"\b(orthogonal|orthonormal)\b", ((0.6, -0.8), (0.8, 0.6))),
    (r"\b(0|null) matrix\b", ((0, 0), (0, 0))),
]
# The same kinds in three dimensions, where simply extending the 2x2 one shows less.
SPACE_KINDS = {
    ((1, 2), (0.5, 1)): ((1, 0, 1), (0, 1, 1), (1, 1, 2)), ((2, 1), (1, 2)): ((2, 1, 0), (1, 2, 1), (0, 1, 2)),
    ((2, 1), (0, 1)): ((2, 1, 1), (0, 1, 1), (0, 0, 1)), ((1, 0), (0, 0)): ((1, 0, 0), (0, 1, 0), (0, 0, 0)),
}
KINDS_OF_VECTOR = [
    (r"\bunit vectors\b", [(1, 0), (0, 1)]), (r"\bunit vector\b", [(0.6, 0.8)]),
    (r"\b(perpendicular|orthogonal)\b", [(3, 1), (-1, 3)]),
    (r"\b(parallel|collinear|dependent)\b", [(1, 0.5), (4, 2)]),
    (r"\bopposite\b", [(3, 1), (-3, -1)]),
]
KINDS_OF_SPACE_VECTOR = [
    (r"\bunit vectors\b", [(1, 0, 0), (0, 1, 0)]), (r"\bunit vector\b", [(0, 0.6, 0.8)]),
    (r"\b(perpendicular|orthogonal)\b", [(2, 1, 1), (-1, 1, 1)]),
    (r"\b(parallel|collinear|dependent)\b", [(1, 0.5, 0.5), (4, 2, 2)]),
    (r"\bopposite\b", [(2, 1, 2), (-2, -1, -2)]),
]
SMALL = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty".split())}

# Spoken maths -> written maths, applied in order.
WORDS = [
    (r"\b(natural log(arithm)?|log(arithm)?)\b", "ln"),
    (r"\b(arc\s?sine|inverse sine|arcsin)\b", "asin"),
    (r"\b(arc\s?cosine|inverse cosine|arccos)\b", "acos"),
    (r"\b(arc\s?tangent|inverse tan(gent)?|arctan)\b", "atan"),
    (r"\bcosine\b", "cos"), (r"\bsine\b", "sin"),
    (r"\bsquare root\b", "sqrt"), (r"\babsolute value\b", "abs"),
    (r"\bto the (power of |power )?", "^"), (r"\bsquared\b", "^2"), (r"\bcubed\b", "^3"),
    (r"\bplus\b", "+"), (r"\bminus\b", "-"), (r"\bnegative\b", "-"),
    (r"\btimes\b", "*"), (r"\b(divided by|over)\b", "/"),
]

# Functions people ask for by name.
NAMED = [
    (r"\b(parabola|quadratic)s?\b", "x^2"), (r"\bcubics?\b", "(x^3/4 - x)"),
    (r"\bexponentials?\b(?! *[(x])", "e^x"), (r"\bhyperbolas?\b", "1/x"),
    (r"\b(bell curve|gaussian|normal distribution)s?\b", "e^(-x^2)"),
    (r"\b(straight line|linear function)s?\b", "(x/2 + 1)"),
]

FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "ln": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs,
}
NAMES = {**FUNCTIONS, "x": x, "e": sp.E, "pi": sp.pi}


def parse(text: str) -> Request:
    s = re.sub(r"(?<![\w.])(\d+) ?!(?!=)", r"\1 factorial", text.lower())
    s = f" {s.strip().rstrip('.?!')} "
    s = re.sub(r"\)\s*×\s*\(", ") cross (", s)
    s = s.replace("π", "pi").replace("−", "-").replace("×", "*").replace("’", "'")
    s = re.sub(r"n't\b", " not", s)
    s = re.sub(r"'(s|d|ll|re|m|ve)\b", " ", s)
    req = Request(fresh=bool(re.search(FRESH, s)), context=bool(re.search(CONTEXT, s)))
    if re.fullmatch(r"\s*(help|what can (you|i) (do|show|ask)( me| for)?)\s*", s):
        raise RequestError(HELP)
    for word, digit in SMALL.items():
        s = re.sub(rf"\b{word}\b", digit, s)
    s = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", s)
    for pattern, new in WORDS:
        s = re.sub(pattern, new, s)
    s = spelled_out(s)

    p = req.params
    try:
        found = read_learning(s, _expression)
    except LearnError as error:
        raise RequestError(str(error)) from error
    if found is not None:
        req.kind, req.params = found
        return req
    try:
        found = read_counting(s)
    except CountError as error:
        raise RequestError(str(error)) from error
    if found is not None:
        req.kind, req.params = found
        return req
    try:
        graph = read_constants(s, _expression) or read_graph(s, _expression, _find_function)
    except GraphError as error:
        raise RequestError(str(error)) from error
    if graph is not None:
        req.kind, req.params = graph
        return req
    try:
        found = read_stats(s, _find_function)
    except StatsError as error:
        raise RequestError(str(error)) from error
    if found is not None:
        req.kind, req.params = found
        return req
    try:
        shape = read_group(in_numbers(s)) or read_shape(in_numbers(s))
    except ShapeError as error:
        raise RequestError(str(error)) from error
    if shape is not None:
        req.kind, req.params = "shape", shape
        return req
    # "2x2", "2 x 2", "2 by 2" and "2-by-2" are all one word from here on
    if re.search(r"\bmatri|\bvector", s):
        s = re.sub(r"(\d) ?\* ?(\d)", r"\1x\2", s)  # from "2×2"
    s = re.sub(r"(?<![\d.])(\d+)(?: ?x ?|[ -]by[ -])(\d+)\b(?! ?[*^/(x])", r"\1x\2", s)

    def take(pattern: str):
        """Match a phrase and remove it, so only the function is left at the end."""
        nonlocal s
        m = re.search(pattern, s)
        if m:
            s = f"{s[:m.start()]} , {s[m.end():]}"
        return m

    if re.search(r"\b\d+x\d+\b", s) and not any(re.search(pattern, s) for _, pattern in KINDS):
        s += "matrix "  # "show me a 3x3"
    for kind, pattern in KINDS:
        if re.search(pattern, s):
            req.kind = kind
            break

    s = re.sub(r"\bcomma\b", ",", s)
    if m := re.match(r"(.*\b(?:change|switch|replace|swap)\b.*\b(?:x|[a-z]+x)\b.*?) (?:to|with|for|into) (.*\bx\b.*)", s):
        s = f" {m[2]}"  # "change x^2 to sin x" names the old function first
    if req.kind == "tangent" and take(r"\bsecants?\b"):
        p["h"] = 1.5
    if req.kind in ("matrix", "vector") or (req.kind is None and re.search(LINEAR, s)):
        _read_linear(s, req)
        return req

    if m := take(r"\b(square|triang\w+|saw ?tooth)( wave)?( function)?\b"):
        p["wave"] = next(w for w in ("square", "triangle", "sawtooth") if w[:3] == m[1][:3])
    if m := take(r"\b(with |using |the first |first )*(\d+)( \w+)? (terms?|harmonics?|circles?|waves?)\b"):
        p["terms"] = int(m[2])
    if m := take(rf"\b(with )?(a )?period( of| =)? ?{NUM}(?= |,)"):
        length = _value(m[4])
        if length <= 0:
            raise RequestError("A period has to be positive.")
        p["interval"] = (-length / 2, length / 2)
    if m := take(rf"\b(with )?(an )?(epsilon|tolerance)( of| =| to)? ?{NUM}(?= |,)"):
        p["epsilon"] = _value(m[5])
    if req.kind == "limit" and (m := take(r"\b(from|on) (the )?(left|right|above|below)( hand)?( side)?\b")):
        p["side"] = {"above": "right", "below": "left"}.get(m[3], m[3])
    if take(r"\b(from )?(both|2|either)[ -](sides?|directions?|sided)\b"):
        p["side"] = None
    if m := take(rf"\b(as )?(x )?(->|→|approach(?:es|ing)?|goes to|going to|tends to) ?({INFINITY}|{NUM})(?= |,)") \
            or take(rf"\b(at)( )(plus |the )?({INFINITY})(?= |,)"):
        p["at"] = (-np.inf if "-" in m[4] else np.inf) if "inf" in m[4] or "∞" in m[4] else _value(m[4])

    if m := take(r"\b(hide|no|without)( the)? error\b"):
        p["error"] = False
    elif m := take(r"\b(and |with |show )*(the )?errors?\b"):
        p["error"] = True
    if m := take(r"\b(with |using |to )?(a )?(degree|order)( of)? (\d+)\b") or take(r"\b(\d+)[ -](degree|order)\b"):
        p["degree"] = int(next(g for g in m.groups() if g and g.isdigit()))
    if m := take(r"\b(with |using |into )?(\d+) (left |right |mid\w* )?(rectangle|rect|strip|bar|interval|subdivision)s?\b"):
        p["count"] = int(m[2])
        if m[3]:
            p["rule"] = "mid" if m[3].startswith("mid") else m[3].strip()
    if m := take(r"\b(with |using |the )*(left|right|mid)(point|dle)?s?( hand)?( endpoint| sum| rule)?s?\b"):
        p["rule"] = m[2]
    if m := take(rf"\b(from|between)( x ?=)? {NUM} (to|and) {NUM}(?= |,)"):
        a, b = _value(m[3]), _value(m[5])
        if a == b:
            raise RequestError("That range has no width.")
        p["interval"] = (min(a, b), max(a, b))
    if m := take(rf"\b(around|about|near|cent(?:er|re)(?:ed|d)?(?: (?:at|on|around|about|to))?|at|point to|dot to)( the)?( point)?( x)? ?(=|equals)? ?(origin|{NUM})(?= |,)"):
        p["at"] = 0.0 if m[6] == "origin" else _value(m[6])

    # Kinds of limit that call for a particular sort of example.
    special = None
    if req.kind == "limit":
        if take(r"\b(does|do|did|will)? ?not exist\w*\b"):
            special = {}
        elif take(r"\b1[ -]?sided\b"):
            special = {"side": "right"}

    hint = next((kind for kind, pattern in HINTS if re.search(pattern, s)), None)
    vague = req.kind or (not p and (req.fresh or hint))
    func = _find_function(s, relaxed=bool(vague))
    if func is not None and not func.has(x) and (req.fresh or req.kind not in ("plot", None)):
        func = None  # "show me one taylor series" isn't about the number one
    if func is not None and not func.has(x) and req.kind is None and re.search(r"[a-z]", re.sub(r"\b(pi|e)\b", "", s)):
        raise NotUnderstood("I didn't catch that. Try: show me a taylor series")  # a stray number isn't a new function
    if func is not None:
        p["function"] = func
    elif special is not None:
        req.params = {"function": sp.Abs(x) / x, "at": 0.0} | special | p
        return req
    if not p and req.kind is None:
        req.kind = hint
        if hint is None and not req.fresh:
            raise NotUnderstood("I didn't catch that. Try: show me a taylor series")
    return req


def _read_linear(s: str, req: Request):
    """Vectors and matrices: (1, 2), [[1, 2], [3, 4]], "matrix 1 2 3 4", "a 3x3 rotation"."""
    p = req.params
    try:
        s = entries(s, _expression)
    except GraphError as error:
        raise RequestError(str(error)) from error
    about_vector = re.search(r"\bvectors?\b", s)
    several = re.search(r"\b2 (\S+ )?matrices\b", s)
    s, sizes, axis = _read_sizes(s, req.kind)
    s = re.sub(r"\b[12] (?=(\w+ )?(vectors?|matri(x|ces))\b)", " ", s)  # "show me two vectors"
    size = sizes[0] if sizes else None
    matrices = []

    def numbers(found: str) -> list[float]:
        return [float(sp.Rational(n.replace(" ", ""))) for n in re.findall(PLAIN, found)]

    def keep(rows):
        if len({len(row) for row in rows}) != 1 or not rows[0]:
            raise RequestError("Every row of a matrix needs the same number of entries.")
        check_size((len(rows), len(rows[0])))
        matrices.append(as_rows(rows))
        return " , "

    def keep_list(values):
        shape = size or {4: (2, 2), 9: (3, 3)}.get(len(values))
        if shape is None:
            raise RequestError("I need a whole matrix: 4 numbers for 2 by 2, 9 for 3 by 3, or say its size.")
        if shape[0] * shape[1] != len(values):
            raise RequestError(f"A {describe(shape)} matrix needs {shape[0] * shape[1]} numbers; I got {len(values)}.")
        return keep(np.reshape(values, shape).tolist())

    s = re.sub(r"\[\s*(?:\[[^\[\]]*\]\s*,?\s*)+\]",
               lambda m: keep([numbers(row) for row in re.findall(r"\[([^\[\]]*)\]", m[0][1:-1])]), s)
    s = re.sub(r"\[([^\[\]]*;[^\[\]]*)\]", lambda m: keep([numbers(row) for row in m[1].split(";")]), s)
    s = re.sub(rf"\bmatri(?:x|ces)\s*({PLAIN}(?:[\s,]+{PLAIN})+)(?![\d.])", lambda m: keep_list(numbers(m[1])), s)
    if not matrices and req.kind == "matrix" and not about_vector:
        groups = [numbers(g) for g in re.findall(r"[(\[<]([^()\[\]<>]*)[)\]>]", s)]
        if len(groups) > 1 and all(groups):  # "with rows (1, 2) and (3, 4)"
            keep(list(map(list, zip(*groups))) if re.search(r"\bcolumns?\b", s) else groups)
            s = re.sub(PLAIN, " ", s)
    if not matrices:
        s = _named_matrices(s, matrices, size, axis)
    if not matrices and req.kind == "matrix" and not about_vector and len(numbers(s)) > 1:
        keep_list(numbers(s))  # "with entries 1, 2, 3, 4"
        s = re.sub(PLAIN, " ", s)
    if not matrices and req.kind == "matrix" and not re.search(r"\b(this|that|it)\b", s):
        s = _kind_of_matrix(s, matrices, size)

    if (req.kind == "matrix" or matrices) and (m := re.search(r"\b(inverse|transpose)\b", s)):
        p["derive"] = m[1]
    if not matrices and req.kind == "matrix" and (
            len(sizes) == 2 or (not about_vector and (several or re.search(r"\b(product|multipl\w+|compos\w+)\b", s)))):
        if size in (None, (2, 2)) and len(sizes) < 2:
            matrices = [as_rows(((1, 1), (0, 1))), as_rows(((0, -1), (1, 0)))]
        else:
            second = sizes[1] if len(sizes) == 2 else size if several else size[::-1]
            matrices = [matrix_examples(size)[0], matrix_examples(second)[1]]
    if len(matrices) > 2:
        raise RequestError("I can show one matrix, or a product of two.")
    if len(matrices) == 2 and len(matrices[0][0]) != len(matrices[1]):
        a, b = map(np.shape, matrices)
        raise RequestError(f"{describe(a)} times {describe(b)} doesn't work: the first needs as many columns "
                           f"as the second has rows.")
    if matrices:
        p["matrices"] = matrices
        req.kind = req.kind or "matrix"
    elif size and req.kind == "matrix":
        p["size"] = size
    elif req.kind == "matrix" and re.search(r"\b(other|different|another|new|bigger|larger) (sizes?|1|matrix size)\b|\b(bigger|larger) matrix\b", s) \
            and re.search(r"\b(sizes?|bigger|larger)\b", s):
        p["size"] = "other"
    if re.search(r"\beigen", s):
        p["eigen"] = not re.search(r"\b(hide|no|without)\b", s)

    crossing = re.search(r"\bcross\b", s)
    dims = max(size) if size and req.kind == "vector" else 3 if crossing else 2
    vectors = []
    pair = rf"{PLAIN}(?:[\s,]+{PLAIN})+"
    for m in re.finditer(rf"[(\[<]\s*({pair})\s*[)\]>]|\bvectors?\s+({pair})(?:[\s,]+and\s+({pair}))?", s):
        for found in filter(None, m.groups()):
            vectors.append(tuple(numbers(found)))
    if len(vectors) > (1 if req.kind == "matrix" else 4):
        raise RequestError("I can show up to four vectors at once, or one with a matrix.")
    if any(len(v) > 3 for v in vectors):
        raise RequestError("I can draw vectors with two or three entries: beyond that there's no space to show.")
    if vectors:
        p["vectors"] = vectors
    elif req.kind == "vector" and not crossing \
            and (named := [v for pattern, v in (KINDS_OF_SPACE_VECTOR if dims == 3 else KINDS_OF_VECTOR) if re.search(pattern, s)]):
        p["vectors"] = [tuple(map(float, v)) for v in named[0]]
    elif req.kind == "vector" and re.search(r"\b(a|1|single) (\w+ )?vector\b(?! (add|sum|proj))", s):
        p["vectors"] = [(2.0, 1.0, 2.0) if dims == 3 else (3.0, 2.0)]
    elif req.kind == "vector" and size:
        p["size"] = dims
    if req.kind != "matrix":
        if crossing or (len(vectors) == 2 and len(vectors[0]) == 3 and re.search(r"\b(perpendicular|normal|orthogonal)\b", s)):
            p["operation"] = "cross"
        elif re.search(r"\b(dot|project\w*|angle)\b", s):
            p["operation"] = "dot"
        elif re.search(r"\b(add|adding|sum|combin\w*|combination)\b|\+", s):
            p["operation"] = "combine"
        if "operation" in p and vectors:
            req.kind = "vector"
    if not p and re.search(r"\d", s):
        raise RequestError("I couldn't read those numbers. Try: matrix [[1, 2], [3, 4]] or vectors (1, 2) and (3, 1)")


def check_size(size: tuple[int, int]):
    if not all(1 <= n <= LARGEST for n in size):
        raise RequestError("I can draw matrices with up to 3 rows and 3 columns: beyond that there's no space to show.")


def _read_sizes(s: str, kind: str | None) -> tuple[str, list[tuple[int, int]], str | None]:
    """Take "3x3", "3d", "about the x axis" and the like out of a request."""
    sizes = [(int(a), int(b)) for a, b in re.findall(r"\b(\d+)x(\d+)\b", s)]
    s = re.sub(r"\b\d+x\d+\b", " ", s)
    if m := re.search(r"\b(\d) ?-?d(imensional|imensions)?\b", s):
        sizes = sizes or [(int(m[1]),) * 2]
        s = s.replace(m[0], " ")
    axis = None
    if re.search(r"\brotat", s) and (m := re.search(r"\b(?:about|around|on) (?:the )?([xyz])[ -]?axis\b", s)):
        axis, s = m[1], s.replace(m[0], " ")
    if re.search(r"\breflect", s) and (m := re.search(r"\b(?:the )?(xy|yz|xz)[ -]?plane\b", s)):
        axis, s = next(c for c in "xyz" if c not in m[1]), s.replace(m[0], " ")
    if axis and not sizes:
        sizes = [(3, 3)]
    if kind == "vector" and any(max(size) > 3 for size in sizes):
        raise RequestError("I can draw vectors with two or three entries: beyond that there's no space to show.")
    if kind == "matrix" and len(sizes) > 1 and 1 in sizes[1] and re.search(r"\bvector", s):
        sizes = sizes[:1]  # "a 3x3 matrix times a 3x1 vector"
    if len(sizes) > 2:
        raise RequestError("I can show one matrix, or a product of two.")
    for size in sizes:
        check_size(size)
    if not sizes and re.search(r"\bmatri", s):
        for pattern, size in ((r"\b(tall)\b", (3, 2)), (r"\b(wide|rectangular|non-? ?square)\b", (2, 3))):
            if re.search(pattern, s):
                sizes = [size]
    return re.sub(r"\s+", " ", s), sizes, axis


def article(word: str) -> str:
    return "An" if word[0] in "aeiou" else "A"


def _square(size, what: str) -> int:
    if size and size[0] != size[1]:
        raise RequestError(f"{what} matrix has to be square, not {describe(size)}.")
    n = size[0] if size else 2
    if n < 2:
        raise RequestError(f"{what} matrix needs at least 2 rows and columns.")
    return n


def _kind_of_matrix(s: str, matrices: list, size) -> str:
    for pattern, m in KINDS_OF_MATRIX:
        if not (found := re.search(pattern, s)):
            continue
        if "null" in pattern:
            matrices.append(as_rows(np.zeros(size or (2, 2))))
        else:
            n = _square(size, f"{article(found[0])} {found[0]}")
            in_space = SPACE_KINDS.get(m) if n == 3 else None
            matrices.append(as_rows(in_space) if in_space else grow(m, n))
        return s.replace(found[0], " ")
    return s


def _named_matrices(s: str, matrices: list, size, axis) -> str:
    def add(what, pattern, make):
        nonlocal s
        if m := re.search(pattern, s):
            n = _square(size, f"{article(what)} {what}")
            block = np.array([[float(sp.Rational(str(v).replace(" ", ""))) for v in row] for row in make(m)])
            if what == "scaling":
                matrices.append(as_rows(block[0, 0] * np.eye(n)))
            elif what == "reflection" and axis:
                matrices.append(as_rows(np.diag([-1.0 if c == axis else 1.0 for c in "xyz"])))
            else:
                out = np.array(grow(block, n))
                if axis:  # turn about x or y instead of z
                    out = np.roll(out, "zxy".index(axis), axis=(0, 1))
                matrices.append(as_rows(out))
            s = f"{s[:m.start()]} , {s[m.end():]}"

    def turn(m):
        size = _value(m[2] or "45")
        angle = size if m[3] and m[3].startswith("rad") or "pi" in (m[2] or "") else np.radians(size)
        if m[4] and "counter" not in m[4] and "anti" not in m[4]:
            angle = -angle
        c, n = np.round([np.cos(angle), np.sin(angle)], 12)
        return (c, -n), (n, c)

    add("rotation", rf"\brotat\w*( by| of| matrix| through| the plane)* ?{NUM}?\s?(degrees?|deg|°|radians?)?( (?:counter|anti)?-?\s?clockwise)?", turn)
    add("shear", rf"\bshear\w*(?: matrix)?(?: (?:by|of) ({PLAIN}))?", lambda m: ((1, m[1] or 1), (0, 1)))
    add("reflection", r"\breflect\w*(?: matrix)?(?: (?:across|in|about|over|/|the))* ?(x|y ?= ?x|y)?\b(?: axis)?",
        lambda m: {"x": ((1, 0), (0, -1)), "y": ((-1, 0), (0, 1))}.get(m[1] or "x", ((0, 1), (1, 0))))
    add("scaling", rf"\bscal(?:e|ing)(?: matrix)?(?: (?:by|of))?(?: ({PLAIN}))?", lambda m: ((m[1] or 2, 0), (0, m[1] or 2)))
    add("identity", r"\bidentity(?: matrix)?\b", lambda m: ((1, 0), (0, 1)))
    return s


def _value(text: str) -> float:
    if not re.search(r"\d|pi|e", text):
        raise RequestError("I expected a number there.")
    return float(_expression(text))


# Words that carry no maths of their own once the kind of visual is known.
FILLER = (
    r"\b(please|can|could|you|me|us|show|give|make|create|draw|plot|graph|see|want|would|like|i|let|now|"
    r"a|an|the|of|for|to|on|in|with|and|its|it|is|are|do|does|not|no|or|be|this|that|these|some|any|"
    r"functions?|curves?|waves?|lines?|series|sums?|expansions?|polynomials?|points?|graphs?|plots?|"
    r"approximat\w+|taylor|maclaurin|power|riemann|fourier|integrals?|integrat\w+|areas?|under|between|"
    r"tangents?|secants?|derivatives?|differentiat\w+|slopes?|gradients?|limits?|approach\w*|epsilon|delta|"
    r"y|f|instead|try|change|set|move|use|using|find|what|how|why|when|about|at|from|as|"
    r"examples?|another|different|new|random|else|more|again|1|same|but|go|over|then|also|just|"
    r"look|looks|work|works|mean|means|meaning|idea|concept|definition|explain|visuali[sz]\w+|animat\w+|"
    r"know|learn|teach|understand|tell|get|have|here|there|thing|kind|sort|type|simple|basic|"
    r"something|anything|surprise|whatever|student\w*|class|lesson)\b"
)


def _is_maths(word: str) -> bool:
    return word in NAMES or bool(_splits(word))


def _find_function(s: str, relaxed: bool) -> sp.Expr | None:
    """The function of x in what's left of a request, if there is one.

    `relaxed` ignores stray words around it, which is safe once the kind of
    visual is known. A named thing we don't recognise is always refused, so
    "taylor of blorp" never quietly turns into some other function.
    """
    if mentions_i(s):  # i would be taken for somebody talking, and left out
        raise NotUnderstood("I couldn't read that with i in it. Try: plot e^(ix), or 3 + 2i")
    s = re.sub(r"\bf ?\( ?x ?\)\s*=?|\by\s*=", " ", s)
    for pattern, maths in NAMED:
        s = re.sub(pattern, f" {maths} ", s)

    def unknown(word):
        return not _is_maths(word) and not re.fullmatch(FILLER, word)

    for m in re.finditer(r"\b(?:of|at|around|near|from|degree|order)\s+(?:(?:the|a|an) )*([a-z_]+)", s):
        if unknown(m[1]):
            raise NotUnderstood(f"I don't know “{m[1]}”.")
    # "sin of x" and "sqrt of x" lose their "of" along with the other filler words;
    # a lone 1 only counts as filler when it isn't part of some arithmetic.
    s = re.sub(FILLER, lambda m: m[0] if m[0] == "1" else " ", s).replace("=", " ")
    s = re.sub(r"\s+", " ", s.replace(",", " ")).strip()
    if relaxed:
        stray = r"(?:[a-z_]+)"
        while (m := re.match(stray, s)) and unknown(m[0]):
            s = s[m.end():].strip()
        while (m := re.search(rf"\b{stray}$", s)) and unknown(m[0]):
            s = s[:m.start()].strip()
    if not re.search(r"[a-z0-9]", s):
        return None
    # "a sine wave" means sin x
    names = "|".join(sorted(FUNCTIONS, key=len, reverse=True))
    s = re.sub(rf"\b({names})\b(?=\s*($|[+\-*/)]))", r"\1(x)", s)
    return _expression(s)


def _expression(s: str, letters: dict | None = None) -> sp.Expr:
    """An expression in x, or in whichever `letters` are given."""
    names = NAMES if letters is None else {**FUNCTIONS, "e": sp.E, "pi": sp.pi, **letters}
    # Only known names and arithmetic reach the parser, which evaluates its input.
    for name in re.findall(r"[a-z_]+", s):
        if name not in names and not _splits(name, names):
            raise NotUnderstood(f"I don't know “{name}”.")
    if re.search(r"[^a-z0-9.+\-*/^() ]", s):
        raise RequestError("I couldn't read that as a function of x.")
    s = re.sub(r"[a-z]+", lambda m: m[0] if m[0] in names else " ".join(_splits(m[0], names)), s)
    # "sin x cos x" is a product, not the sine of (x cos x)
    single = "|".join(sorted((n for n in names if n not in FUNCTIONS), key=len, reverse=True))
    s = re.sub(rf"\b({'|'.join(FUNCTIONS)}) ?((?:\^ ?\d+ ?)?)((?:\d+\.?\d* ?\*? ?)?(?:{single})(?: ?\^ ?\d+)?) ?\*? ?(?=(?:{'|'.join(FUNCTIONS)})\b)", r"\1\2(\3)*", s)
    s = s.replace("^", "**")
    try:
        expr = parse_expr(
            s, local_dict=dict(names),
            transformations=standard_transformations + (convert_xor, implicit_multiplication_application),
        )
        expr = sp.sympify(expr)
    except Exception as exc:
        raise RequestError("I couldn't read that as a function of x.") from exc
    if not isinstance(expr, sp.Expr) or expr.has(sp.zoo, sp.nan, sp.oo) or expr.free_symbols - (set(names.values()) if letters is not None else {x}):
        raise RequestError("I couldn't read that as a function of x.")
    return expr


def _splits(name: str, names: dict = NAMES) -> list[str] | None:
    """Split run-together names: 'sinx' -> sin x, 'xe' -> x e."""
    if not name:
        return []
    for size in range(len(name), 0, -1):
        if name[:size] in names:
            rest = _splits(name[size:], names)
            if rest is not None:
                return [name[:size], *rest]
    return None
