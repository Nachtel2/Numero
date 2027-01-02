"""The letters that stand for numbers: i, e, pi, tau and the golden ratio.

`i` is also how people talk about themselves, so it only counts where it's part of some maths.
Something with i in it becomes a number on the complex plane, a function of z, or, when it
depends on a real x, the curve it draws there.
"""
from __future__ import annotations

import re
from typing import Callable

import numpy as np
import sympy as sp

from mathaide.analysis import x
from mathaide.graphs import FUNCTION_NAMES, GraphError, Reader, in_symbols, t, w

PHI = f"{(1 + 5 ** 0.5) / 2:.15f}"
VERBS = r"(?:want|need|would|think|thought|have|had|mean|can|could|am|was|were|will|m|d|ll|ve|like|said|say|get|guess|just|also|don|do|did|drew|made|asked|know|see|should)"
UNKNOWN = r"(?:theta|x|t|z|pi)"
NOT_IN_WORD, ENDS = r"(?<![a-z])", r"(?![a-z])"
IMAGINARY = re.compile("|".join([
    rf"\^ ?\(? ?[-\d.*/ ]*(?:{UNKNOWN}[ *]*)*i{UNKNOWN}?{ENDS}",                     # e^(2 pi i x)
    rf"[+*/(-] ?i(?:{UNKNOWN}|sin|cos)?{ENDS}", rf"\d ?i{UNKNOWN}?{ENDS}",            # 1 + i, 3ix
    rf"{NOT_IN_WORD}i ?[*/+^-]", rf"{NOT_IN_WORD}i (?:{UNKNOWN}|e|sin|cos){ENDS}",      # i/2, i x
    r"sqrt ?\(? ?- ?\d"]))
TOPICS = r"\b(?:taylor|maclaurin|series|derivatives?|tangents?|secants?|slopes?|limits?|integrals?|integrat\w+|riemann|fourier|areas?|surfaces?|contours?|3 ?-?d)\b"
ELSEWHERE = r"\bj\b|\bhats?\b|\bfields?\b|\bjulia\b|\bmandelbrot\b|\bfractals?\b|\bnewton\b|\bmatri|\bvectors?\b|\broots?\b|\bvenn\b|\bsets?\b"
ASKED = r"\s*(?:(?:show|me|what|s|is|are|the|a|an|number|constant|variable|letter|value|of|please|now|see|where|called|example) )*"


def without_people(s: str) -> str:
    """Take out "I" where it's somebody talking."""
    s = re.sub(rf"\bi (?={VERBS}\b)", " ", s)
    return re.sub(r"\b(can|could|should|may|do|did|when|if|how|as) i\b", r"\1", s)


def spelled_out(s: str) -> str:
    """Put the constants in terms the rest of the program knows."""
    for sign, word in (("θ", "theta"), ("τ", "tau"), ("ϕ", "phi"), ("φ", "phi")):
        s = s.replace(sign, f" {word} ")
    s = re.sub(r"√ ?\(", "sqrt(", s)
    s = re.sub(r"√ ?(\d+\.?\d*|[a-z])", r"sqrt(\1)", s)
    s = re.sub(r"(\d+\.?\d*)? ?\btau\b", lambda m: f"({2 * float(m[1] or 1):g} pi)" if re.search(r"[\^/] ?$", s[:m.start()]) else f"{' ' if m[0][0] == ' ' else ''}{2 * float(m[1] or 1):g} pi", s)
    return re.sub(r"\bgolden ratio\b|\bphi\b(?! ?\()(?! function)", PHI, s)


def in_numbers(s: str) -> str:
    """ "radius 2 pi" and "height e" with the constants worked out, for what only reads plain numbers."""
    def worked_out(m):
        return f"{m[1]}{float(m[2] or 1) * (np.pi if m[3] == 'pi' else np.e) / float(m[4] or 1):.10g}"
    return re.sub(r"(\b(?:of|to|is|by|with|radius|radii|diameter|height|width|length|depth|side|sides|base|size|area|volume|perimeter|circumference) |= ?)(\d+\.?\d*)? ?\*? ?\b(pi|e)\b(?: ?/ ?(\d+\.?\d*))?(?! ?[\^*(])", worked_out, s)


def entries(s: str, expression: Callable) -> str:
    """Work out constants and roots inside "(a, b)" and "[a, b]", leaving anything else alone."""
    spans, stack = [], []
    for k, c in enumerate(s):
        if c in "([":
            stack.append([k])
        elif c in ",;" and stack:
            stack[-1].append(k)
        elif c in ")]" and stack:
            ends = [*stack.pop(), k]
            if len(ends) > 2:
                spans += list(zip(ends, ends[1:]))
    for a, b in sorted(spans, reverse=True):
        inside = s[a + 1:b]
        if not re.search(r"[a-z]", inside) or "[" in inside:
            continue
        if re.fullmatch(r"[-+*/^(). \d]*(?<![a-z])i(?![a-z])[-+*/^(). \di]*", inside):
            raise GraphError("I can only draw vectors and matrices of real numbers, and i isn't one. On the complex plane, try: multiply by i")
        try:
            value = expression(inside.strip(), {})
        except ValueError:
            continue
        if value.is_real:
            s = f"{s[:a + 1]}{float(value):.12f}{s[b:]}"
    return s


def grouped(s: str) -> str:
    """ "e^i pi" means e^(i pi), however it was said."""
    def group(m):
        return f"e^({m[1]})" if re.search(r"i(?!n)", m[1].replace("pi", "")) else m[0]
    s = re.sub(rf"\be ?\^ ?((?:- ?)?(?:\d+\.?\d*|{UNKNOWN}|i)(?:[ *]*(?:\d+\.?\d*|{UNKNOWN}|i))*(?: ?/ ?\d+)?){ENDS}", group, s)
    s = re.sub(r"\(([-\d. ]*)it\)", r"(\1i t)", s)
    return re.sub(r"\bsqrt(?: of)? ?- ?(\d+\.?\d*)", r"sqrt(-\1)", s)


def read_constants(s: str, expression: Callable) -> tuple[str, dict] | None:
    """(kind, params) for a constant on its own, or for maths with i in it; else None."""
    s = re.sub(r"\s+", " ", in_symbols(s))
    s = re.sub(r"\bmultipl\w+ (?:it |everything |z )?by\b|^\s*\*", " z * ", s)
    s = re.sub(r"\s+", " ", grouped(without_people(s)))
    if re.search(r"\beuler'?(?: s)? (?:formula|equation)\b", s):
        return "parametric", {"path": (sp.cos(t), sp.sin(t)), "name": "Euler's formula: e^(it) = cos t + i sin t", "span": (0.0, 2 * np.pi)}
    if re.search(r"\beuler'?(?: s)? identity\b", s):
        return "complex", {"numbers": [-1 + 0j], "circle": True}
    if re.fullmatch(rf"{ASKED}(?:(?:plot|draw|graph) )?(?:(?:imaginary (?:unit|number) )?i|imaginary (?:unit|number))\s*", s):
        return "complex", {"numbers": [1j], "circle": True}
    if re.fullmatch(rf"{ASKED}euler'?(?: s)? (?:number|constant)\s*", s):
        return "numberline", {"points": [float(np.e)]}
    if m := re.fullmatch(rf"{ASKED}(e|\d? ?pi|{re.escape(PHI)})\s*", s):
        return "numberline", {"points": [float(expression(m[1], {}))]}
    r = Reader(s, expression, None)
    if (m := re.fullmatch(r"(?:\s|show me|plot|draw|graph|the|line)*(?:y|f ?\( ?x ?\)) ?=([^=<>,]+)", s)) and (flat := r.maths(m[1], {})) is not None and flat.is_real:
        return "plot", {"function": flat}
    if not IMAGINARY.search(s) or re.search(ELSEWHERE, s):
        return None
    topic = re.search(TOPICS, s)
    r.s = re.sub(TOPICS + r"|\bcomplex\b|\bplanes?\b|\bnumbers?\b|\bmaps?\b|\bmapping\b|\btransformations?\b|\bargand\b|(?<![a-z])[wfyz] ?(?:\( ?[zxt] ?\) ?=|=)", " ", s)
    span = r.take_span("t|theta|x")
    r.s = re.sub(rf"\b({FUNCTION_NAMES})\b of\b", r"\1", r.s)
    found = r.maths(r.s, {"i": sp.I, "z": w, "x": t, "t": t, "theta": t})
    if found is None or found.free_symbols == {w, t}:
        return None
    if w in found.free_symbols:
        whole = {} if topic else {"map": found}
    elif not found.free_symbols:
        value = complex(found)
        whole = {"numbers": [complex(round(value.real, 12), round(value.imag, 12))]}
    else:
        across, up = (sp.simplify(part) for part in found.as_real_imag())
        if up == 0:
            return None if topic else ("plot", {"function": across.subs(t, x)} | ({"interval": span} if span else {}))
        if across.has(sp.re, sp.im, sp.arg) or up.has(sp.re, sp.im, sp.arg):
            raise GraphError("I can't draw that one with i in it. Try: plot e^(ix)")
        if span is None and any(wave.args[0].coeff(t).has(sp.pi) for wave in (across + up).atoms(sp.sin, sp.cos)):
            span = (0.0, 1.0)  # e^(2 pi i x) goes round as x goes from 0 to 1
        whole = {} if topic else {"path": (across, up), "name": "Euler's formula: e^(it) = cos t + i sin t" if (across, up) == (sp.cos(t), sp.sin(t)) else "Curve in the complex plane"} | ({"span": span} if span else {})
    if topic:
        raise GraphError(f"I can only show a {topic[0]} with real numbers, and that has i in it. Try: plot e^(ix)")
    return "parametric" if "path" in whole else "complex", whole


def mentions_i(s: str) -> bool:
    """Whether some maths has i in it, so that leaving it out would change what was asked."""
    return bool(IMAGINARY.search(grouped(without_people(s))))
