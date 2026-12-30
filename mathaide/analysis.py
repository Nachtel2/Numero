"""The maths behind the visuals: fast evaluation, Taylor coefficients, convergence.

Taylor coefficients come from sampling f on a circle in the complex plane
(Cauchy's integral formula, done with an FFT). That takes well under a
millisecond, so the centre of a series can be dragged live, and it copes with
removable singularities such as sin(x)/x at 0.
"""
from __future__ import annotations

import re
from fractions import Fraction
from functools import cached_property
from math import factorial

import numpy as np
import sympy as sp

x = sp.Symbol("x", real=True)

SAMPLES = 256
_CIRCLE = np.exp(2j * np.pi * np.arange(SAMPLES) / SAMPLES)


def _vectorised(expr):
    fn = sp.lambdify(x, expr, modules=["scipy", "numpy"])

    def call(values):
        values = np.asarray(values)
        with np.errstate(all="ignore"):
            return np.broadcast_to(fn(values), values.shape)
    return call


class Function:
    """A real function of x, with the analysis the visuals need."""

    def __init__(self, expr: sp.Expr):
        self.expr = sp.sympify(expr)
        self._real = _vectorised(self.expr)
        # |u| isn't analytic, but on either side of a zero it is just +u or -u.
        self._abs_args = [a.args[0] for a in self.expr.atoms(sp.Abs)]
        self._branches: dict[tuple, object] = {}

    @cached_property
    def _slope(self):
        return _vectorised(sp.diff(self.expr, x))

    def undefined_at(self, value: float) -> bool:
        """True at a hole, e.g. sin(x)/x at 0, which __call__ would fill in."""
        return not np.isfinite(np.asarray(self._real(np.array([value])), dtype=complex)).all()

    @property
    def latex(self) -> str:
        latex = sp.latex(self.expr, ln_notation=True)
        # mathtext draws stretchy brackets too small around short, flat contents
        return re.sub(r"\\left\(([^\\]*?)\s*\\right\)", r"(\1)", latex)

    def __call__(self, values) -> np.ndarray:
        return self._to_real(self._real, values)

    def sampled(self, xs, step: float) -> tuple[np.ndarray, np.ndarray]:
        """Points on the graph, with a gap wherever f jumps, e.g. |x|/x at 0.

        Only rises of more than `step` between neighbours are checked: halve the
        interval towards the bigger rise, and see whether the rise ever shrinks.
        """
        xs = np.asarray(xs, float)
        ys = self(xs)
        with np.errstate(all="ignore"):
            steep = np.flatnonzero(np.abs(np.diff(ys)) > step)
        if len(steep) == 0:
            return xs, ys

        def rise(low, high):  # reaching an undefined point counts as the biggest rise
            with np.errstate(all="ignore"):
                return np.nan_to_num(np.abs(high - low), nan=np.inf, posinf=np.inf)

        a, b, fa, fb = xs[steep], xs[steep + 1], ys[steep], ys[steep + 1]
        for _ in range(30):
            middle = (a + b) / 2
            fm = np.asarray(self._to_real(self._real, middle, fill=False))
            left = rise(fa, fm) >= rise(fm, fb)
            a, b = np.where(left, a, middle), np.where(left, middle, b)
            fa, fb = np.where(left, fa, fm), np.where(left, fm, fb)
        jump = rise(fa, fb) > step / 2
        at = np.repeat(steep[jump] + 1, 3)
        gap_x = np.stack([a, (a + b) / 2, b], axis=1)[jump].ravel()
        gap_y = np.stack([fa, np.full(len(a), np.nan), fb], axis=1)[jump].ravel()
        return np.insert(xs, at, gap_x), np.insert(ys, at, gap_y)

    def slope(self, values) -> np.ndarray:
        return self._to_real(self._slope, values)

    @staticmethod
    def _to_real(fn, values, fill: bool = True) -> np.ndarray:
        values = np.atleast_1d(np.asarray(values, dtype=float))
        out = np.array(fn(values))
        if np.iscomplexobj(out):
            out = np.where(np.abs(out.imag) < 1e-9, out.real, np.nan)
        out = out.astype(float)
        # Fill single missing samples, e.g. sin(x)/x at exactly 0.
        for i in np.flatnonzero(np.isnan(out)) if fill else ():
            step = 1e-5 * max(1.0, abs(values[i]))
            near = np.array(fn(np.array([values[i] - step, values[i] + step])))
            if np.isrealobj(near) and np.isfinite(near).all() and abs(near[1] - near[0]) < 1e-3:
                out[i] = near.mean()
        return out

    def _analytic(self, centre: float):
        """f as an analytic function near `centre` (picks a side for each |u|)."""
        signs = tuple(
            1 if float(sp.re(arg.subs(x, centre).evalf())) >= 0 else -1
            for arg in self._abs_args
        )
        if signs not in self._branches:
            swaps = {sp.Abs(u): s * u for u, s in zip(self._abs_args, signs)}
            self._branches[signs] = _vectorised(self.expr.subs(swaps))
        return self._branches[signs]

    @cached_property
    def singularities(self) -> np.ndarray:
        """Complex points (within about 12 of the origin) where f isn't analytic."""
        suspects = list(self._abs_args)
        for node in sp.preorder_traversal(self.expr.rewrite(sp.cos).replace(sp.tan, lambda u: sp.sin(u) / sp.cos(u))):
            if isinstance(node, sp.Pow) and not (node.exp.is_integer and node.exp.is_nonnegative):
                if node.base.has(x):
                    suspects.append(node.base)
            elif isinstance(node, sp.log):
                suspects.append(node.args[0])
            elif isinstance(node, sp.atan):
                suspects.append(node.args[0] ** 2 + 1)
            elif isinstance(node, (sp.asin, sp.acos)):
                suspects.append(node.args[0] ** 2 - 1)
            elif isinstance(node, sp.tanh):
                suspects.append(sp.cosh(node.args[0]))
            elif isinstance(node, (sp.tan, sp.sec)):
                suspects.append(sp.cos(node.args[0]))
            elif isinstance(node, (sp.cot, sp.csc)):
                suspects.append(sp.sin(node.args[0]))
        found: list[complex] = []
        for suspect in dict.fromkeys(suspects):
            on_abs = suspect in self._abs_args
            for root in _complex_roots(suspect):
                new = all(abs(root - other) > 1e-3 for other in found)
                if new and ((on_abs and abs(root.imag) < 1e-6) or self._singular_at(root)):
                    found.append(root)
        return np.array(found, dtype=complex)

    def _singular_at(self, z0: complex) -> bool:
        values = np.asarray(self._analytic(z0.real)(z0 + 1e-2 * _CIRCLE), dtype=complex)
        if not np.isfinite(values).all():
            return True
        spectrum = np.abs(np.fft.fft(values)) / SAMPLES
        return spectrum[SAMPLES // 2:].max() > 1e-6 * max(spectrum.max(), 1e-12)

    def radius(self, centre: float) -> float:
        """Radius of convergence of the Taylor series about `centre`."""
        if len(self.singularities) == 0:
            return np.inf
        return float(np.abs(self.singularities - centre).min())

    def taylor(self, centre: float, degree: int) -> np.ndarray | None:
        """Coefficients c_0..c_degree about `centre`, or None if there's no series there."""
        limit = self.radius(centre)
        if limit < 1e-3:
            return None
        r = min(0.7 * limit, 3.0)
        values = np.asarray(self._analytic(centre)(centre + r * _CIRCLE), dtype=complex)
        if not np.isfinite(values).all():
            return None
        k = np.arange(degree + 1)
        coefs = (np.fft.fft(values)[: degree + 1] / SAMPLES).real
        coefs[np.abs(coefs) < 1e-14 * max(np.abs(values).max(), 1e-300)] = 0.0
        return coefs / r**k


def _complex_roots(expr: sp.Expr) -> list[complex]:
    """Roots near the origin: exact-ish for polynomials, Newton's method otherwise."""
    expr = sp.sympify(expr)
    if expr.is_polynomial(x):
        coefs = [complex(c) for c in sp.Poly(expr, x).all_coeffs()]
        return [complex(r) for r in np.roots(coefs)]
    g, dg = _vectorised(expr), _vectorised(sp.diff(expr, x))
    side = np.linspace(-12, 12, 41) + 0.013
    z = (side[:, None] + 1j * side[None, :]).ravel()
    with np.errstate(all="ignore"):
        for _ in range(40):
            z = z - g(z) / dg(z)
        good = np.isfinite(z) & (np.abs(g(z)) < 1e-10) & (np.abs(z) < 14)
    roots: list[complex] = []
    for root in z[good]:
        if all(abs(root - r) > 1e-4 for r in roots):
            roots.append(complex(root))
    return roots


def polynomial(coefs: np.ndarray, centre: float, values: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.polynomial.polynomial.polyval(np.asarray(values) - centre, coefs)


# ---- Writing a polynomial the way a teacher would -------------------------

def number(value: float, digits: int = 3) -> str:
    text = f"{value:.{digits}g}"
    if "e" in text:
        mantissa, exponent = text.split("e")
        return rf"{mantissa} \times 10^{{{int(exponent)}}}"
    return text


def _as_fraction(c: float, largest: int, tolerance: float = 1e-9) -> Fraction | None:
    f = Fraction(c).limit_denominator(largest)
    return f if abs(float(f) - c) <= tolerance * max(abs(c), 1e-3) else None


def exact_latex(value: float, tolerance: float = 1e-9) -> str:
    """A number as a simple fraction, possibly over pi or pi^2, else a decimal."""
    for power, symbol in enumerate(("", r"\pi", r"\pi^{2}")):
        f = _as_fraction(value * np.pi**power, 60, tolerance)
        if f is not None and f != 0:
            below = (str(f.denominator) if f.denominator > 1 else "") + symbol
            sign = "-" if f < 0 else ""
            return sign + (rf"\frac{{{abs(f.numerator)}}}{{{below}}}" if below else str(abs(f.numerator)))
    return number(value)


def series_latex(coefs: np.ndarray, centre: float, max_terms: int = 5) -> str:
    """Taylor polynomial as LaTeX, choosing fractions, factorials or decimals."""
    head = [(k, c) for k, c in enumerate(coefs[:9])]
    exact = all(_as_fraction(c, 5000) is not None for c in coefs)
    simple = all(_as_fraction(c, 40) is not None for _, c in head)
    scaled = [c * factorial(k) for k, c in head]
    factorials = all(abs(m - round(m)) < 1e-6 and abs(m) < 9.5 for m in scaled)

    base = "x" if centre == 0 else f"(x {'-' if centre > 0 else '+'} {number(abs(centre))})"

    def term(k: int, c: float) -> str:
        c = abs(c)
        power = "" if k == 0 else base if k == 1 else f"{base}^{{{k}}}"
        if not simple and factorials and k >= 2:
            m = round(c * factorial(k))
            return rf"\frac{{{'' if m == 1 else m}{power}}}{{{k}!}}"
        f = _as_fraction(c, 5000) if exact else None
        if f is None:
            return number(c) + power
        if f.denominator == 1:
            return power if f == 1 and power else f"{f.numerator}{power}"
        top = power if f.numerator == 1 and power else f"{f.numerator}{power}"
        return rf"\frac{{{top}}}{{{f.denominator}}}"

    terms = [(k, c) for k, c in enumerate(coefs) if c != 0]
    if not terms:
        return "0"
    gap = len(terms) > max_terms
    shown = terms[: max_terms - 1] + terms[-1:] if gap else terms
    out = ""
    for i, (k, c) in enumerate(shown):
        sign = "-" if c < 0 else "+"
        if gap and i == len(shown) - 1:
            out += r" + \cdots"
        out += (f" {sign} " if out else ("-" if c < 0 else "")) + term(k, c)
    return out
