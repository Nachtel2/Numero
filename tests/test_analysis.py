import numpy as np
import pytest
import sympy as sp

from mathaide.analysis import Function, polynomial, series_latex, x


@pytest.mark.parametrize("expr, centre", [
    (sp.sin(x), 0), (sp.exp(x), 1), (sp.log(x), 1), (1 / (1 - x), 0), (1 / (1 + x**2), 0.5),
    (sp.sqrt(1 + x), 0), (sp.tan(x), 0.3), (sp.exp(-x**2), 0), (sp.atan(x), 0), (x**3 - x, 2),
])
def test_coefficients_match_sympy(expr, centre):
    got = Function(expr).taylor(centre, 8)
    want = [float(sp.diff(expr, x, k).subs(x, centre) / sp.factorial(k)) for k in range(9)]
    assert np.allclose(got, want, atol=1e-8, rtol=1e-8)


def test_removable_singularity_and_nearby():
    f = Function(sp.sin(x) / x)
    assert f.radius(0) == np.inf
    assert np.allclose(f.taylor(0, 4), [1, 0, -1 / 6, 0, 1 / 120])
    assert np.allclose(f.taylor(1e-4, 4), [1, 0, -1 / 6, 0, 1 / 120], atol=1e-3)
    assert f(0.0)[0] == pytest.approx(1)


@pytest.mark.parametrize("expr, centre, radius", [
    (sp.sin(x), 3, np.inf), (sp.log(x), 2, 2), (1 / (1 + x**2), 0, 1), (1 / (1 + x**2), 1, 2**0.5),
    (sp.tan(x), 0, np.pi / 2), (sp.atan(x), 0, 1), (sp.exp(1 / x), 1, 1), (sp.Abs(x), 2, 2),
    (sp.tanh(x), 0, np.pi / 2), (sp.exp(x) / (1 + sp.exp(x)), 0, np.pi),
])
def test_radius_of_convergence(expr, centre, radius):
    assert Function(expr).radius(centre) == pytest.approx(radius, abs=1e-4)


def test_no_series_at_a_singularity():
    assert Function(sp.log(x)).taylor(0, 5) is None


def test_polynomial_evaluates_about_centre():
    assert polynomial(np.array([1.0, 2.0]), 3.0, np.array([4.0]))[0] == 3


@pytest.mark.parametrize("expr, centre, degree, latex", [
    (sp.sin(x), 0, 5, r"x - \frac{x^{3}}{3!} + \frac{x^{5}}{5!}"),
    (1 / (1 - x), 0, 2, "1 + x + x^{2}"),
    (sp.log(x), 1, 3, r"(x - 1) - \frac{(x - 1)^{2}}{2} + \frac{(x - 1)^{3}}{3}"),
])
def test_written_form(expr, centre, degree, latex):
    assert series_latex(Function(expr).taylor(centre, 20)[: degree + 1], centre) == latex


@pytest.mark.parametrize("expr, jumps", [
    (sp.Abs(x) / x, 1), (sp.tan(x), 4), (1 / x, 1), (sp.atan(1 / x), 1),
    (sp.sin(x), 0), (sp.tanh(200 * x), 0), (x**3, 0), (sp.sin(x) / x, 0),
])
def test_graph_breaks_only_at_real_jumps(expr, jumps):
    for low, high in ((-6, 6), (-6.1, 6)):  # with and without 0 falling exactly halfway
        xs, ys = Function(expr).sampled(np.linspace(low, high, 800), 0.3)
        gaps = np.diff(np.concatenate([[0], ~np.isfinite(ys)]).astype(int)) == 1
        assert gaps.sum() == jumps
        assert np.all(np.diff(xs) >= 0)
