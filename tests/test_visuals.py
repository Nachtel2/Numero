"""The maths shown by the Fourier, limit, vector and matrix visuals."""
import numpy as np
import pytest
import sympy as sp

from mathaide.analysis import exact_latex, x
from mathaide.request import RequestError
from mathaide.visuals.fourier import Fourier
from mathaide.visuals.limit import Limit
from mathaide.visuals.matrices import Matrices, part_way
from mathaide.visuals.vectors import Vectors


def settle(visual):
    for _ in range(300):
        visual.step(1 / 60)
    return visual


@pytest.mark.parametrize("params, cos, sin", [
    (dict(wave="square"), lambda n: 0 * n, lambda n: np.where(n % 2, 4 / (np.pi * n), 0)),
    (dict(wave="sawtooth"), lambda n: 0 * n, lambda n: 2 * (-1.0)**(n + 1) / (np.pi * n)),
    (dict(wave="triangle"), lambda n: np.where(n % 2, 8 / (np.pi * n)**2, 0), lambda n: 0 * n),
    (dict(function=x**2, interval=(-1, 1)), lambda n: 4 * (-1.0)**n / (np.pi * n)**2, lambda n: 0 * n),
    (dict(function=x, interval=(0, 2)), lambda n: 0 * n, lambda n: -2 / (np.pi * n)),
])
def test_fourier_coefficients(params, cos, sin):
    f = Fourier(params)
    n = np.arange(1, 21)
    assert np.allclose(f.cos[1:21], cos(n), atol=1e-4)
    assert np.allclose(f.sin[1:21], sin(n), atol=1e-4)


def test_fourier_circles_end_at_the_partial_sum():
    f = settle(Fourier(dict(wave="sawtooth", terms=7)))
    t = 0.8
    size, phase = np.hypot(f.cos, f.sin)[1:8], np.arctan2(f.cos, f.sin)[1:8]
    assert np.sum(size * np.sin(np.arange(1, 8) * t + phase)) == pytest.approx(f.partial_sum(t)[0])


def test_fourier_formula_and_bad_functions():
    assert Fourier(dict(wave="square", terms=3)).formulas()[1] == \
        r"S_{3}(x) = \frac{4}{\pi}\sin(x) + \frac{4}{3\pi}\sin(3x)"
    with pytest.raises(RequestError):
        Fourier(dict(function=sp.log(x)))


INF = float("inf")


@pytest.mark.parametrize("expr, at, value", [
    (sp.sin(x) / x, 0, 1), ((1 - sp.cos(x)) / x**2, 0, 0.5), ((x**2 - 1) / (x - 1), 1, 2),
    (1 / x**2, 0, INF), (1 / x, 0, None), (sp.Abs(x) / x, 0, None), (sp.sin(1 / x), 0, None),
    (x * sp.sin(1 / x), 0, 0), ((1 + 1 / x)**x, INF, np.e), (sp.exp(x), -INF, 0), (sp.sin(x), INF, None),
    (sp.tan(x), float(sp.pi / 2), None), (sp.log(x), INF, INF),
])
def test_limits(expr, at, value):
    got = Limit(dict(function=expr, at=at)).value
    assert got == (pytest.approx(value, abs=1e-6) if value is not None else None)


def test_one_sided_limit():
    assert Limit(dict(function=1 / x, at=0, side="right")).value == INF
    assert Limit(dict(function=sp.Abs(x) / x, at=0, side="left")).value == -1


def test_delta_keeps_f_within_epsilon():
    limit = Limit(dict(function=x**2, at=2, epsilon=0.5))
    assert limit.reach(0.5) == pytest.approx(4.5**0.5 - 2, abs=2e-3)
    assert Limit(dict(function=1 / x, at=INF)).reach(0.1) == pytest.approx(10, rel=1e-2)


def test_vectors():
    v = Vectors(dict(vectors=[(1, 2), (3, -1)], operation="dot"))
    assert "= 1" in v.formulas()[1][0]
    assert "span the plane" in Vectors(dict(vectors=[(1, 2), (3, -1)])).readout()[-1]
    assert "only span a line" in Vectors(dict(vectors=[(1, 2), (2, 4)])).readout()[-1]


def test_matrix_facts():
    m = Matrices(dict(matrices=[((2, 1), (1, 2))], vectors=[(1, 0)]))
    assert [round(l, 9) for l, _ in m.eigenpairs()] == [3, 1]
    assert np.allclose(m.total() @ m.vector.target, (2, 1))
    assert Matrices(dict(matrices=[((0, -1), (1, 0))])).eigenpairs() == []
    assert len(Matrices(dict(matrices=[((1, 1), (0, 1))])).eigenpairs()) == 1


def test_product_applies_the_right_matrix_first():
    a, b = ((1, 1), (0, 1)), ((0, -1), (1, 0))
    m = settle(Matrices(dict(matrices=[a, b])))
    assert np.allclose(m.total(), np.array(a) @ np.array(b))
    assert np.allclose(m.current(), m.total())
    m.progress.value = 1.0
    assert np.allclose(m.current(), b)


@pytest.mark.parametrize("m", [((0, -1), (1, 0)), ((2, 1), (1, 2)), ((1, 2), (2, 4)), ((-1, 0), (0, 1)), ((-1, 0), (0, -1))])
def test_part_way_starts_and_ends_right(m):
    m = np.array(m, float)
    assert np.allclose(part_way(m, 0), np.eye(2))
    assert np.allclose(part_way(m, 1), m)
    if np.linalg.det(m) > 0:
        assert np.linalg.det(part_way(m, 0.5)) > 0


def test_exact_numbers():
    assert exact_latex(4 / np.pi) == r"\frac{4}{\pi}"
    assert exact_latex(0.5) == r"\frac{1}{2}"
    assert exact_latex(8 / np.pi**2) == r"\frac{8}{\pi^{2}}"


@pytest.mark.parametrize("axis", [(0, 0, 1), (1, 0, 0), (1, 2, 2)])
@pytest.mark.parametrize("degrees", [30, -100, 180])
def test_turning_part_way_in_space(axis, degrees):
    from scipy.spatial.transform import Rotation
    from mathaide.visuals.spaces import part_way as in_space
    turn = np.radians(degrees) * np.array(axis) / np.linalg.norm(axis)
    m = Rotation.from_rotvec(turn).as_matrix()
    assert np.allclose(in_space(m, 0), np.eye(3)) and np.allclose(in_space(m, 1), m)
    half = in_space(m, 0.5)
    assert np.allclose(half @ half, m)  # halfway is half the turn, not a squash


@pytest.mark.parametrize("m", [np.ones((3, 3)), np.diag([1, 1, -1]), [[1, 0, 1], [0, 1, 1]], [[1, 0], [0, 1], [1, 1]], [[2]]])
def test_part_way_in_space_ends_at_the_matrix(m):
    from mathaide.visuals.spaces import part_way as in_space
    m = np.array(m, float)
    assert np.allclose(in_space(m, 1)[:m.shape[0], :m.shape[1]], m)
    assert np.allclose(in_space(m, 1)[m.shape[0]:, :m.shape[1]], 0)
