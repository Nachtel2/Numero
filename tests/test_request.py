import pytest
import sympy as sp

from mathaide.analysis import x
from mathaide.request import RequestError, parse


@pytest.mark.parametrize("text, kind, params", [
    ("taylor series of sin x at 0, degree 5", "taylor", dict(function=sp.sin(x), at=0, degree=5)),
    ("Show me the Taylor series for e^x centered at 1 to order 7", "taylor", dict(function=sp.exp(x), at=1, degree=7)),
    ("Can you give me a 9th degree Maclaurin polynomial of cosine of x?", "taylor", dict(function=sp.cos(x), degree=9)),
    ("taylor of 1/(1+x^2) around 0.5 with the error", "taylor", dict(function=1 / (1 + x**2), at=0.5, error=True)),
    ("taylor series of the natural log of x around x = 2", "taylor", dict(function=sp.log(x), at=2)),
    ("tangent line of x squared at 1", "tangent", dict(function=x**2, at=1)),
    ("derivative of x sin x at pi/2", "tangent", dict(function=x * sp.sin(x), at=float(sp.pi / 2))),
    ("riemann sum of x^2 from 0 to 3 with 12 rectangles", "riemann", dict(function=x**2, interval=(0, 3), count=12)),
    ("area under sqrt(x) between 1 and 4 using right endpoints", "riemann", dict(function=sp.sqrt(x), interval=(1, 4), rule="right")),
    ("plot e to the x minus 1", "plot", dict(function=sp.exp(x) - 1)),
    ("degree 9", None, dict(degree=9)),
    ("center at -1", None, dict(at=-1)),
    ("hide the error", None, dict(error=False)),
    ("sin(2x)", None, dict(function=sp.sin(2 * x))),
    ("taylor of tan x", "taylor", dict(function=sp.tan(x))),
    ("fourier series of a square wave with 5 terms", "fourier", dict(wave="square", terms=5)),
    ("show me a sawtooth wave", "fourier", dict(wave="sawtooth")),
    ("fourier series of x^2 from -1 to 1", "fourier", dict(function=x**2, interval=(-1, 1))),
    ("fourier of |x| using the first 4 harmonics".replace("|x|", "abs(x)"), "fourier", dict(function=sp.Abs(x), terms=4)),
    ("triangle wave with period 4", "fourier", dict(wave="triangle", interval=(-2, 2))),
    ("12 terms", None, dict(terms=12)),
    ("limit of sin(x)/x as x approaches 0", "limit", dict(function=sp.sin(x) / x, at=0)),
    ("the limit of 1/x as x goes to 0 from the right", "limit", dict(function=1 / x, at=0, side="right")),
    ("limit of (1+1/x)^x as x goes to infinity", "limit", dict(function=(1 + 1 / x)**x, at=float("inf"))),
    ("limit of e^x as x -> -infinity", "limit", dict(function=sp.exp(x), at=float("-inf"))),
    ("limit of tan x at pi/2 with epsilon 0.1", "limit", dict(function=sp.tan(x), at=float(sp.pi / 2), epsilon=0.1)),
    ("epsilon 0.2", None, dict(epsilon=0.2)),
    ("vector (3, 2)", "vector", dict(vectors=[(3, 2)])),
    ("add the vectors (1,2) and (3,-1)", "vector", dict(vectors=[(1, 2), (3, -1)], operation="combine")),
    ("vectors 1 2 and 3 minus 1", "vector", dict(vectors=[(1, 2), (3, -1)])),
    ("dot product of (1, 2) and (3, 1/2)", "vector", dict(vectors=[(1, 2), (3, 0.5)], operation="dot")),
    ("(1, 0) and (0, 1)", None, dict(vectors=[(1, 0), (0, 1)])),
    ("matrix [[1, 2], [3, 4]]", "matrix", dict(matrices=[((1, 2), (3, 4))])),
    ("matrix [1 2; 3 -4]", "matrix", dict(matrices=[((1, 2), (3, -4))])),
    ("matrix 1 2 3 4", "matrix", dict(matrices=[((1, 2), (3, 4))])),
    ("matrix [[1,1],[0,1]] times vector (2, 3)", "matrix", dict(matrices=[((1, 1), (0, 1))], vectors=[(2, 3)])),
    ("multiply matrices [[1,2],[3,4]] and [[0,1],[1,0]]", "matrix", dict(matrices=[((1, 2), (3, 4)), ((0, 1), (1, 0))])),
    ("rotate 90 degrees", "matrix", dict(matrices=[((0, -1), (1, 0))])),
    ("rotate by 90 degrees clockwise", "matrix", dict(matrices=[((0, 1), (-1, 0))])),
    ("rotation matrix of pi/2", "matrix", dict(matrices=[((0, -1), (1, 0))])),
    ("shear by 1/2", "matrix", dict(matrices=[((1, 0.5), (0, 1))])),
    ("reflection over y = x", "matrix", dict(matrices=[((0, 1), (1, 0))])),
    ("reflect over the y axis", "matrix", dict(matrices=[((-1, 0), (0, 1))])),
    ("eigenvectors of [[2,1],[1,2]]", "matrix", dict(matrices=[((2, 1), (1, 2))], eigen=True)),
    ("hide the eigenvectors", "matrix", dict(eigen=False)),
])
def test_requests(text, kind, params):
    got = parse(text)
    assert got.kind == kind
    assert set(got.params) == set(params)
    for key, value in params.items():
        assert got.params[key] == (pytest.approx(value) if isinstance(value, float) else value), key


@pytest.mark.parametrize("text", ["", "hello there", "taylor of __import__('os')", "taylor of 1/0", "plot sin(",
                                  "matrix [[1,2],[3]]", "a 4 by 4 matrix", "matrix 1 2 3"])
def test_refuses_nonsense(text):
    with pytest.raises(RequestError):
        parse(text)
