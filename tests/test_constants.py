"""i, e, pi, tau and the golden ratio, wherever a number or some maths can go."""
import numpy as np
import pytest
import sympy as sp

from mathaide.analysis import x
from mathaide.graphs import t, w
from mathaide.request import RequestError, parse
from mathaide.stage import Stage
from mathaide.voice.spoken import is_request, tidy


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def ask(stage, *requests):
    stage.window = None
    stage.clear()
    stage.setup()
    for request in requests:
        stage.message = ""
        stage.submit(request)
        for _ in range(30):
            stage.update_mobjects(1 / 30)
        assert not stage.message, (request, stage.message)
    return stage.visual


@pytest.mark.parametrize("request_, number", [
    ("i", 1j), ("what is i", 1j), ("show me i", 1j), ("plot i", 1j), ("imaginary unit", 1j), ("2i", 2j), ("-i", -1j), ("i^2", -1), ("i squared", -1), ("i cubed", -1j), ("1/i", -1j), ("one over i", -1j), ("sqrt(-1)", 1j), ("√(-4)", 2j), ("the square root of negative one", 1j),
    ("square root of minus 9", 3j), ("e^(i pi)", -1), ("e to the i pi", -1), ("e^i pi", -1), ("e^(iπ)", -1), ("e to the minus i pi over 2", -1j), ("e^(i tau)", 1), ("e^(2 pi i / 3)", np.exp(2j * np.pi / 3)), ("(1+i)^2", 2j), ("(2+3i)/(1-i)", -0.5 + 2.5j), ("i e", np.e * 1j), ("pi + i e", np.pi + np.e * 1j),
    ("euler's identity", -1), ("3 plus 2 i", 3 + 2j)])
def test_numbers_with_i(request_, number):
    found = parse(request_)
    assert found.kind == "complex" and found.params["numbers"] == [pytest.approx(number, abs=1e-9)]


@pytest.mark.parametrize("request_, path", [
    ("e^(ix)", (sp.cos(t), sp.sin(t))), ("plot e^ix", (sp.cos(t), sp.sin(t))), ("e to the i x", (sp.cos(t), sp.sin(t))), ("e^(iθ)", (sp.cos(t), sp.sin(t))), ("e^(it)", (sp.cos(t), sp.sin(t))), ("euler's formula", (sp.cos(t), sp.sin(t))),
    ("cos x + i sin x", (sp.cos(t), sp.sin(t))), ("2 e^(-3 i x)", (2 * sp.cos(3 * t), -2 * sp.sin(3 * t))), ("x + i x^2", (t, t**2)), ("e^(2 pi i x)", (sp.cos(2 * sp.pi * t), sp.sin(2 * sp.pi * t))), ("e^(x/5 + 2ix)", (sp.exp(t / 5) * sp.cos(2 * t), sp.exp(t / 5) * sp.sin(2 * t)))])
def test_curves_with_i(stage, request_, path):
    found = parse(request_)
    assert found.kind == "parametric" and all(sp.simplify(a - b) == 0 for a, b in zip(found.params["path"], path))
    assert ask(stage, request_).kind == "parametric"


@pytest.mark.parametrize("request_, map_", [("i z", sp.I * w), ("f(z) = iz", sp.I * w), ("multiply by i", sp.I * w), ("multiplying by 1 + i", None), ("e^(i z)", sp.exp(sp.I * w)), ("z^2 + i", w**2 + sp.I)])
def test_functions_with_i(request_, map_):
    found = parse(request_)
    assert found.kind == "complex" and (map_ is None or found.params["map"] == map_)


@pytest.mark.parametrize("request_, function", [("plot (i x)^2", -x**2), ("plot sin(tau x)", sp.sin(2 * sp.pi * x)), ("y = e", sp.E), ("plot e", sp.E), ("y = pi", sp.pi), ("y = 3", 3), ("plot e^(tau x)", sp.exp(2 * sp.pi * x)), ("plot 2^(x/e)", 2 ** (x / sp.E)), ("plot x √2", sp.sqrt(2) * x)])
def test_real_functions(request_, function):
    found = parse(request_)
    assert found.kind == "plot" and sp.simplify(found.params["function"] - function) == 0


@pytest.mark.parametrize("request_, point", [("what is e", np.e), ("euler's number", np.e), ("show me pi", np.pi), ("tau", 2 * np.pi), ("the golden ratio", (1 + 5**0.5) / 2), ("φ", (1 + 5**0.5) / 2)])
def test_constants_on_their_own(request_, point):
    found = parse(request_)
    assert found.kind == "numberline" and found.params["points"] == [pytest.approx(point)]


def test_constants_as_sizes(stage):
    assert parse("vectors (e, 1) and (0, pi)").params["vectors"] == [pytest.approx((np.e, 1)), pytest.approx((0, np.pi))]
    assert np.allclose(parse("matrix [[e, 0], [0, sqrt(2)]]").params["matrices"][0], [[np.e, 0], [0, 2**0.5]])
    assert np.allclose(parse("matrix [[sqrt(3)/2, -1/2], [1/2, sqrt(3)/2]]").params["matrices"][0], [[3**0.5 / 2, -0.5], [0.5, 3**0.5 / 2]])
    assert ask(stage, "circle with radius e").sizes()["radius"] == pytest.approx(np.e, abs=1e-6)
    assert ask(stage, "circle", "set the radius to e").sizes()["radius"] == pytest.approx(np.e, abs=1e-6)
    assert ask(stage, "circle with radius pi / 2").sizes()["radius"] == pytest.approx(np.pi / 2, abs=1e-6)


@pytest.mark.parametrize("request_, why", [("matrix [[0, -i], [i, 0]]", "real numbers"), ("vector (1, i)", "real numbers"), ("taylor series of e^(ix)", "real numbers"), ("derivative of e^(ix)", "real numbers"), ("fourier series of x + i", "real numbers"), ("x^i", "i in it")])
def test_never_quietly_dropped(request_, why):
    with pytest.raises(RequestError, match=why):
        parse(request_)


@pytest.mark.parametrize("request_, kind", [("i want a sine wave", None), ("can i see a parabola", None), ("i need a circle", "shape"), ("what if i plot x^2 - i mean x^3", None), ("the thing i said", None), ("vector field -y i + x j", "field"), ("2i + 3j", None), ("julia set with c = i", "fractal"), ("i'd like to see the derivative of x^2", "tangent"),
                                           ("polar r = theta", "polar"), ("venn diagram of a e i and i o u", "venn"), ("bar graph of a 5, e 3, i 4", "data")])
def test_somebody_talking(request_, kind):
    try:
        found = parse(request_)
    except RequestError:
        assert kind is None
        return
    assert found.kind != "complex" and "path" not in found.params and (kind is None or found.kind == kind)


@pytest.mark.parametrize("heard, meant", [("E to the eye pie.", "e to the i pi"), ("Oiler's formula", "euler's formula"), ("cosine x plus eye sine x", "cosine x plus i sine x"), ("3 plus 2 eye", None), ("eye squared", "i squared")])
def test_mishearings(heard, meant):
    assert meant is None or tidy(heard) == meant


@pytest.mark.parametrize("said, request_", [("E to the I X.", True), ("e to the i pi", True), ("cosine x plus i sine x", True), ("i squared", True), ("three plus two i", True), ("one over i", True), ("and then i think it goes up", False), ("so two i think is right", False), ("i said that before", False)])
def test_let_through_or_not(said, request_):
    assert is_request(tidy(said)) is request_
