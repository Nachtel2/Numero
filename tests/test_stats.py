"""Statistics: the numbers, the wording, and what the visuals do with both."""
import numpy as np
import pytest
from scipy import stats as st

from mathaide.request import RequestError, parse
from mathaide.stage import Stage
from mathaide.stats import DISTRIBUTIONS, correlated, line_of_fit, modes, quartiles
from mathaide.visuals import VISUALS, examples_for, visual_for

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def shared():
    return Stage(camera_config=dict(resolution=(320, 180)))


@pytest.fixture
def stage(shared):
    shared.clear()
    shared.setup()
    return shared


def ask(stage, *requests, frames=3):
    for request in requests:
        stage.submit(request)
        for _ in range(frames):
            stage.update_mobjects(1 / 30)
    return stage.visual


# ---- Numbers ----------------------------------------------------------------

def test_quartiles_leave_out_the_middle_value():
    assert quartiles([1, 2, 3, 4, 5, 6, 7]) == (2, 4, 6)
    assert quartiles([1, 2, 3, 4, 5, 6, 7, 8]) == (2.5, 4.5, 6.5)
    assert quartiles([5]) == (5, 5, 5)


def test_modes():
    assert modes([1, 2, 2, 3]) == [2] and modes([1, 1, 2, 2]) == [1, 2] and modes([1, 2, 3]) == []


@pytest.mark.parametrize("n", [3, 10, 80])
def test_line_of_fit_matches_scipy(n):
    xs, ys = rng.normal(size=(2, n)) * 4 + 2
    ours, theirs = line_of_fit(xs, ys), st.linregress(xs, ys)
    assert np.allclose(ours, (theirs.slope, theirs.intercept, theirs.rvalue))


@pytest.mark.parametrize("r", [-1, -0.7, 0, 0.35, 1])
@pytest.mark.parametrize("n", [3, 40, 200])
def test_made_up_points_have_the_correlation_asked_for(r, n):
    assert line_of_fit(*correlated(r, n).T)[2] == pytest.approx(r, abs=1e-6)


@pytest.mark.parametrize("numbers", ["2, 4, 4, 4, 5, 5, 7, 9", "3, 9", "-1, 0.5, 7, 7"])
def test_standard_deviation(stage, numbers):
    v = np.array([float(n) for n in numbers.split(", ")])
    visual = ask(stage, f"standard deviation of {numbers}")
    assert visual.deviation(visual.numbers) == pytest.approx(v.std())
    ask(stage, "use the sample standard deviation")
    assert visual.deviation(visual.numbers) == pytest.approx(v.std(ddof=1))


def test_standard_deviation_of_powers(stage):
    visual = ask(stage, "standard deviation between x^n points")
    assert np.array_equal(visual.numbers, np.arange(1, 6) ** 2)
    ask(stage, "set n to 3")
    assert np.array_equal(visual.numbers, np.arange(1, 6) ** 3)
    ask(stage, "use 8 points")
    assert np.array_equal(visual.numbers, np.arange(1, 9) ** 3)
    ask(stage, "undo", "undo")
    assert np.array_equal(visual.numbers, np.arange(1, 6) ** 2)
    ask(stage, "sin x")
    assert stage.visual.chart == "spread" and np.allclose(stage.visual.numbers, np.sin(np.arange(1, 6)))


CHANCES = [
    ("normal distribution with mean 100 and standard deviation 15 between 85 and 130", st.norm(100, 15).cdf(130) - st.norm(100, 15).cdf(85)),
    ("normal distribution within 2 standard deviations", 0.9545), ("top 5% of the normal distribution", 0.05), ("z score of 1.5", st.norm.cdf(1.5)),
    ("the middle 90 percent of the normal distribution", 0.9), ("binomial distribution with n = 20 and p = 0.3, at most 4", st.binom(20, 0.3).cdf(4)),
    ("probability of at least 7 heads in 10 coin flips", st.binom(10, 0.5).sf(6)), ("probability of 3 heads in 10 flips", st.binom(10, 0.5).pmf(3)),
    ("probability of fewer than 3 heads in 8 flips", st.binom(8, 0.5).cdf(2)), ("probability of more than 3 heads in 8 flips", st.binom(8, 0.5).sf(3)),
    ("poisson distribution with rate 3 between 2 and 4", st.poisson(3).cdf(4) - st.poisson(3).cdf(1)), ("exponential distribution with rate 2 above 1", np.exp(-2)),
    ("uniform distribution from 2 to 6 below 3", 0.25), ("chi squared distribution with 5 degrees of freedom above 11.07", 0.05),
    ("t distribution with 10 degrees of freedom above 1.812", 0.05), ("geometric distribution with p = 0.25 below 2", st.geom(0.25).cdf(1)),
]


@pytest.mark.parametrize("request_, chance", CHANCES)
def test_shaded_chance(stage, request_, chance):
    visual = ask(stage, request_)
    assert visual.kind == "distribution", stage.message
    assert visual.chance() == pytest.approx(chance, abs=2e-4)


@pytest.mark.parametrize("name", DISTRIBUTIONS)
def test_every_distribution_adds_up_to_one(name):
    d = DISTRIBUTIONS[name]
    made = d.make(**{k: s.value for k, s in d.settings.items()})
    if d.discrete:
        assert made.pmf(np.arange(0, 200)).sum() == pytest.approx(1)
    else:
        assert made.cdf(made.ppf(0.3)) == pytest.approx(0.3)


@pytest.mark.parametrize("tails, p", [("left", st.norm.cdf(1.7)), ("right", st.norm.sf(1.7)), ("both", 2 * st.norm.sf(1.7))])
def test_p_value(stage, tails, p):
    visual = ask(stage, "hypothesis test with z = 1.7", {"both": "two tailed", "left": "left tailed", "right": "one tailed"}[tails])
    assert visual.tails.value == tails and visual.p_value() == pytest.approx(p)


def test_power_is_alpha_when_nothing_is_going_on(stage):
    visual = ask(stage, "hypothesis test")
    assert visual.power() == pytest.approx(0.05)
    ask(stage, "make the effect 2.8")
    assert visual.power() == pytest.approx(0.8, abs=0.005)


def test_bayes(stage):
    visual = ask(stage, "bayes theorem", "set the prevalence to 1%", "make the sensitivity 99%", "make the false positive rate 5%")
    assert visual.answer() == pytest.approx(0.01 * 0.99 / (0.01 * 0.99 + 0.99 * 0.05))
    assert visual.people(visual.shares()).sum() == 1000


@pytest.mark.parametrize("what", ["skewed", "uniform", "humps", "dice"])
def test_sample_means_spread_as_predicted(stage, what):
    visual = visual_for("sampling", {"about": "means"})(dict(about="means", what=what, n=12))
    visual.step(0)
    assert visual.means.std() == pytest.approx(visual.error(), rel=0.06)


def test_confidence_intervals_catch_the_mean_as_often_as_they_say():
    visual = visual_for("sampling", {"about": "intervals"})(dict(about="intervals", level=80, n=6, trials=100))
    hits = []
    for seed in range(60):
        visual.play(np.random.default_rng(seed))
        hits.append(visual.caught(100).mean())
    assert np.mean(hits) == pytest.approx(0.8, abs=0.02)


@pytest.mark.parametrize("dice", [1, 2, 3])
def test_dice_chances(stage, dice):
    visual = ask(stage, f"roll {dice} dice")
    visual.step(0)
    totals = np.array(np.meshgrid(*[np.arange(1, 7)] * dice)).sum(axis=0).ravel()
    assert np.allclose(visual.chance, [np.mean(totals == s) for s in visual.sums])


# ---- Wording ----------------------------------------------------------------

REQUESTS = [
    ("bar graph", "data", dict(chart="bars")), ("a bar chart of apples 5, oranges 3 and bananas 7", "data", dict(names=["Apples", "Oranges", "Bananas"], values=[5, 3, 7])),
    ("bar graph with 5 apples, 3 oranges and 7 bananas", "data", dict(names=["Apples", "Oranges", "Bananas"], values=[5, 3, 7])),
    ("pie chart of 10 20 and 30", "data", dict(chart="pie", values=[10, 20, 30])), ("histogram with 12 bins", "data", dict(chart="histogram", bins=12)),
    ("five number summary", "data", dict(chart="box")), ("what does standard deviation mean", "data", dict(chart="spread")), ("variance", "data", dict(chart="spread", view="squares")),
    ("the median of 3, 5 and 10", "data", dict(chart="dots", values=[3, 5, 10])), ("standard deviation of x^2 points from 1 to 6", "data", dict(over=(1, 6))),
    ("scatter plot", "scatter", {}), ("line of best fit through (1,2), (2,3), (3,5)", "scatter", dict(pairs=[(1, 2), (2, 3), (3, 5)])), ("strong negative correlation", "scatter", dict(r=-0.9)),
    ("show me a bell curve", "distribution", dict(name="normal")), ("the 68 95 99.7 rule", "distribution", dict(rule=True)), ("student's t distribution", "distribution", dict(name="t")),
    ("central limit theorem", "sampling", dict(about="means")), ("law of large numbers", "sampling", dict(about="flips")), ("roll two dice", "sampling", dict(about="dice", dice=2)),
    ("99% confidence interval", "sampling", dict(about="intervals", level=99)), ("t-test", "test", {}), ("p-value", "test", {}), ("bayes' theorem", "bayes", {}),
]


@pytest.mark.parametrize("words, kind, params", REQUESTS)
def test_requests(words, kind, params):
    found = parse(words)
    assert found.kind == kind
    assert {k: found.params.get(k) for k in params} == params


@pytest.mark.parametrize("words, kind", [
    ("taylor series of the bell curve", "taylor"), ("integral of the bell curve", "riemann"), ("line graph of x^2", "plot"), ("a box", "shape"), ("mean value theorem", None),
    ("limit of sin x over x", "limit"), ("draw a cube", "shape"), ("plot sin x", "plot"), ("tangent line to x^2", "tangent"), ("average rate of change of x^2", "plot"),
])
def test_other_topics_stay_theirs(words, kind):
    try:
        found = parse(words).kind
    except RequestError:
        found = None
    assert found == kind or (found is None and kind == "plot")


@pytest.mark.parametrize("words", ["stem and leaf plot", "venn diagram", "show me a random walk"])
def test_says_what_it_cannot_draw(words):
    with pytest.raises(RequestError, match="can't"):
        parse(words)


EDITS = [
    ("make the third bar 12", [7, 4, 12, 3, 6]), ("set apples to 10", [10, 4, 9, 3, 6]), ("double the largest", [7, 4, 18, 3, 6]), ("add 4 pears", [7, 4, 9, 3, 6, 4]),
    ("remove grapes", [7, 4, 9, 6]), ("sort them", [3, 4, 6, 7, 9]), ("sort from biggest to smallest", [9, 7, 6, 4, 3]), ("add 3 to every value", [10, 7, 12, 6, 9]),
    ("make apples 5 and bananas 8", [5, 8, 9, 3, 6]), ("change apples to 3 then remove grapes", [3, 4, 9, 6]), ("double apples and bananas", [14, 8, 9, 3, 6]),
    ("what about 3, 5, 8, 2", [3, 5, 8, 2]), ("remove the 9", [7, 4, 3, 6]), ("raise cherries by 2", [7, 4, 11, 3, 6]), ("halve everything", [3.5, 2, 4.5, 1.5, 3]),
    ("make the last one negative 2", [7, 4, 9, 3, -2]), ("change the 9 to a 2", [7, 4, 2, 3, 6]),
]


@pytest.mark.parametrize("words, expected", EDITS)
def test_editing_data(stage, words, expected):
    visual = ask(stage, "bar graph", words)
    assert stage.visual is visual and visual.numbers.tolist() == expected, stage.message
    assert not visual.names or len(visual.names) == len(expected)
    ask(stage, "undo")
    assert visual.numbers.tolist() == [7, 4, 9, 3, 6]


def test_refused_changes_leave_the_data_alone(stage):
    visual = ask(stage, "pie chart", "make rent negative 5")
    assert "0 or more" in stage.message and visual.numbers[0] == 900
    ask(stage, "bar graph", "make the ninth bar 3")
    assert "only 5" in stage.message
    ask(stage, "standard deviation of x^2", "make the third point 7")
    assert "function" in stage.message


def test_the_same_numbers_in_another_chart(stage):
    ask(stage, "bar graph of 4 8 15 16 23 42")
    for chart, words in (("pie", "show it as a pie chart"), ("line", "now a line graph"), ("spread", "show me the standard deviation"), ("box", "a box plot"), ("dots", "the mean of these")):
        visual = ask(stage, words)
        assert visual.chart == chart and visual.numbers.tolist() == [4, 8, 15, 16, 23, 42]


def test_a_new_chart_brings_its_own_example(stage):
    assert len(ask(stage, "bar graph", "show me a histogram").numbers) == 80


@pytest.mark.parametrize("start, words, setting, value", [
    ("histogram", "use 20 bins", "bins", 20), ("scatter plot", "set r to 0.3", "r", 0.3), ("scatter plot", "100 points", "count", 100),
    ("central limit theorem", "set the sample size to 30", "n", 30), ("central limit theorem", "2000 samples", "trials", 2000), ("roll two dice", "add another die", "dice", 3),
    ("roll two dice", "roll it 2000 times", "trials", 2000), ("law of large numbers", "make the coin unfair", "p", 0.7), ("confidence interval", "99%", "level", 99),
    ("hypothesis test", "use alpha 0.01", "alpha", 0.01), ("bayes theorem", "set the prevalence to 1%", "prior", 0.01),
])
def test_turning_the_controls(stage, start, words, setting, value):
    visual = ask(stage, start)
    before = getattr(visual, setting).target
    ask(stage, words)
    assert stage.visual is visual and getattr(visual, setting).target == pytest.approx(value), stage.message
    ask(stage, "undo")
    assert getattr(visual, setting).target == pytest.approx(before)


@pytest.mark.parametrize("words, low, high", [("within 2 standard deviations", 80, 120), ("shade between 85 and 95", 85, 95), ("the middle 50%", 93.2551, 106.7449)])
def test_shading(stage, words, low, high):
    visual = ask(stage, "normal distribution with mean 100 and standard deviation 10", words)
    assert (visual.low, visual.high) == pytest.approx((low, high), abs=1e-3)


def test_shading_in_standard_deviations_follows_the_curve(stage):
    visual = ask(stage, "normal distribution", "set the mean to 50", "make sigma 4")
    assert (visual.low, visual.high) == (46, 54)


# ---- Looking and dragging ---------------------------------------------------

@pytest.mark.parametrize("chart", ["bar graph", "line graph", "box plot", "mean", "standard deviation", "scatter plot", "normal distribution", "binomial distribution", "hypothesis test"])
def test_dragging_and_undoing(stage, chart):
    visual = ask(stage, chart, frames=60)
    grips = visual.grips[0]
    spot = np.array([*grips.spots[0], 0.0])
    before = visual.snapshot()[1], [c.target for c in visual.controls if hasattr(c, "target")]
    stage.on_mouse_press(spot, 1, 0)
    assert stage.dragging is grips
    stage.on_mouse_drag(spot + [0.4, 0.5, 0], np.array([0.4, 0.5, 0]), 1, 0)
    stage.update_mobjects(1 / 30)
    stage.on_mouse_release(spot, 1, 0)

    def same(a, b):
        return np.array_equal(np.ravel(np.array(a[0], object)), np.ravel(np.array(b[0], object))) if not isinstance(a[0], tuple) or len(a[0]) != 2 else np.array_equal(a[0][0], b[0][0])
    now = visual.snapshot()[1], [c.target for c in visual.controls if hasattr(c, "target")]
    assert not same(before, now) or before[1] != now[1]
    ask(stage, "undo")
    after = visual.snapshot()[1], [c.target for c in visual.controls if hasattr(c, "target")]
    assert same(before, after) and before[1] == after[1]


@pytest.mark.parametrize("kind", ["data", "scatter", "distribution", "sampling", "test", "bayes"])
def test_examples_stay_inside_the_picture(kind):
    """Nothing pokes out of the plot, whatever is shown and while it's moving."""
    for example in VISUALS[kind].examples:
        visual = visual_for(kind, example)(example)
        for dt in [0.05] * 12 + [0.5] * 6:
            visual.step(dt)
        plane = visual.plane
        for piece in [*visual.under, *visual.over]:
            points = piece.get_points()
            assert np.isfinite(points).all()
            if len(points):
                assert points[:, 0].min() > plane.left - 0.2 and points[:, 0].max() < plane.right + 0.2, (example, visual.title)
                assert points[:, 1].min() > plane.bottom - 0.2 and points[:, 1].max() < plane.top + 0.2, (example, visual.title)


def test_view_follows_data_that_outgrows_it(stage):
    visual = ask(stage, "bar graph", "make the third bar 300", frames=90)
    assert visual.plane.y1 > 300
    ask(stage, "make the third bar 5", frames=90)
    assert visual.plane.y1 < 20


def test_examples_fit_their_chart():
    for chart in ("bars", "line", "pie", "histogram", "dots", "box", "spread"):
        assert all(e["chart"] == chart for e in examples_for("data", {"chart": chart}))


@pytest.mark.parametrize("words", [
    "normal distribution with standard deviation -1", "binomial distribution with p = 3", "binomial distribution with n = 2.5", "correlation of 4", "roll 50 dice", "pie chart of -1 and 4",
    "uniform distribution from 5 to 5", "histogram with 900 bins", "confidence interval with 5% confidence",
])
def test_impossible_requests_are_explained(stage, words):
    ask(stage, words)
    assert stage.message and "went wrong" not in stage.message


@pytest.mark.parametrize("words", ["bar graph of 5", "standard deviation of 4 4 4 4", "histogram of 3 3 3", "box plot of 1 2", "pie chart of 0 5", "mean of 1000000 and 1", "scatter plot (1,1) (1,5)",
                                   "bar graph of 0 0 0", "binomial distribution with p = 0", "binomial distribution with p = 1", "chi squared distribution with 1 degree of freedom",
                                   "t distribution with 1 degree of freedom", "normal distribution with standard deviation 0.01", "binomial distribution with n = 1000"])
def test_awkward_data_still_draws(stage, words):
    visual = ask(stage, words, frames=20)
    assert visual is not None and not stage.message
