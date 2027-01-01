"""Machine learning: the arithmetic, the wording and the pictures."""
import json
from itertools import product

import numpy as np
import pytest

from mathaide import learning as ml
from mathaide.request import RequestError, parse
from mathaide.stage import Stage
from mathaide.visuals.learning import LEARNING
from mathaide.voice.spoken import is_request, tidy


@pytest.fixture(scope="module")
def stage():
    return Stage(camera_config=dict(resolution=(480, 270)))


def run(stage, seconds):
    for _ in range(int(seconds * 30)):
        stage.update_mobjects(1 / 30)
    return stage.visual


def ask(stage, *requests, seconds=1.0, fails=False):
    stage.window = None
    stage.clear()
    stage.setup()
    for k, request in enumerate(requests):
        stage.message = ""
        stage.submit(request)
        run(stage, seconds)
        assert bool(stage.message) == (fails and k == len(requests) - 1), (request, stage.message)
    return stage.visual


# ---- The arithmetic ---------------------------------------------------------

def measured(loss, p):
    """Slopes found by nudging each number, to check the clever way against."""
    out = np.zeros_like(p)
    for i in np.ndindex(p.shape):
        was = p[i]
        p[i] = was + 1e-6
        up = loss()
        p[i] = was - 1e-6
        out[i], p[i] = (up - loss()) / 2e-6, was
    return out


@pytest.mark.parametrize("sizes, act", [((2, 4, 3, 1), "tanh"), ((2, 4, 1), "sigmoid"), ((2, 5, 1), "relu"), ((2, 1), "tanh"), ((2, 4, 3), "tanh")])
def test_backpropagation(sizes, act):
    net, (spots, which) = ml.Net(sizes, act), ml.points("moons")
    targets = which if sizes[-1] == 1 else np.eye(3)[np.arange(len(spots)) % 3]
    dw, db = net.slopes(spots, targets)
    for p, found in zip(net.params(), [*dw, *db]):
        assert np.allclose(measured(lambda: net.loss(spots, targets), p), found, atol=1e-7)


@pytest.mark.parametrize("cell", ["plain", "lstm"])
def test_backpropagation_through_time(cell):
    net = ml.Speller("hello", 4, cell)
    for p, found in zip(net.params(), net.slopes()[1]):
        assert np.allclose(measured(lambda: net.slopes()[0], p), found, atol=1e-7)


@pytest.mark.parametrize("data, act", product(("circles", "corners", "moons", "spiral", "blobs"), ("tanh", "relu", "sigmoid")))
def test_the_usual_network_learns(data, act):
    net, (spots, which) = ml.Net((2, 4, 4, 1), act, 1), ml.points(data)
    net.train(spots, which, 2500)
    assert ((net.forward(spots)[-1][:, 0] > 0.5) == which).mean() > 0.97


@pytest.mark.parametrize("word, cell", product(("hello", "banana", "mississippi", "ab", "aaaa"), ("plain", "lstm")))
def test_spelling(word, cell):
    net = ml.Speller(word, 6, cell)
    net.train(200)
    assert "".join(net.letters[int(p.argmax())] for *_, p in net.run()) == word[1:]


@pytest.mark.parametrize("name", ["few", "and", "or", "xor"])
def test_perceptron(name):
    spots, which = ml.points(name)
    w, b = np.array([-0.5, 0.7]), 0.35
    for k in range(300):
        if (made := ml.perceptron_step(w, b, spots, which, 0.2, k)) is None:
            break
        w, b, _ = made
    assert (made is None) == (name != "xor")


def test_hopfield_remembers():
    pictures = [ml.picture_of(n) for n in "ACT"]
    w = ml.store(pictures)
    assert np.allclose(w, w.T) and not np.diag(w).any() and all(ml.holds(w, p) for p in pictures)
    s = np.array(ml.noisy(pictures[0], 0.2, 0), float)
    assert (s != pictures[0]).sum() == 16
    before = ml.energy(w, s)
    for i in np.concatenate([np.random.default_rng([0, k]).permutation(81) for k in range(5)]):
        s[i] = np.sign(w[i] @ s) or s[i]
        now = ml.energy(w, s)
        assert now <= before + 1e-9  # it only ever goes down
        before = now
    assert (s == pictures[0]).all()
    alike = [ml.picture_of(n) for n in "ABC"]
    assert not all(ml.holds(ml.store(alike), p) for p in alike) and all(ml.holds(ml.store(alike, "projection"), p) for p in alike)


@pytest.mark.parametrize("name, stride, pad", product(("upright", "level", "outline", "blur"), (1, 2, 3), (0, 1, 2)))
def test_convolution(name, stride, pad):
    from scipy.signal import correlate2d
    image = np.array(ml.eight_by_eight("R"))
    wanted = correlate2d(np.pad(image, pad), ml.FILTERS[name], "valid")[::stride, ::stride] / (9 if name == "blur" else 1)
    assert np.allclose(ml.convolve(image, name, stride, pad), wanted)


@pytest.mark.parametrize("groups, k", product((1, 3, 6), (1, 3, 8)))
def test_clusters_only_get_tighter(groups, k):
    spots = ml.crowds(groups, 0)
    rounds = ml.cluster(spots, spots[:k])
    sizes = [ml.spread(spots, *r) for r in rounds]
    assert all(b <= a + 1e-9 for a, b in zip(sizes, sizes[1:]))


# ---- Requests ---------------------------------------------------------------

READS = [line.split(" | ") for line in """
multi-layer perceptron | about=mlp
show me a neural network | about=mlp
mlp with 3 hidden layers | about=mlp layers=3
a neural network with 3 inputs, 2 hidden layers of 5 neurons and 2 outputs | about=mlp inputs=3 layers=2 neurons=5 outputs=2
neural network with 4 inputs, 2 hidden layers of 6 and 3 outputs | inputs=4 layers=2 neurons=6 outputs=3
neural network with layers 4, 6, 6 and 3 | inputs=4 hidden=(6, 6) outputs=3
a 3-4-4-2 network | inputs=3 hidden=(4, 4) outputs=2
neural network with hidden layers of 5, 3 and 2 | hidden=(5, 3, 2) inputs=None
deep neural network | hidden=(5, 5, 5, 5)
relu network on the spiral | about=mlp act=relu data=spiral
neural network learning xor | about=mlp data=xor
show me backpropagation | about=mlp pulse=back
what does a forward pass look like | about=mlp pulse=forward
logistic regression | about=mlp hidden=()
autoencoder | about=mlp hidden=(4, 2, 4)
perceptron | about=perceptron data=None
a single neuron | about=perceptron
xor perceptron | about=perceptron data=xor
perceptron learning the and gate | about=perceptron data=and
RNNs | about=rnn cell=plain
show me a recurrent neural network | about=rnn cell=None
rnn that spells banana | about=rnn word=banana
an LSTM with 8 memory units | about=rnn cell=lstm n=8
vanishing gradients | about=rnn cell=plain
hopfield | about=hopfield pictures=None
a hopfield network | about=hopfield
hopfield network storing a, b and c | about=hopfield pictures=('A', 'B', 'C')
hopfield network that remembers heart, ring and plus | pictures=('heart', 'ring', 'plus')
hopfield network with 30% noise | noise=30
associative memory | about=hopfield
gradient descent | about=descent height=None
gradient descent on x^2 + 3y^2 | about=descent height=x**2+3*y**2
gradient descent with momentum in a valley | about=descent method=momentum land=valley
gradient descent with a learning rate of 0.5 | rate=0.5
convolution | about=convolution
how does a CNN work | about=convolution
max pooling | about=convolution kernel=max stride=None
edge detection | about=convolution kernel=outline
k-means | about=kmeans
k means clustering with 4 clusters | about=kmeans k=4
activation functions | about=activation f=None
relu | about=activation f=relu
plot the sigmoid function | about=activation f=sigmoid
""".strip().split("\n")]


@pytest.mark.parametrize("request_, wanted", READS, ids=[r for r, _ in READS])
def test_reading(request_, wanted):
    found = parse(request_)
    assert found.kind == "learning"
    import re
    for key, value in re.findall(r"(\w+)=((?:\([^)]*\))|\S+)", wanted):
        assert str(found.params.get(key)).replace(" ", "") == value.replace(" ", ""), key


@pytest.mark.parametrize("request_, kind", [
    ("gradient field of x^2 + y^2", "field"), ("plot tanh(x)", "plot"), ("derivative of x^2", "tangent"), ("linear regression", "scatter"), ("line of best fit", "scatter"), ("complete graph with 6 nodes", "counting"), ("tree diagram", "counting"),
    ("matrix [[1,2],[3,4]]", "matrix"), ("split 5 people into 2 groups", "counting"), ("a circle", "shape"), ("normal distribution", "distribution"), ("slope field", "slopes"), ("a saddle", "surface")])
def test_left_alone(request_, kind):
    assert parse(request_).kind == kind


@pytest.mark.parametrize("request_, why", [("neural network with 12 inputs", "1 to 10"), ("neural network with 9 hidden layers", "up to 5"), ("neural network with 2 hidden layers of 50 neurons", "1 to 8"), ("transformer", "can't show transformer yet"), ("decision tree", "yet"),
                                           ("rnn that spells supercalifragilistic", "2 to 12"), ("rnn with 30 units", "1 to 10"), ("k-means with 12 clusters", "1 to 8"), ("hopfield network with 80% noise", "0 to 50"), ("convolution with stride 7", "1 to 3")])
def test_refused_plainly(stage, request_, why):
    assert ask(stage, request_, fails=True, seconds=0.1) is None and why in stage.message


FOLLOW = [
    ("mlp", "3 hidden layers", lambda v: v.hidden == (4, 4, 4)), ("mlp", "add a hidden layer", lambda v: v.hidden == (4, 4, 4)), ("mlp", "remove a layer", lambda v: v.hidden == (4,)), ("mlp", "6 neurons", lambda v: v.hidden == (6, 6)),
    ("mlp", "add a neuron to the second layer", lambda v: v.hidden == (4, 5)), ("mlp", "remove 2 neurons from the last layer", lambda v: v.hidden == (4, 2)), ("mlp", "make the first layer 7", lambda v: v.hidden == (7, 4)), ("mlp", "remove the first layer", lambda v: v.hidden == (4,)),
    ("mlp", "make the hidden layers 5, 3 and 2", lambda v: v.hidden == (5, 3, 2)), ("mlp", "3 inputs", lambda v: v.inputs == 3 and not v.has_map()), ("mlp", "add an output", lambda v: v.outputs == 2), ("neural network with 3 inputs", "learn the spiral", lambda v: v.has_map() and v.o["data"].value == "spiral"),
    ("mlp", "use relu", lambda v: v.net.act == "relu"), ("mlp", "try the moons", lambda v: v.learnt == "moons"), ("mlp", "xor", lambda v: v.learnt == "corners"), ("mlp", "show me the forward pass", lambda v: v.pulse == "forward"), ("backpropagation", "back to training", lambda v: v.pulse is None),
    ("mlp", "train it again", lambda v: v.seed == 2), ("mlp", "pause", lambda v: not v.playing), ("mlp", "feed in (0.5, -0.2)", lambda v: np.allclose(v.probe, (0.5, -0.2))), ("mlp", "what does neuron 2 in layer 1 do", lambda v: v.picked == (1, 1)), ("mlp", "highlight the third neuron in the second layer", lambda v: v.picked == (2, 2)),
    ("mlp", "double the learning rate", lambda v: np.isclose(v.rate, 0.06)), ("mlp", "highlight the decision boundary", lambda v: len(v.markup.items) == 1), ("mlp", "highlight the neurons", lambda v: len(v.markup.items) == 1),
    ("perceptron", "xor", lambda v: v.learnt == "xor"), ("perceptron", "try the and gate", lambda v: v.learnt == "and"), ("perceptron", "try again", lambda v: v.start != (-0.5, 0.7, 0.35)), ("perceptron", "set the learning rate to 0.5", lambda v: v.rate.target == 0.5), ("perceptron", "remove all the points", lambda v: not len(v.spots_)),
    ("rnn", "use the word numero", lambda v: v.word == "numero"), ("rnn", "make it spell banana", lambda v: v.word == "banana"), ("rnn", "lstm", lambda v: v.net.cell == "lstm"), ("rnn", "show it as a loop", lambda v: v.folded()), ("rnn", "add 2 memory units", lambda v: v.net.size == 8), ("rnn", "go to letter 3", lambda v: int(v.t.target) == 2),
    ("lstm", "a plain rnn", lambda v: v.net.cell == "plain"), ("rnn", "start again", lambda v: v.seed == 1),
    ("hopfield network", "store the letter a", lambda v: [n for n, _ in v.pictures] == list("XOTA")), ("hopfield network", "forget o", lambda v: [n for n, _ in v.pictures] == list("XT")), ("hopfield network", "add another", lambda v: len(v.pictures) == 4), ("hopfield network", "remove the last one", lambda v: len(v.pictures) == 2),
    ("hopfield network", "recall t", lambda v: v.target == 2), ("hopfield network", "30% noise", lambda v: v.noised == 30), ("hopfield network", "use the projection rule", lambda v: v.ruled == "projection"), ("hopfield network", "hide the connections", lambda v: v.o["joins"].value is False),
    ("hopfield network", "remember this", lambda v: v.pictures[-1][0] == "yours 1"), ("hopfield network", "start from random pixels", lambda v: v.seed == 1), ("hopfield network", "clear the grid", lambda v: (v.s == -1).all()), ("hopfield network", "again", lambda v: v.seed == 1),
    ("gradient descent", "use momentum", lambda v: v.o["method"].value == "momentum"), ("gradient descent", "learning rate 1", lambda v: v.rate.target == 1), ("gradient descent", "start at (2, 1)", lambda v: v.start == (2, 1)), ("gradient descent", "try the valley", lambda v: v.o["land"].value == "valley"),
    ("gradient descent on x^4 - 3x^2 + x", "start at 2", lambda v: v.start[0] == 2), ("gradient descent on x^2 + y^2", "show the saddle", lambda v: v.height is None and v.o["land"].value == "saddle"), ("gradient descent", "go to step 10", lambda v: v.t.target == 10),
    ("convolution", "stride 2", lambda v: len(v.out) == 3), ("convolution", "add padding", lambda v: len(v.out) == 8), ("convolution", "blur", lambda v: v.o["kernel"].value == "blur"), ("convolution", "use the letter r", lambda v: v.image == ml.eight_by_eight("R")), ("convolution", "max pooling", lambda v: v.filter_size() == 2),
    ("k-means", "5 clusters", lambda v: len(v.starts) == 5), ("k-means", "add another centre", lambda v: len(v.starts) == 4), ("k-means", "again", lambda v: v.seed == 1), ("k-means", "new points", lambda v: v.data_seed == 1), ("k-means", "4 groups", lambda v: v.v("groups") == 4),
    ("mlp", "make it deeper", lambda v: v.hidden == (4, 4, 4)), ("mlp", "shallower", lambda v: v.hidden == (4,)), ("mlp", "make it a bit wider", lambda v: v.hidden == (5, 5)), ("mlp", "give it 3 more neurons", lambda v: v.hidden == (7, 7)), ("mlp", "make every layer 3 neurons", lambda v: v.hidden == (3, 3)),
    ("mlp", "add a neuron to each layer", lambda v: v.hidden == (5, 5)), ("mlp", "change the data to spirals", lambda v: v.learnt == "spiral"), ("mlp", "make it learn faster", lambda v: v.rate > 0.04), ("mlp", "slower", lambda v: v.rate < 0.03), ("mlp", "what does the output look like", lambda v: v.picked is None),
    ("perceptron", "mix them up", lambda v: v.learnt == "overlap" and v.o["data"].value in v.o["data"].options.values()), ("perceptron", "make it impossible", lambda v: v.learnt == "overlap"), ("rnn", "next letter", lambda v: int(v.t.target) == 1 and not v.playing), ("rnn", "last letter", lambda v: int(v.t.target) == v.steps() - 1),
    ("rnn", "slower", lambda v: v.pace < 1), ("k-means", "speed it up", lambda v: v.pace > 1), ("convolution", "make it go faster", lambda v: v.pace > 1), ("convolution with padding 1", "no padding", lambda v: v.v("pad") == 0), ("k-means", "next round", lambda v: int(v.t.target) == 1),
    ("hopfield network", "flip more pixels", lambda v: v.noised == 30), ("hopfield network", "no noise", lambda v: v.noised == 0), ("hopfield network", "add a heart", lambda v: v.pictures[-1][0] == "heart"), ("hopfield network", "less noise", lambda v: v.noised == 10),
    ("sigmoid", "relu", lambda v: v.o["f"].value == "relu"), ("sigmoid", "hide the slope", lambda v: v.o["slope"].value is False), ("sigmoid", "set z to -2", lambda v: v.z.target == -2),
]


@pytest.mark.parametrize("first, then, right", FOLLOW, ids=[f"{a}; {b}" for a, b, _ in FOLLOW])
def test_follow_ups(stage, first, then, right):
    visual = ask(stage, first, then, seconds=0.2)
    assert visual.kind == "learning" and right(visual)


# ---- The pictures -----------------------------------------------------------

@pytest.mark.parametrize("about", LEARNING)
def test_whole_range(about):
    """Every slider at both ends with every option: everything drawn is finite, and inside the frame unless it can be moved out."""
    cls = LEARNING[about]
    lows, highs = {d[0]: d[3] for d in cls.dials}, {d[0]: d[4] for d in cls.dials}
    choices = [[(o[0], v) for v in o[2].values()] for o in cls.options if o[0] != "motion"]
    for sizes in ({}, lows, highs):
        for chosen in product(*choices):
            settings = {"about": about} | sizes | dict(chosen)
            visual = cls(settings)
            for _ in range(25):
                visual.step(1 / 12)
            drawn = [m.get_points() for m in visual.over[:-1] if len(m.get_points())]
            assert drawn and all(np.isfinite(p).all() for p in drawn), settings
            if about in ("descent", "activation"):
                continue
            points, plane = np.concatenate(drawn), visual.plane
            assert points[:, 0].min() > plane.left - 0.05 and points[:, 0].max() < plane.right + 0.05, settings
            assert points[:, 1].min() > plane.bottom - 0.05 and points[:, 1].max() < plane.top + 0.05, settings


@pytest.mark.parametrize("about", LEARNING)
def test_notes_stay_clear_of_the_text_box(about):
    for settings in ({"about": about}, {"about": about, "cell": "lstm"} if about == "rnn" else {"about": about}):
        visual = LEARNING[about](settings)
        for _ in range(30):
            visual.step(1 / 12)
        points = visual.notes.get_points()
        assert points[:, 1].min() > -3.62, about


@pytest.mark.parametrize("count", range(1, 9))
def test_stored_pictures_dont_overlap(count):
    visual = LEARNING["hopfield"]({"about": "hopfield", "pictures": tuple("ACTXOLHZ"[:count])})
    tiles = [(a, a + 9 * s, b - 0.5, b + 9 * s) for a, b, s in visual.tiles()]
    for i, (a, b, c, d) in enumerate(tiles):
        assert b < visual.EDGE and d < 9.1 and c > 3.7
        assert not any(a < f and e < b and c < h and g < d for e, f, g, h in tiles[i + 1:])


def at(visual, x, y):
    return np.array([*visual.plane.to_screen(x, y)[0], 0.0])


def click(stage, x, y):
    point = at(stage.visual, x, y)
    stage.on_mouse_press(point, 1, 0)
    stage.on_mouse_release(point, 1, 0)
    run(stage, 0.1)


def drag(stage, start, end):
    a, b = at(stage.visual, *start), at(stage.visual, *end)
    stage.on_mouse_press(a, 1, 0)
    for k in range(1, 9):
        stage.on_mouse_drag(a + (b - a) * k / 8, (b - a) / 8, 1, 0)
        stage.update_mobjects(1 / 30)
    stage.on_mouse_release(b, 1, 0)
    run(stage, 0.1)


def undo(stage):
    stage.submit("undo")
    run(stage, 0.1)
    assert not stage.message


def test_clicking_a_network(stage):
    visual = ask(stage, "mlp", "pause")
    click(stage, *visual.spots()[1][2])
    assert visual.picked == (1, 2)
    undo(stage)
    assert visual.picked is None
    click(stage, *visual.to_map((-0.5, -0.5)))
    assert np.allclose(visual.probe, -0.5, atol=0.02)
    drag(stage, visual.to_map(visual.probe), visual.to_map((0.4, 0.2)))
    assert np.allclose(visual.probe, (0.4, 0.2), atol=0.03)
    undo(stage)
    assert np.allclose(visual.probe, -0.5, atol=0.02)
    stage.submit("3 inputs")
    run(stage, 0.1)
    before = visual.probe[1]
    click(stage, *visual.spots()[0][1])
    assert visual.probe[1] * before < 0


def test_undo_brings_back_what_was_learned(stage):
    visual = ask(stage, "mlp", "pause", seconds=3)
    spots, which = ml.points(visual.learnt)
    was, rounds = visual.net.loss(spots, which), visual.net.rounds
    assert rounds > 200 and was < 0.1
    stage.submit("add a hidden layer")
    run(stage, 0.1)
    assert visual.net.rounds == 0 and visual.net.loss(spots, which) > 0.3
    undo(stage)
    assert visual.hidden == (4, 4) and visual.net.rounds == rounds and np.isclose(visual.net.loss(spots, which), was)


def test_training_stops_by_itself(stage):
    visual = ask(stage, "mlp")
    visual.net.rounds = visual.enough
    drawings = run(stage, 4).drawings
    run(stage, 1)
    assert visual.drawings == drawings  # nothing left to do, so nothing is redrawn


def test_perceptron_points(stage):
    visual = ask(stage, "perceptron", "pause")
    count = len(visual.spots_)
    place = visual.to_map((-0.9, 0.85))
    for blue, more in ((1, 1), (0, 1), (None, 0)):  # blue, then yellow, then gone
        click(stage, *place)
        assert len(visual.spots_) == count + more and (blue is None or visual.which[-1] == blue)
    undo(stage)
    assert len(visual.spots_) == count + 1
    drag(stage, place, visual.to_map((0.5, -0.8)))
    assert np.allclose(visual.spots_[-1], (0.5, -0.8), atol=0.03)


def test_perceptron_finishes_or_gives_up(stage):
    assert ask(stage, "perceptron", seconds=12).wrong() == 0 and "all 18 right" in stage.visual.readout()[0]
    visual = ask(stage, "xor perceptron", seconds=46)
    assert visual.wrong() and "no straight line" in visual.readout()[0]


def test_hopfield_by_hand(stage):
    visual = ask(stage, "hopfield network", seconds=7)
    assert visual.settled and visual.match() == (0, 1) and "remembered X" in visual.readout()[1]
    assert all(b <= a + 1e-9 for a, b in zip(visual.energies, visual.energies[1:]))
    drag(stage, (0.5, 0.5), (4.5, 0.5))
    assert (visual.s[72:77] == 1).all()
    run(stage, 7)
    assert visual.match() == (0, 1)  # mended
    left, low, size = visual.tiles()[2]
    click(stage, left + size, low + size)
    assert visual.target == 2
    run(stage, 7)
    assert visual.match() == (2, 1)


def test_rnn_columns(stage):
    visual = ask(stage, "rnn", seconds=3)
    assert "right" in visual.readout()[-1]
    click(stage, visual.columns()[1], 2.0)
    assert int(visual.t.target) == 1 and not visual.playing and "after “he”" in visual.readout()[0]


def test_descent_by_hand(stage):
    visual = ask(stage, "gradient descent", "pause")
    drag(stage, visual.start, (3.0, -1.5))
    assert np.allclose(visual.start, (3.0, -1.5), atol=0.05) and np.linalg.norm(visual.path[-1]) < 0.05
    undo(stage)
    assert visual.start == (-4.0, 1.9)
    assert "flies off" in " ".join(ask(stage, "gradient descent in a valley", "learning rate 1.5", "go to step 3").readout())


@pytest.mark.parametrize("request_", ["gradient descent on x^4 - 3x^2 + x", "gradient descent on x^4 + y^4", "gradient descent on 5x^2 + y^2", "gradient descent with two dips and momentum", "gradient descent on sin(x) + x^2/10"])
def test_descent_starts_with_a_rate_that_works(stage, request_):
    visual = ask(stage, request_, seconds=0.1)
    assert len(visual.path) == ml.STEPS + 1 and visual.level(*visual.path[-1]) < visual.level(*visual.path[0])


def test_convolution_and_clusters_by_hand(stage):
    visual = ask(stage, "convolution", "pause")
    click(stage, 0.5, 7.5)
    assert visual.image[0][0] == 1
    undo(stage)
    assert visual.image[0][0] == 0
    visual = ask(stage, "k-means", "pause", seconds=0.1)
    drag(stage, visual.moment()[1][0], (4.0, 2.0))
    assert np.allclose(visual.starts[0], (4, 2), atol=0.05)
    undo(stage)
    assert not np.allclose(visual.starts[0], (4, 2), atol=0.05)


@pytest.mark.parametrize("requests", [["mlp", "add a neuron to the second layer", "pause"], ["neural network with layers 3, 5 and 2", "pause"], ["backpropagation", "pause"], ["xor perceptron", "pause"], ["lstm that spells banana", "as a loop", "slower", "pause"], ["hopfield network", "store the letter a", "clear the grid", "remember this", "pause"],
                                      ["gradient descent on x^4 + y^2", "start at (1, 2)", "pause"], ["convolution", "use the letter r", "stride 2", "pause"], ["k-means with 5 clusters", "again", "pause"], ["relu", "hide the slope"]], ids=lambda r: r[0])
def test_saving(stage, requests):
    before = ask(stage, *requests, seconds=1.5)
    after = stage.unpacked(json.loads(json.dumps(stage.packed())))[0][0].visual
    for _ in range(60):
        before.step(1 / 20)
        after.step(1 / 20)
    assert type(after) is type(before) and after.title == before.title and after.readout() == before.readout()
    for one, other in zip(before.mobjects, after.mobjects, strict=True):
        a, b = one.get_points(), other.get_points()
        assert a.shape == b.shape and (not len(a) or np.abs(a - b).max() < 0.02)


def test_another_goes_round(stage):
    seen = set()
    ask(stage, "show me some machine learning", seconds=0.1)
    for _ in range(8):
        seen.add(stage.visual.about)
        stage.submit("another example")
        run(stage, 0.1)
        assert not stage.message
    assert seen == set(LEARNING)


@pytest.mark.parametrize("heard, meant", [
    ("Show me a hop field network.", "show me a hopfield network"), ("Multi-layer perception.", "multi-layer perceptron"), ("show me an R.N.N.", "show me an rnn"), ("Gradient dissent", "gradient descent"), ("K means clustering", "k-means clustering"), ("neuro network", "neural network"),
    ("X or perceptron", "xor perceptron"), ("back propagation", "backpropagation"), ("the perception of depth", "the perception of depth"), ("it really works", "it really works")])
def test_mishearings(heard, meant):
    assert tidy(heard) == meant


@pytest.mark.parametrize("said", ["multi-layer perceptron", "show me a hopfield network", "gradient descent", "add a neuron to the second layer", "train it again", "recall t", "store the letter x", "k-means", "what does neuron 2 in layer 1 do"])
def test_let_through(said):
    assert is_request(tidy(said))


def test_max_pooling_moves_two_at_a_time(stage):
    assert ask(stage, "max pooling", seconds=0.1).out.shape == (4, 4) and ask(stage, "max pooling with stride 1", seconds=0.1).out.shape == (7, 7)


def test_speed_can_be_undone(stage):
    visual = ask(stage, "k-means", "slower", seconds=0.1)
    slow = visual.t.seconds
    undo(stage)
    assert visual.pace == 1 and visual.t.seconds < slow


def test_impossible_sizes_change_nothing(stage):
    visual = ask(stage, "mlp", "add 9 neurons to the first layer", fails=True, seconds=0.1)
    assert visual.hidden == (4, 4)
    with pytest.raises(RequestError):
        LEARNING["hopfield"]({"about": "hopfield", "pictures": tuple("ABCDEFGHI")})
