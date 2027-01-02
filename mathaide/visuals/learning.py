"""Machine learning: small networks that really learn, drawn while they do it.

One colour code throughout: blue is positive (or "yes"), yellow is negative (or "no"), and the
stronger the colour, or the thicker the line, the bigger the number. Red things can be dragged.
To add one, subclass Learning and list it in LEARNING at the bottom.
"""
from __future__ import annotations

import re

import contourpy
import numpy as np
import sympy as sp

from mathaide import learning as ml, style
from mathaide.analysis import number, x as X
from mathaide.edits import N as NUM
from mathaide.graphs import y as Y
from mathaide.growing import NTH
from mathaide.knobs import Knob
from mathaide.linked import Variable
from mathaide.pieces import EasedPoint, Fill, Slider, Stroke, arrow, circle, corners, join, rectangle, text
from mathaide.request import RequestError
from mathaide.visuals.chance import set_slider
from mathaide.visuals.charts import flat_plane_ratio
from mathaide.visuals.counting import LAYERS, Counting, Sheet, Tap, wrapped
from mathaide.visuals.graphs import Runner

MOTION = ("motion", "motion", {"play": True, "pause": False}, True,
          ((r"(?:pause|stop|freeze|hold)(?: (?:it|there|moving|the motion|training|learning|the training))?", False, "paused"),
           (r"(?:play|resume|start|go|animate|continue|carry on|keep (?:going|training|learning)|train|learn)(?: (?:it|the motion|training|learning|the network))?", True, "playing")))


# ---- Many shapes at once, without a loop for each ---------------------------

def many(points) -> np.ndarray:
    """One path through a stack of closed outlines, each given by the same number of corners: (n, m, 2)."""
    points = np.asarray(points, float)
    if not len(points):
        return np.zeros((0, 3))
    n, m, _ = points.shape
    out = np.zeros((n, 2 * m, 3))
    out[:, 0:-1:2, :2] = points
    out[:, 1:-2:2, :2] = (points[:, :-1] + points[:, 1:]) / 2
    out[:, -1, :2] = points[:, -1]  # manim's "pen up" marker
    return out.reshape(-1, 3)[:-1]


def boxes(edges) -> np.ndarray:
    """Rectangles from rows of (left, right, bottom, top)."""
    a, b, c, d = np.asarray(edges, float).reshape(-1, 4).T
    return many(np.stack([np.column_stack(p) for p in ((a, c), (b, c), (b, d), (a, d), (a, c))], axis=1))


DISC = circle((0, 0), 1.0)[:, :2]


def discs(rows) -> np.ndarray:
    """Circles from rows of (x, y, radius)."""
    rows = np.asarray(rows, float).reshape(-1, 3)
    if not len(rows):
        return np.zeros((0, 3))
    out = np.zeros((len(rows), len(DISC) + 1, 3))
    out[:, :-1, :2] = rows[:, None, :2] + rows[:, None, 2:] * DISC
    out[:, -1] = out[:, -2]
    return out.reshape(-1, 3)[:-1]


def links(starts, ends, widths) -> np.ndarray:
    """Straight lines, each as thick as it's told to be."""
    starts, ends, widths = np.asarray(starts, float).reshape(-1, 2), np.asarray(ends, float).reshape(-1, 2), np.asarray(widths, float).ravel()
    along = ends - starts
    size = np.hypot(*along.T)
    keep = (size > 1e-9) & (widths > 1e-4)
    starts, ends = starts[keep], ends[keep]
    side = np.column_stack([-along[keep, 1], along[keep, 0]]) / size[keep, None] * widths[keep, None] / 2
    return many(np.stack([starts + side, starts - side, ends - side, ends + side, starts + side], axis=1))


def outline(box) -> np.ndarray:
    return rectangle(*box)


def blend(a: str, b: str, t: float) -> str:
    one, two = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)]) for c in (a, b))
    return "#" + "".join(f"{int(round(v)):02X}" for v in one + (two - one) * t)


class Shades:
    """Shapes coloured by a number from -1 (yellow) through 0 (dark) to 1 (blue)."""

    def __init__(self, strength=1.0, count=9):
        half = count // 2
        self.pieces = [Fill(blend("#2A3240", style.ACCENT if k < half else style.MAIN, strength * abs(k - half) / half)) for k in range(count)]

    def levels(self, values):
        return np.rint((np.clip(values, -1, 1) + 1) / 2 * (len(self.pieces) - 1)).astype(int)

    def draw(self, visual, values, rows, shape):
        """`shape` turns rows of numbers, one for each value, into a path."""
        at, rows = self.levels(np.ravel(values)), np.asarray(rows, float)
        for k, piece in enumerate(self.pieces):
            visual.put(piece, shape(rows[at == k]) if (at == k).any() else None)

    def clear(self):
        for piece in self.pieces:
            piece.draw()


class Pull:
    """Dragging something on the picture, as one step for "undo"."""

    def __init__(self, visual, put, tap=None):
        self.visual, self.put, self.tap, self.start, self.moved = visual, put, tap, None, False

    def drag(self, point):
        now = np.array(point[:2])
        if self.start is None:
            self.start = now
        if not self.moved:
            self.visual.remember_now()
            self.moved = True
        self.visual.held = True
        self.put(*self.visual.plane.to_maths(point)[:2])
        self.visual.dirty = True

    def release(self):
        self.visual.held = False
        if not self.moved and self.tap:
            self.visual.remember_now()
            self.tap()
            self.visual.dirty = True


class Learning(Counting):
    kind = "learning"
    uses = "back lines ink muted".split()
    examples = [dict(about=a) for a in ("mlp", "perceptron", "rnn", "hopfield", "descent", "convolution", "kmeans", "activation")]
    options = (MOTION,)
    held = False  # something is being dragged

    def setup(self, params):
        self.extra: list = []
        self.begin(params)
        super().setup(params)
        self.over[-1:-1] = self.extra  # beneath what hides the edges

    def begin(self, params):
        """Make the pieces and the starting state."""

    def piece(self, made):
        """Keep a piece that's redrawn all the time, above the ones so far."""
        self.extra += made.pieces if isinstance(made, Shades) else [made]
        return made

    def update(self, params):
        for key, _, _, low, high, _, name in self.dials:
            if key in params and not low <= params[key] <= high:
                raise RequestError(f"The {name} can be {low} to {high} here.")
        super().update(params)
        self.dirty = True

    def put(self, piece, path):
        """Draw a path given in the picture's own units."""
        if path is None or not len(path):
            if len(piece.get_points()):
                piece.draw()
            return
        plane = self.plane
        out = np.zeros_like(path)
        out[:, 0] = plane.left + (path[:, 0] - plane.x0) * plane.x_scale
        out[:, 1] = plane.bottom + (path[:, 1] - plane.y0) * plane.y_scale
        piece.set_points(out)

    @property
    def playing(self) -> bool:
        return bool(self.o["motion"].value) and self.reveal == 1 and not self.held

    def play(self, wanted: bool):
        self.o["motion"].set(wanted)
        self.o["motion"].draw()

    def remember_now(self):
        self.past = [*getattr(self, "past", [])[-49:], self.snapshot()]

    def grab(self, point):
        if not self.plane.contains(point):
            return None
        a, b = self.plane.to_maths(point)[:2]
        return self.handle_at(a, b, 0.2 / self.plane.x_scale) or Tap(self, point)

    def handle_at(self, a, b, near):
        """Something to drag at a place, or None. `near` is a finger's width."""
        return None

    def tapped(self, point):
        before = self.snapshot()
        if self.touched(*self.plane.to_maths(point)[:2]):
            self.past = [*self.past[-49:], before]
            self.dirty = True

    def touched(self, a, b) -> bool:
        """A click on the picture; True if it did something."""
        return False

    def put_back(self, state):
        pass

    def state(self):
        return None

    def said(self, s):
        s = re.sub(r"\s+", " ", s).strip(" ,")
        while (plain := re.sub(r"^(?:please|now|then|ok|okay|and|can you|could you|let's|let us) |,? please$", "", s)) != s:
            s = plain
        return self.heard(s) or self.heard_by_all(s)

    def heard_by_all(self, s: str) -> str | None:
        """Things that can be said to any of them: here, how fast it goes."""
        if m := re.fullmatch(r"(?:(?:make|let) it )?(?:(?:go|learn|train|run|move|play|be|a (?:bit|little)|much|a lot|way|even) )*(faster|quicker|slower|speed (?:it )?up|slow (?:it )?down)(?: please)?", s):
            up = not m[1].startswith("slow")
            for knob in self.knobs():
                if re.search(knob.more, "faster"):
                    knob.put(float(np.clip(knob.get() * (1.5 if up else 1 / 1.5), knob.low, knob.high)))
                    self.dirty = True
                    return "faster" if up else "slower"
        return None

    def heard(self, s: str) -> str | None:
        """Changes particular to this one, without the politeness; what was done, or None."""
        return None


class Timed(Learning):
    """One that runs through a number of steps, over and over."""
    what, seconds_each, rest = "step", 0.8, 2.0

    def extra_controls(self):
        self.pace = 1.0
        self.t = Runner(self.what, 0, 10)
        return [self.t]

    def steps(self) -> int:
        raise NotImplementedError

    def settle(self):
        count = self.steps()
        if self.t.high != count + self.rest:
            self.t.low, self.t.high, self.t.increment = 0.0, count + self.rest, 0.05
            self.t.target = self.t.value = min(self.t.target, self.t.high)
        self.t.seconds = (count + self.rest) * self.seconds_each / self.pace
        self.t.show = lambda v: f"{min(int(v + 1e-9) + self.first, self.last())} of {self.last()}"

    def snapshot(self):
        return *super().snapshot(), self.pace

    def restore(self, saved):
        self.pace = saved[2]
        super().restore(saved[:2])

    def set_pace(self, value):
        self.pace = value

    def heard_by_all(self, s):
        if m := re.fullmatch(rf"(?:go (?:to )?|show |do |move )?(?:me )?(?:the )?(next|previous|last)(?: (?:1|{self.what}))?|(?:go |step |move )?(forwards?|backwards?|back)(?: (?:1|a|an) {self.what})?|(?:1|a) (?:more )?step (forwards?|backwards?|back)|{self.what} (forwards?|backwards?|back)", s):
            word = next(w for w in m.groups() if w)
            now = int(self.t.target + 1e-9)
            self.jump(self.steps() - (self.what != "step" and self.first) if word == "last" else np.clip(now + (1 if word in ("next", "forward", "forwards") else -1), 0, self.last() - self.first))
            return f"{self.what} {int(self.t.target) + self.first}"
        return super().heard_by_all(s)

    first = 0  # what the first step is called

    def last(self) -> int:
        return self.steps()

    def restart(self):
        self.t.target = self.t.value = 0.0

    def step(self, dt):
        self.t.running = self.playing
        super().step(dt)

    def jump(self, value):
        self.play(False)
        self.t.running = False
        self.t.target = self.t.value = float(value)
        self.t.draw()

    def knobs(self):
        return [*super().knobs(), Knob(self.what, rf"\b{self.what}s?\b", lambda: float(int(self.t.target + 1e-9)) + self.first, lambda v: self.jump(v - self.first), self.first, self.last(), whole=True),
                Knob("speed", r"\b(?:the )?speed\b", lambda: self.pace, self.set_pace, 0.25, 4.0, nudge=None, more=r"\bfaster\b", less=r"\bslower\b")]


# ---- Feed-forward networks --------------------------------------------------

class Network(Learning):
    """A network on the left, and on the right what it makes of every point of a square."""
    parts_called = (("positive weights", r"(?:the )?(?:positive|blue) (?:weights|connections|lines|links)", "plus", 1), ("negative weights", r"(?:the )?(?:negative|yellow) (?:weights|connections|lines|links)", "minus", 1),
                    ("boundary", r"(?:the )?(?:decision )?(?:boundary|border|line)", "edge", 0), ("points", r"(?:the )?(?:data|points|dots)", "blues golds", 1),
                    ("weights", r"(?:all )?(?:the )?(?:weights|connections|links|lines)", "plus minus", 1), ("neurons", r"(?:all )?(?:the )?(?:neurons|nodes|units|circles)", "rims", 0))
    MAP = (5.95, 10.15, 0.0, 4.2)
    cells = 41

    def begin(self, params):
        self.ground = self.piece(Shades(0.5, 11))
        self.edge = self.piece(Stroke(style.INK, 3))
        self.shadows, self.blues, self.golds = (self.piece(Fill(c)) for c in (style.BACKGROUND, style.MAIN, style.ACCENT))
        self.plus, self.minus = self.piece(Fill(style.MAIN, 0.75)), self.piece(Fill(style.ACCENT, 0.75))
        self.pulses = self.piece(Fill(style.INK))
        self.bulbs = self.piece(Shades())
        self.rims = self.piece(Stroke(style.MUTED, 2))
        self.ring = self.piece(Stroke(style.INK, 5))
        self.labels, self.dark = self.piece(Fill(style.INK)), self.piece(Fill(style.BACKGROUND))
        self.probe_dot = self.piece(Fill(style.HANDLE))
        self.probe = np.array([0.5, 0.35])

    # -- Laying it out --

    def has_map(self) -> bool:
        return True

    def sizes(self) -> tuple[int, ...]:
        raise NotImplementedError

    def spots(self) -> list[np.ndarray]:
        """Where the neurons of each layer go."""
        sizes, wide = self.sizes(), 5.0 if self.has_map() else 9.2
        gap = min(0.95, 4.3 / max(sizes))
        self.radius = min(0.3, 0.4 * gap)
        return [np.column_stack([np.full(n, 0.35 + wide * k / (len(sizes) - 1)), 2.1 + gap * ((n - 1) / 2 - np.arange(n))]) for k, n in enumerate(sizes)]

    def picture(self, sheet: Sheet):
        if self.has_map():
            sheet.add("lines", 0, outline(self.MAP))
        self.extent = (-0.35, 10.2, -0.25, 4.45)
        return 1

    def key(self):
        return self.sizes(), ()

    def to_map(self, spots) -> np.ndarray:
        """Places on the screen's square for inputs from -1 to 1."""
        left, right, bottom, _ = self.MAP
        return np.asarray(spots, float) * (right - left) / 2 + [(left + right) / 2, bottom + (right - left) / 2]

    def from_map(self, a, b) -> np.ndarray | None:
        left, right, bottom, top = self.MAP
        if not (self.has_map() and left <= a <= right and bottom <= b <= top):
            return None
        return np.array([2 * (a - left) / (right - left) - 1, 2 * (b - bottom) / (top - bottom) - 1])

    # -- Drawing --

    def draw_map(self, values, level=0.0):
        """Colour the square by values from -1 to 1 on its grid, with a line where they cross `level`."""
        left, right, bottom, top = self.MAP
        low, high, count = values.min(), values.max(), len(self.ground.pieces)
        made = contourpy.contour_generator(np.linspace(left, right, self.cells), np.linspace(bottom, top, self.cells), values, fill_type="OuterOffset")
        # Each colour covers everywhere at least that high, over the one before, so there are no seams.
        for piece, from_ in zip(self.ground.pieces, (np.arange(count) * 2 - 1) / (count - 1) - 1):
            if from_ <= low:
                self.put(piece, outline(self.MAP))
            elif from_ >= high:
                self.put(piece, None)
            else:
                self.put(piece, join([corners(ring[a:b]) for ring, ends in zip(*made.filled(from_, np.inf)) for a, b in zip(ends, ends[1:]) if b - a > 2]))
        lines = made.lines(level) if low < level < high else []
        self.put(self.edge, join([corners(line) for line in lines if len(line) > 1]))

    def grid(self) -> np.ndarray:
        at = np.linspace(-1, 1, self.cells)
        a, b = np.meshgrid(at, at)
        return np.column_stack([a.ravel(), b.ravel()])

    def draw_points(self, spots, which, size=0.062):
        at = self.to_map(spots)
        rows = np.column_stack([at, np.full(len(at), size)])
        self.put(self.shadows, discs(rows * [1, 1, 1.45]))
        which = np.asarray(which, bool)
        self.put(self.blues, discs(rows[which]))
        self.put(self.golds, discs(rows[~which]))

    def draw_links(self, spots, weights):
        """Every connection, as thick as its weight is big."""
        starts, ends, sizes = [], [], []
        for a, b, w in zip(spots, spots[1:], weights):
            starts.append(np.tile(a, (len(b), 1)))
            ends.append(np.repeat(b, len(a), axis=0))
            sizes.append(w.ravel())
        starts, ends, sizes = np.concatenate(starts), np.concatenate(ends), np.concatenate(sizes)
        thick = np.clip(0.03 * np.abs(sizes), 0.006, 0.12)
        self.put(self.plus, links(starts[sizes >= 0], ends[sizes >= 0], thick[sizes >= 0]))
        self.put(self.minus, links(starts[sizes < 0], ends[sizes < 0], thick[sizes < 0]))

    def draw_neurons(self, spots, values):
        rows = np.column_stack([np.concatenate(spots), np.full(sum(map(len, spots)), self.radius)])
        self.bulbs.draw(self, np.concatenate(values), rows, discs)
        self.put(self.rims, discs(rows))


class Mlp(Network):
    """A multi-layer perceptron, learning to tell two groups of points apart."""
    about, title = "mlp", "Multi-layer perceptron"
    dials = (("layers", "hidden layers", 2, 0, ml.MOST_LAYERS, r"hidden layers|layers", "number of hidden layers"), ("neurons", "neurons in each", 4, 1, ml.MOST_HIDDEN, r"hidden neurons|neurons|nodes|hidden units|units", "number of neurons in a layer"))
    options = (("data", "learn to tell apart", {"circles": "circles", "xor": "corners", "moons": "moons", "spiral": "spiral"}, "circles",
                tuple((rf"(?:the )?(?:{words})(?: data| points| problem)?", "corners" if name == "xor" else name, name) for name, words in ml.DATA_WORDS)),
               ("act", "each neuron uses", {"tanh": "tanh", "relu": "relu", "sigmoid": "sigmoid"}, "tanh", tuple((rf"(?:{words})(?: activations?| neurons?| units?)?", name, name) for name, words in ml.ACT_WORDS if name in ("relu", "tanh", "sigmoid"))),
               MOTION)
    also = ("hidden", "inputs", "outputs", "pulse")
    enough = 2500  # rounds of training, after which it rests

    def begin(self, params):
        super().begin(params)
        self.hidden, self.each, self.inputs, self.outputs = (4, 4), 4, 2, 1
        self.net, self.learnt, self.seed, self.rate = None, None, 1, 0.03
        self.picked: tuple | None = None  # the neuron whose view of the square is showing
        self.pulse: str | None = None     # "forward" or "back" while signals are shown moving
        self.beat = 0.0                   # how long they have been
        self.told, self.told_at = ("", ""), -1.0
        self.was_training = False

    def has_map(self):
        return self.inputs == 2 and self.outputs == 1

    def sizes(self):
        return self.inputs, *self.hidden, self.outputs

    def update(self, params):
        params = dict(params)
        ml_check(params)
        if "hidden" in params:
            self.hidden = tuple(int(n) for n in params["hidden"])
            params["layers"] = len(self.hidden)
            self.each = params["neurons"] = max(self.hidden, default=self.v("neurons"))
        if "data" in params:
            params["data"] = {"xor": "corners"}.get(params["data"], params["data"])
            self.inputs, self.outputs = 2, 1
        self.inputs, self.outputs = params.get("inputs", self.inputs), params.get("outputs", self.outputs)
        if "pulse" in params:
            self.pulse = params["pulse"]
        super().update(params)

    def carry_over(self):
        return super().carry_over() | {"hidden": self.hidden, "inputs": self.inputs, "outputs": self.outputs}

    def settle(self):
        """Keep the network in step with the controls; a different network starts learning afresh."""
        if len(self.hidden) != (layers := self.v("layers")):
            self.hidden = (*self.hidden, *[self.v("neurons")] * layers)[:layers]
        if self.each != self.v("neurons"):
            self.each = self.v("neurons")
            self.hidden = (self.each,) * len(self.hidden)
        if self.net is None or self.net.sizes != self.sizes() or self.net.act != self.o["act"].value or self.learnt != self.o["data"].value:
            self.fresh_net()

    def fresh_net(self):
        self.net, self.learnt, self.told_at = ml.Net(self.sizes(), self.o["act"].value, self.seed), self.o["data"].value, -1.0
        if len(self.probe) != self.inputs:
            self.probe = np.array([0.5, 0.35, -0.6, 0.8, -0.3, 1.0, -0.9, 0.2, 0.6, -0.5])[:self.inputs]
        if self.picked and (self.picked[0] >= len(self.net.sizes) or self.picked[1] >= self.net.sizes[self.picked[0]]):
            self.picked = None
        self.title = "Logistic regression" if not self.hidden else "Multi-layer perceptron"

    def state(self):
        return self.hidden, self.each, self.inputs, self.outputs, self.picked, self.pulse, self.beat, self.rate, self.seed, tuple(self.probe), self.learnt, self.net.act, self.net.packed()

    def put_back(self, state):
        self.hidden, self.each, self.inputs, self.outputs, self.picked, self.pulse, self.beat, self.rate, self.seed, probe, self.learnt, act, kept = state
        self.probe, self.net = np.array(probe), ml.Net(self.sizes(), act, self.seed)
        self.net.unpack(kept)
        self.told_at = -1.0

    # -- Learning --

    @property
    def training(self) -> bool:
        return self.playing and self.has_map() and not self.pulse and self.net.rounds < self.enough

    def step(self, dt):
        self.settle()
        if self.was_training and not self.training:
            self.dirty = True  # show where it really stopped
        self.was_training = self.training
        if self.training:
            spots, which = ml.points(self.learnt)
            self.net.train(spots, which, int(np.clip(round(dt * 180), 1, 8)), self.rate)
            self.dirty = True
        elif self.pulse and self.playing:
            self.beat += dt
            self.dirty = True
        super().step(dt)

    # -- Drawing --

    def shown_as(self, layer: int, values):
        """A layer's numbers as colours from -1 to 1."""
        if layer == 0 or layer < len(self.net.sizes) - 1 and self.net.act == "tanh":
            return values
        return np.tanh(values) if layer < len(self.net.sizes) - 1 and self.net.act == "relu" else 2 * values - 1

    def phase(self) -> tuple[int, float, bool]:
        """Which gap between layers the signals are crossing, how far over, and whether they're on the way back."""
        gaps = len(self.net.sizes) - 1
        whole = 2 * gaps if self.pulse == "back" else gaps
        at = (self.beat * 1.1) % (whole + 1.2)  # a rest at the end
        if at >= whole:
            return (gaps, 0.0, False) if self.pulse == "forward" else (-1, 0.0, True)
        k, part = int(at), at % 1
        return (k, part, False) if k < gaps else (2 * gaps - 1 - k, part, True)

    def redraw(self):
        super().redraw()
        spots, net = self.spots(), self.net
        values = [v[0] for v in net.forward(self.probe)]
        shown = [self.shown_as(k, v) for k, v in enumerate(values)]
        self.put(self.pulses, None)
        if self.pulse:
            k, part, back = self.phase()
            if not back:
                shown = [v if layer <= k else np.zeros_like(v) for layer, v in enumerate(shown)]
            if 0 <= k < len(net.weights):
                self.draw_pulses(spots, values, k, part, back)
        self.draw_links(spots, net.weights)
        self.draw_neurons(spots, shown)
        labels, dark = [], []  # dark on a bright neuron, and bright on a dark one
        for i, (px, py) in enumerate(spots[0]):
            (dark if abs(shown[0][i]) > 0.55 else labels).append(text(f"$x_{{{i + 1}}}$", (px, py - 0.075), 0.26, "center"))
        for i, (px, py) in enumerate(spots[-1]):
            (dark if abs(shown[-1][i]) > 0.55 else labels).append(text(f"{values[-1][i]:.2f}".lstrip("0") if values[-1][i] < 0.995 else "1", (px, py - 0.06), 0.18 if self.radius > 0.2 else 0.14, "center"))
        self.put(self.labels, join(labels))
        self.put(self.dark, join(dark))
        if not self.has_map():
            for piece in (*self.ground.pieces, self.edge, self.shadows, self.blues, self.golds, self.probe_dot):
                self.put(piece, None)
        else:
            layer, i = self.picked or (len(net.sizes) - 1, 0)
            over = net.forward(self.grid())[layer][:, i]
            level = {"relu": 0.02, "sigmoid": 0.0}.get(net.act, 0.0) if 0 < layer < len(net.sizes) - 1 else 0.0
            self.draw_map(self.shown_as(layer, over).reshape(self.cells, self.cells), level)
            self.draw_points(*ml.points(self.learnt))
            self.put(self.probe_dot, discs([[*self.to_map(self.probe), 0.1]]))
        if self.picked and (self.has_map() or self.picked[0] == 0):
            self.put(self.ring, discs([[*spots[self.picked[0]][self.picked[1]], self.radius * 1.18]]))
        else:
            self.put(self.ring, None)

    def draw_pulses(self, spots, values, k, part, back):
        a, b, w = spots[k], spots[k + 1], self.net.weights[k]
        if back:  # as big as the blame each weight is given
            inputs, targets = ml.points(self.learnt) if self.has_map() else (self.probe[None], np.eye(self.outputs)[:1])
            size = np.abs(self.net.slopes(inputs, targets)[0][k])
        else:
            size = np.abs(w * values[k])
        size = np.sqrt(size / max(size.max(), 1e-12))
        starts, ends = np.tile(a, (len(b), 1)), np.repeat(b, len(a), axis=0)
        part = 1 - part if back else part
        self.pulses.set_fill(style.THIRD if back else style.INK)
        self.put(self.pulses, discs(np.column_stack([starts + (ends - starts) * part, 0.03 + 0.07 * size.ravel()])))

    # -- The mouse --

    def handle_at(self, a, b, near):
        if self.has_map() and np.hypot(*(self.to_map(self.probe) - [a, b])) < near:
            def move(p, q):
                left, right, bottom, top = self.MAP
                self.probe = self.from_map(float(np.clip(p, left, right)), float(np.clip(q, bottom, top)))
            return Pull(self, move)
        return None

    def touched(self, a, b):
        for layer, at in enumerate(self.spots()):
            near = np.hypot(*(at - [a, b]).T)
            if near.min() < self.radius * 1.2:
                i = int(near.argmin())
                if not self.has_map() and layer == 0:  # there's no square to click, so change it here
                    self.probe[i] = {True: -1.0, False: 1.0}[self.probe[i] > 0]
                    return True
                self.picked = None if self.picked == (layer, i) or layer == len(self.net.sizes) - 1 else (layer, i)
                return True
        if (spot := self.from_map(a, b)) is not None:
            self.probe = spot
            return True
        return False

    # -- Talking about it --

    def knobs(self):
        def put(value):
            self.rate = value
        return [*super().knobs(), Knob("learning rate", r"\b(?:the )?(?:learning rate|step size)\b", lambda: self.rate, put, 0.0005, 1.0, nudge=None, more=r"\bfaster\b", less=r"\bslower\b")]

    def heard(self, s):
        nth = rf"(?:(?:hidden )?layer (?P<n>\d+)|(?P<w>{'|'.join(NTH)}|\d+(?:st|nd|rd|th)) (?:hidden )?layer)"

        def layer(m):
            i = int(m["n"]) - 1 if m["n"] else NTH[m["w"]] if m["w"] in NTH else int(re.sub(r"\D", "", m["w"])) - 1
            if not -len(self.hidden) <= i < len(self.hidden):
                raise RequestError(f"There {'is' if len(self.hidden) == 1 else 'are'} {len(self.hidden)} hidden layer{'' if len(self.hidden) == 1 else 's'}.")
            return i % len(self.hidden)
        if m := re.fullmatch(rf"(?P<v>add|remove|delete|take|drop|put) (?P<many>a|an|another|\d+)(?: more| extra)? (?:neurons?|nodes?|units?)(?: away)? (?:to|from|in|into|out of) (?:the )?{nth}", s):
            i, many = layer(m), int(m["many"]) if m["many"].isdigit() else 1
            self.resize(i, self.hidden[i] + (many if m["v"] in ("add", "put") else -many))
            return f"layer {i + 1} has {self.hidden[i]}"
        if m := re.fullmatch(rf"(?:make|set|change|give) (?:the )?{nth}(?: to| have| has| with)? (\d+)(?: (?:neurons?|nodes?|units?))?", s):
            i = layer(m)
            self.resize(i, int(m[m.lastindex]))
            return f"layer {i + 1} has {self.hidden[i]}"
        if m := re.fullmatch(rf"(?:remove|delete|drop|take away|get rid of) (?:the )?{nth}", s):
            i = layer(m)
            self.update({"hidden": (*self.hidden[:i], *self.hidden[i + 1:])})
            return "a layer gone"
        if re.search(r"\b\d+ (?:inputs?|outputs?|features?|classes)\b|\blayers?\b.*\d+\W+(?:and )?\d+", s) and not re.search(r"\b(?:network|perceptron|mlp)\b", s):
            found = ml.read_sizes(f" {s} ")
            change = re.match(r"(add|remove|delete|drop)\b", s)
            for key in ("inputs", "outputs"):
                if change and key in found:
                    found[key] = getattr(self, key) + (found[key] if change[1] == "add" else -found[key])
            if found:
                self.update(found)
                return "a network of " + "-".join(map(str, self.sizes()))
        if (m := re.fullmatch(r"(?:learn|train (?:it )?on|practi[cs]e on|separate|classify|try|use|work on|switch to|make it|(?:change|switch|set|make) (?:the |its )?(?:data|data ?set|points|shape|pattern)(?: to| into)?)(?: to)?(?: tell apart)? (.*)", s)) and (data := ml.word_for(m[1], ml.DATA_WORDS)):
            self.update({"data": data})
            return f"learning {data}"
        if m := re.fullmatch(r"(?:make it |go |make the network )?(?:(?:a bit|a little|even|much) )?(deeper|shallower|less deep|wider|narrower|less wide)", s):
            more = m[1] in ("deeper", "wider")
            if "deep" in m[1] or m[1] == "shallower":
                self.update({"layers": len(self.hidden) + (1 if more else -1)})
                return f"{len(self.hidden)} hidden layers"
            return self.widen([n + (1 if more else -1) for n in self.hidden])
        if m := re.fullmatch(r"(?:give it|add|put in) (a|another|\d+) (?:more |extra )?(?:neurons?|nodes?|units?) (?:to|in|on) (?:each|every|all(?: the)?)(?: hidden)? layers?|give it (\d+) (?:more|extra) (?:neurons?|nodes?|units?)", s):
            extra = int(m[1] or m[2]) if (m[1] or m[2]).isdigit() else 1
            return self.widen([n + extra for n in self.hidden])
        if m := re.fullmatch(r"(?:make|give|set) (?:each|every|all(?: of)?(?: the)?)(?: hidden)? layers?(?: to| have| has| with)? (\d+)(?: (?:neurons?|nodes?|units?))?(?: (?:wide|each))?|(?:put )?(\d+) (?:neurons?|nodes?|units?) (?:in|for|per) (?:each|every)(?: hidden)? layer", s):
            return self.widen([int(m[1] or m[2])] * len(self.hidden))
        if m := re.fullmatch(r"(add|remove|delete|drop) (?:a|an|another|the last|one more|1 more) (input|output)", s):
            key = m[2] + "s"
            self.update({key: getattr(self, key) + (1 if m[1] == "add" else -1)})
            return "a network of " + "-".join(map(str, self.sizes()))
        if re.search(r"\bback ?-?prop\w*\b|\bbackwards? (?:pass|propagation)\b", s) or re.fullmatch(r"(?:show |run |do )?(?:me )?(?:the |a )?(?:forward (?:pass|propagation)|feed-? ?forward|signals?|signals? (?:moving|flowing|going through))", s):
            self.pulse, self.beat = "back" if "back" in s else "forward", 0.0
            self.play(True)
            return "showing backpropagation" if "back" in s else "showing a forward pass"
        if re.fullmatch(r"(?:hide|stop|no|without)(?: showing)?(?: the)? (?:signals?|pulses?|forward pass|backward pass|back ?-?propagation)|(?:go )?back to (?:the )?(?:training|learning)|(?:keep |carry on |continue |start )?(?:train|learn)(?:ing)?(?: it| the network)?", s):
            self.pulse = None
            self.play(True)
            return "training"
        if re.fullmatch(r"(?:(?:train|learn|try|do|start)(?: it| this)? (?:again|over|from scratch|afresh)|re-?train(?: it)?|restart(?: (?:the )?(?:training|learning))?|again|(?:new|different|random|reset(?: the)?|randomi[sz]e(?: the)?) (?:random )?(?:starting )?weights|forget everything)", s):
            self.seed += 1
            self.fresh_net()
            self.play(True)
            return "new random weights"
        if m := re.fullmatch(rf"(?:feed(?: it| in)*|put in|try|input|give it|set (?:the )?inputs? to|what about)(?: the)?(?: point| inputs?)? \(?({NUM}(?:[\s,]+(?:and )?{NUM})+)\)?", s):
            values = [float(v) for v in re.findall(NUM, m[1])] if "/" not in m[1] else []
            if len(values) != self.inputs or np.abs(values).max() > 1:
                raise RequestError(f"I need {self.inputs} numbers between -1 and 1 for the inputs.")
            self.probe = np.array(values)
            return "inputs set"
        if m := re.fullmatch(rf"(?:show|pick|select|choose|what does|look at|see|highlight)(?: me)? (?:what )?(?:the )?(?:(?P<a>{'|'.join(NTH)}|\d+(?:st|nd|rd|th)) neuron|neuron (?P<b>\d+))(?: (?:does|do|sees?))? (?:in|of) (?:the )?{nth}(?: (?:does|do|sees?))?", s):
            at = layer(m)
            i = int(m["b"]) - 1 if m["b"] else NTH[m["a"]] if m["a"] in NTH else int(re.sub(r"\D", "", m["a"])) - 1
            if not -self.hidden[at] <= i < self.hidden[at]:
                raise RequestError(f"That layer has {self.hidden[at]} neurons.")
            self.picked = at + 1, i % self.hidden[at]
            return f"what neuron {self.picked[1] + 1} of layer {at + 1} sees"
        if re.fullmatch(r"(?:show|back to|see|look at|what does|what is|what's)(?: me)? (?:the )?(?:output|answer|whole network|decision boundary|result)(?: looks? like| says?)?", s):
            self.picked = None
            return "what the whole network says"
        return None

    def resize(self, i: int, size: int):
        if not 1 <= size <= ml.MOST_HIDDEN:
            raise RequestError(f"A hidden layer can have 1 to {ml.MOST_HIDDEN} neurons here.")
        self.update({"hidden": tuple(size if k == i else n for k, n in enumerate(self.hidden))})

    def widen(self, hidden) -> str:
        if not hidden:
            raise RequestError("There's no hidden layer to change; say “add a hidden layer”.")
        self.update({"hidden": tuple(hidden)})
        return "hidden layers of " + ", ".join(map(str, hidden))

    def said_first(self, request):
        s = re.sub(r"[^\w ]", " ", request.lower())
        return self.heard(re.sub(r"\s+", " ", s).strip()) if re.search(r"\bneuron\b.*\blayer\b", s) and re.search(r"\bhighlight\b", s) else None

    def formulas(self):
        if self.clock - self.told_at > 0.25 or self.told_at < 0 or not self.training:  # numbers that flicker can't be read
            self.told_at = self.clock
            f = {"tanh": r"\tanh", "relu": r"\mathrm{ReLU}", "sigmoid": r"\sigma"}[self.net.act]
            main = rf"a_{{\mathrm{{next}}}} = {f}(W a + b)" if self.hidden else r"y = \sigma(w \cdot x + b)"
            if self.has_map():
                spots, which = ml.points(self.learnt)
                right = np.mean((self.net.forward(spots)[-1][:, 0] > 0.5) == which)
                self.told = main, rf"\mathrm{{loss}} = {self.net.loss(spots, which):.3f} \quad {100 * right:.0f}\%\ \mathrm{{right}}"
            else:
                weights = sum(p.size for p in self.net.params())
                self.told = main, rf"{weights}\ \mathrm{{weights\ and\ biases}}"
        return self.told

    def readout(self):
        if self.pulse:
            back = self.phase()[2]
            return ["blame flows back: how much", "each weight adds to the error"] if back else ["each neuron adds up its inputs", "times their weights"]
        if not self.has_map():
            return ["click an input to flip it", "2 inputs and 1 output can learn"]
        if self.picked:
            layer, i = self.picked
            return [f"input {i + 1}" if layer == 0 else f"what neuron {i + 1} of layer {layer} sees", "click it again for the whole network"]
        rounds = self.net.rounds if not self.training else self.net.rounds // 50 * 50
        return [f"trained {rounds:,} rounds" + (" (finished)" if self.net.rounds >= self.enough else ""), "click a neuron to see what it sees"]


def ml_check(params):
    try:
        ml.check_sizes(params)
    except ml.LearnError as problem:
        raise RequestError(str(problem)) from problem


class Perceptron(Network):
    """One neuron, moving its line a little every time it gets a point wrong."""
    about, title = "perceptron", "Perceptron"
    MAP = (4.3, 10.1, 0.0, 4.9)
    options = (("data", "points", {"apart": "few", "mixed": "overlap", "and": "and", "or": "or", "xor": "xor"}, "few",
                tuple((rf"(?:the )?(?:{words})(?: gate| problem| points| data)?", name, name) for name, words in (("few", "separable|apart|easy"), ("overlap", "overlapping|mixed|noisy|messy"), ("xor", "xor|exclusive or")))), MOTION)
    give_up = 150

    def begin(self, params):
        super().begin(params)
        self.start = (-0.5, 0.7, 0.35)
        self.line = EasedPoint(self.start)
        self.weights, self.bias = np.array(self.start[:2]), self.start[2]
        self.spots_, self.which, self.learnt = np.zeros((0, 2)), np.zeros(0, int), None
        self.moves, self.used, self.wait, self.finished = 0, -1, 0.0, False
        self.halo = self.piece(Stroke(style.INK, 4))

    def extra_controls(self):
        self.rate = Slider("learning rate", 0.2, 0.05, 1.0, 0.05, lambda v: f"{v:.2f}")
        self.eased.append(self.line)
        return [self.rate]

    def variables(self):
        def put(i):
            def run(value):
                now = [*self.weights, self.bias]
                now[i] = value
                self.weights, self.bias = np.array(now[:2], float), float(now[2])
                self.line.set(now)
                self.finished, self.used = False, -1
                self.dirty = True
            return run
        return [Variable(name, lambda i=i: float((*self.weights, self.bias)[i]), put(i), -2.0, 2.0, 0.05, across=3) for i, name in enumerate(("$w_1$", "$w_2$", "$b$"))]

    def sizes(self):
        return 2, 1

    def to_map(self, spots):
        left, right, bottom, top = self.MAP
        half = (top - bottom) / 2
        return np.asarray(spots, float) * half + [(left + right) / 2, (bottom + top) / 2]

    def from_map(self, a, b):
        left, right, bottom, top = self.MAP
        return (np.array([a, b]) - [(left + right) / 2, (bottom + top) / 2]) / ((top - bottom) / 2) if left <= a <= right and bottom <= b <= top else None

    def spots(self):
        self.radius = 0.36
        return [np.array([[0.3, 3.8], [0.3, 2.45], [0.3, 1.1]]), np.array([[3.1, 2.45]])]

    def picture(self, sheet):
        sheet.add("lines", 0, outline(self.MAP))
        self.extent = (-0.35, 10.2, -0.25, 5.1)
        return 1

    def settle(self):
        if self.learnt != self.o["data"].value:
            self.learnt = self.o["data"].value
            spots, self.which = ml.points(self.learnt)
            self.spots_, self.which = np.array(spots[:: 3] if self.learnt == "overlap" else spots), np.array(self.which[:: 3] if self.learnt == "overlap" else self.which)
            self.restart()

    def restart(self):
        self.weights, self.bias = np.array(self.start[:2]), float(self.start[2])
        self.line.set(self.start)
        self.moves, self.used, self.wait, self.finished = 0, -1, 0.0, False

    def state(self):
        return tuple(map(tuple, self.spots_.tolist())), tuple(self.which.tolist()), tuple(self.weights.tolist()), float(self.bias), self.moves, self.used, self.start, self.learnt

    def put_back(self, state):
        spots, which, weights, self.bias, self.moves, self.used, self.start, self.learnt = state
        self.spots_, self.which, self.weights = np.array(spots, float).reshape(-1, 2), np.array(which, int), np.array(weights)
        self.line.set((*self.weights, self.bias))
        self.finished = False

    def wrong(self) -> int:
        signs = np.where(self.which, 1, -1)
        return int(((self.spots_ @ self.weights + self.bias) * signs <= 0).sum())

    def step(self, dt):
        if self.playing and not self.finished and self.moves < self.give_up:
            self.wait += dt
            if self.wait > (0.75 if self.moves < 12 else 0.2):
                self.wait, self.dirty = 0.0, True
                made = ml.perceptron_step(self.weights, self.bias, self.spots_, self.which, self.rate.target, self.used + 1) if len(self.spots_) else None
                if made is None:
                    self.finished, self.used = True, -1
                else:
                    self.weights, self.bias, self.used = made
                    self.moves += 1
                    self.line.set((*self.weights, self.bias))
        super().step(dt)

    def redraw(self):
        super().redraw()
        spots = self.spots()
        w1, w2, b = self.line.value
        left, right, bottom, top = self.MAP
        self.put(self.pulses, None)
        self.draw_links(spots, [np.array([[w1, w2, b]]) * 2.5])
        self.draw_neurons(spots, [np.zeros(3), np.zeros(1)])
        labels = [text(name, (px, py - 0.08), 0.3, "center") for name, (px, py) in zip(("$x_1$", "$x_2$", "$1$", r"$\Sigma$"), np.concatenate(spots))]
        for name, value, lift, (px, py) in zip(("w_1", "w_2", "b"), (w1, w2, b), (0.42, 0.2, -0.58), spots[0]):
            spot = np.array([px, py]) + (spots[1][0] - [px, py]) * 0.5
            labels.append(text(f"${name} = {number(round(float(value), 2), 2)}$", spot + [0.1, lift], 0.25, "center"))
        self.put(self.labels, join(labels))
        # The two sides of the line, cut to the square.
        size = max(np.hypot(w1, w2), 1e-9)
        square = [self.from_map(p, q) for p, q in ((left, bottom), (right, bottom), (right, top), (left, top))]
        sides = [cut(square, (s * w1, s * w2, s * b)) for s in (1, -1)]
        for piece in self.ground.pieces:
            self.put(piece, None)
        for side, piece in zip(sides, (self.ground.pieces[-3], self.ground.pieces[2])):
            self.put(piece, corners(self.to_map([*side, side[0]])) if len(side) > 2 else None)
        on = [p for p in sides[0] if abs(p[0] * w1 + p[1] * w2 + b) < 1e-7 * size + 1e-9]
        self.put(self.edge, corners(self.to_map(on[:2])) if len(on) > 1 else None)
        self.draw_points(self.spots_, self.which, 0.085)
        self.put(self.halo, discs([[*self.to_map(self.spots_[self.used]), 0.19]]) if 0 <= self.used < len(self.spots_) else None)
        self.put(self.ring, None)
        self.put(self.probe_dot, None)

    def handle_at(self, a, b, near):
        if not len(self.spots_):
            return None
        gaps = np.hypot(*(self.to_map(self.spots_) - [a, b]).T)
        i = int(gaps.argmin())
        if gaps[i] > near:
            return None

        def move(p, q):
            left, right, bottom, top = self.MAP
            self.spots_ = self.spots_.copy()
            self.spots_[i] = self.from_map(float(np.clip(p, left, right)), float(np.clip(q, bottom, top)))
            self.again()

        def flip():
            if self.which[i]:
                self.which = np.array([*self.which[:i], 0, *self.which[i + 1:]])
            else:
                self.spots_, self.which = np.delete(self.spots_, i, axis=0), np.delete(self.which, i)
            self.again()
        return Pull(self, move, flip)

    def again(self):
        """Look at every point afresh, keeping the line."""
        self.finished, self.used, self.moves, self.wait = False, -1, 0, 0.0

    def touched(self, a, b):
        spot = self.from_map(a, b)
        if spot is None:
            return False
        if len(self.spots_) >= 200:
            raise RequestError("There's room for 200 points.")
        self.spots_, self.which = np.vstack([self.spots_, spot]), np.append(self.which, 1)
        self.again()
        return True

    def knobs(self):
        return [Knob("learning rate", r"\b(?:the )?(?:learning rate|rate|step size)\b", lambda: self.rate.target, lambda v: set_slider(self.rate, v), 0.05, 1.0, nudge=None, more=r"\bfaster\b", less=r"\bslower\b")]

    def heard(self, s):
        if m := re.fullmatch(r"(?:show |try |use |now |do |learn |what about |switch to |make it )*(?:the |an? )?(and|or|xor)(?: gate| problem| function)?", s):
            self.update({"data": m[1]})
            return m[1]
        if re.fullmatch(r"(?:make (?:it|them) |show (?:me )?)?(?:an? )?(?:impossible|inseparable|mixed)(?: (?:1|case|one))?|mix (?:them|the points|it)(?: up)?|(?:make (?:them|the points) )?overlap", s):
            self.update({"data": "overlap"})
            return "mixed points"
        if re.fullmatch(r"(?:(?:train|learn|try|do|start)(?: it| this)? (?:again|over|from scratch)|re-?train|restart(?: .*)?|again|(?:new|different|random) (?:line|weights|start))", s):
            a = np.random.default_rng(round(abs(self.start[0]) * 1e6)).uniform(0, 2 * np.pi)
            self.start = round(float(np.cos(a)), 4), round(float(np.sin(a)), 4), round(float(0.3 * np.sin(3 * a)), 4)
            self.restart()
            self.play(True)
            return "a new line to start from"
        if re.fullmatch(r"(?:clear|remove|delete|get rid of) (?:all )?(?:the )?(?:points|data|dots)", s):
            self.spots_, self.which = np.zeros((0, 2)), np.zeros(0, int)
            self.again()
            return "no points"
        return None

    def formulas(self):
        w1, w2, b = self.weights[0], self.weights[1], self.bias
        return r"y = 1\ \mathrm{if}\ w_1 x_1 + w_2 x_2 + b > 0", rf"{w1:.2f}x_1 {w2:+.2f}x_2 {b:+.2f} = 0"

    def readout(self):
        wrong = self.wrong()
        how = ["click to add a blue point", "click it again: yellow, then gone"]
        if not len(self.spots_):
            return ["no points", "", *how]
        if not wrong:
            return [f"all {len(self.spots_)} right after {self.moves} moves", "", *how]
        if self.moves >= self.give_up:
            return ["no straight line can do it", f"{wrong} of {len(self.spots_)} are still wrong", "", *how]
        return [f"{wrong} of {len(self.spots_)} wrong, {self.moves} moves", "the ringed point moves the line", "", *how]


def cut(shape, line) -> list[np.ndarray]:
    """The part of a shape where a x + b y + c is positive."""
    a, b, c = line
    out = []
    for p, q in zip(shape, [*shape[1:], shape[0]]):
        one, two = a * p[0] + b * p[1] + c, a * q[0] + b * q[1] + c
        if one >= 0:
            out.append(np.asarray(p, float))
        if (one >= 0) != (two >= 0):
            out.append(np.asarray(p, float) + (np.asarray(q, float) - p) * one / (one - two))
    return out


# ---- Recurrent networks -----------------------------------------------------

class Rnn(Timed):
    """Spelling a word: each letter goes in, and the memory is passed along to the next."""
    about, title, what = "rnn", "Recurrent neural network", "letter"
    dials = (("n", "memory units", 6, 1, 10, r"memory units|hidden units|units|neurons|n", "number of memory units"),)
    options = (("cell", "kind", {"plain RNN": "plain", "LSTM": "lstm"}, "plain", ((r"(?:an? |the )?(?:lstms?|long short[ -]?term memory)(?: cells?)?", "lstm", "an LSTM"), (r"(?:an? |the )?(?:plain|simple|vanilla|ordinary|basic)(?: rnns?| cells?)?|(?:an? )?rnns?", "plain", "a plain RNN"))),
               ("view", "drawn", {"unrolled": "unrolled", "as a loop": "folded"}, "unrolled", ((r"(?:unroll\w*|unfold\w*|spread out|over time)(?: it)?", "unrolled", "unrolled"), (r"(?:as a loop|(?:the )?loop|fold\w*|roll\w*(?: up)?)(?: it)?(?: up)?", "folded", "as a loop"))), MOTION)
    also = ("word",)
    parts_called = (("memory", r"(?:the )?(?:memory|hidden states?|memories|state)", "cells.pieces", 1), ("arrows", r"(?:the )?(?:arrows|recurrent connections?|loop)", "arrows", 1), ("answers", r"(?:the )?(?:answers|predictions?|outputs?|guesses)", "right wrong", 1),
                    ("echo bars", r"(?:the )?(?:bars|echo(?:es)?|influence|memory bars)", "bars", 1))
    enough, first = 600, 1

    def begin(self, params):
        self.word, self.net, self.seed = "hello", None, 0
        self.dim, self.arrows = self.piece(Stroke(style.GRID, 2.5)), self.piece(Fill(style.AXIS))
        self.live = self.piece(Fill(style.INK))
        self.cells = self.piece(Shades())
        self.tiles, self.letters = self.piece(Fill(style.AXIS)), self.piece(Fill(style.INK))
        self.right, self.wrong = self.piece(Fill(style.GOOD)), self.piece(Fill(style.HANDLE))
        self.bars, self.small = self.piece(Fill(style.THIRD)), self.piece(Fill(style.MUTED))
        self.now = self.piece(Stroke(style.ACCENT, 4))
        self.loss = np.inf

    def update(self, params):
        if "word" in params:
            word = params["word"].lower()
            if not re.fullmatch(r"[a-z]{2,12}", word):
                raise RequestError("I can spell words of 2 to 12 letters.")
            self.word = word
        super().update(params)

    def steps(self):
        return len(self.word) - 1

    def settle(self):
        wanted = self.word, self.v("n"), self.o["cell"].value
        if self.net is None or (self.net.word, self.net.size, self.net.cell) != wanted:
            self.fresh_net()
        super().settle()

    def fresh_net(self):
        self.net = ml.Speller(self.word, self.v("n"), self.o["cell"].value, self.seed)
        self.loss = np.inf
        self.title = "LSTM network" if self.net.cell == "lstm" else "Recurrent neural network"

    def key(self):
        return (self.word, self.v("n")), (self.o["cell"].value, self.o["view"].value)

    def state(self):
        return self.word, self.net.size, self.net.cell, self.seed, self.net.packed()

    def put_back(self, state):
        self.word, size, cell, self.seed, kept = state
        self.net = ml.Speller(self.word, size, cell, self.seed)
        self.net.unpack(kept)
        self.loss = self.net.slopes()[0]

    def carry_over(self):
        return super().carry_over() | {"word": self.word}

    def step(self, dt):
        self.settle()
        if self.reveal == 1 and self.net.rounds < self.enough and not (self.loss < 0.05):
            self.net.train(1)
            self.loss, self.dirty = self.net.slopes()[0], True
        super().step(dt)

    # -- Drawing --
    GAP, LOW, HIGH = 1.75, 1.35, 3.75  # between columns, and the ends of the stacks of memory

    def folded(self) -> bool:
        return self.o["view"].value == "folded"

    def columns(self) -> np.ndarray:
        return np.zeros(self.steps()) if self.folded() else self.GAP * np.arange(self.steps())

    def picture(self, sheet):
        count = self.steps()
        if self.folded():
            half = max(3.4, 0.5 * count + 0.6)
            self.extent = (-half, half, -1.9, 5.5)
            self.boxes = np.zeros((0, 4))
            return 1
        at = self.columns()
        self.extent = (-1.5, max(at[-1] + 1.0, 2.0), -1.9, 5.5)
        self.boxes = np.array([(c - 0.8, c + 0.8, -1.9, 5.4) for c in at])
        wide = self.extent[1] - self.extent[0]
        for words, height in (("reads", 0.0), ("memory", 2.5), ("guesses next", 4.75)):
            sheet.add("muted", 0, text(words, (self.extent[0] - 0.1, height - 0.06), min(0.32, 0.045 * wide), "right"))
        self.extent = (self.extent[0] - 0.19 * min(wide, 9) - 0.25, *self.extent[1:])
        return 1

    def stack(self, x, values, wide=0.84, off=0.0):
        """Where the cells of a memory go: a column of boxes, the first at the top."""
        n = len(values)
        tall = min(0.5, (self.HIGH - self.LOW) / n)
        top = (self.LOW + self.HIGH) / 2 + tall * n / 2
        k = np.arange(n)
        return np.column_stack([np.full(n, x + off - wide / 2 + 0.02), np.full(n, x + off + wide / 2 - 0.02), top - (k + 1) * tall + 0.02, top - k * tall - 0.02])

    def redraw(self):
        super().redraw()
        run, count, at = self.net.run(), self.steps(), self.columns()
        now = min(int(self.t.value + 1e-9), count - 1)
        part = float(np.clip(self.t.value - now, 0, 1))
        folded, lstm = self.folded(), self.net.cell == "lstm"
        shown = [now] if folded else range(now + 1)
        rows, values = [], []
        for i in shown:
            h, c = run[i][:2]
            if lstm:
                rows += [self.stack(at[i], c, 0.42, -0.21), self.stack(at[i], h, 0.42, 0.21)]
                values += [np.tanh(c), h]
            else:
                rows.append(self.stack(at[i], h))
                values.append(h)
        self.cells.draw(self, np.concatenate(values), np.concatenate(rows), boxes)
        stack = self.stack(0.0, run[0][0])
        low, high = stack[:, 2].min(), stack[:, 3].max()
        middle = (low + high) / 2
        later = [] if folded else [i for i in range(count) if i > now]
        self.put(self.dim, join([outline((at[i] - 0.42, at[i] + 0.42, low, high)) for i in later]))
        arrows, letters, tiles, small = [], [], [], []
        columns = [0] if folded else range(count)
        for i in columns:
            arrows += [arrow((at[i], 0.5), (at[i], low - 0.06), 0.07), arrow((at[i], high + 0.06), (at[i], 4.3), 0.07)]
        if folded:
            arrows += [join([links([(0.5, middle + 0.5), (1.5, middle + 0.5 + 0.035), (1.5, middle - 0.5 - 0.035)], [(1.535, middle + 0.5), (1.5, middle - 0.5 - 0.035), (1.2, middle - 0.5)], [0.07] * 3)]), arrow((1.5, middle - 0.5), (0.5, middle - 0.5), 0.07)]
            small.append(text("passed on to itself", (1.68, middle - 0.08), 0.28))
        else:
            arrows += [arrow((a + 0.46, middle), (b - 0.46, middle), 0.07) for a, b in zip(at, at[1:])]
        self.put(self.arrows, join(arrows))
        # The signal on its way: up to the guess, then along to the next step.
        dots = []
        if self.t.value < count:
            if part < 0.5:
                dots.append((at[now], 0.5 + (4.3 - 0.5) * part / 0.5, 0.11))
            elif folded:
                u = (part - 0.5) / 0.5
                corner = np.array([(0.5, middle + 0.5), (1.5, middle + 0.5), (1.5, middle - 0.5), (0.5, middle - 0.5)])
                dots.append((np.interp(3 * u, range(4), corner[:, 0]), np.interp(3 * u, range(4), corner[:, 1]), 0.11))
            elif now < count - 1:
                dots.append((at[now] + 0.46 + (self.GAP - 0.92) * (part - 0.5) / 0.5, middle, 0.11))
        self.put(self.live, discs(dots) if dots else None)
        # Letters read along the bottom, and guesses along the top.
        places = (np.arange(count) - (count - 1) / 2) if folded else at
        right, wrong = [], []
        for i in range(count):
            tiles.append(rectangle(places[i] - 0.4, places[i] + 0.4, -0.4, 0.4))
            letters.append(text(self.word[i], (places[i], -0.13), 0.6, "center"))
            if i <= now:
                chances = run[i][3]
                best = int(chances.argmax())
                guess = text(self.net.letters[best], (places[i], 4.62), 0.66, "center")
                (right if best == self.net.wants[i] else wrong).append(guess)
                if not folded or i == now:
                    small.append(text(f"{100 * chances[best]:.0f}%", (places[i], 5.18), 0.27, "center"))
        self.put(self.tiles, join(tiles))
        self.put(self.letters, join(letters))
        self.put(self.right, join(right))
        self.put(self.wrong, join(wrong))
        # How much each earlier step still counts.
        echoes = self.net.echoes(now)
        self.share = echoes / max(echoes.max(), 1e-12)
        self.put(self.bars, boxes([(places[i] - 0.3, places[i] + 0.3, -1.55, -1.55 + 0.02 + 0.85 * s) for i, s in enumerate(self.share)]))
        small += [text("how much each letter still shapes the memory", (places[0] - 0.3, -1.85), 0.25)]
        self.put(self.small, join(small))
        self.put(self.now, outline((places[now] - 0.45, places[now] + 0.45, -0.45, 0.45)))

    def touched(self, a, b):
        if self.folded():
            at = np.arange(self.steps()) - (self.steps() - 1) / 2
            hit = np.flatnonzero((np.abs(at - a) < 0.5) & (-1.6 < b < 0.5))
        else:
            hit = np.flatnonzero(np.abs(self.columns() - a) < self.GAP / 2)
        if not len(hit):
            return False
        self.jump(hit[0] + 0.25)
        return True

    def heard(self, s):
        if re.fullmatch(r"(?:(?:train|learn|try|do|start)(?: it| this)? (?:again|over|from scratch)|re-?train(?: it)?|restart(?: .*)?|again|(?:new|different|random) weights|forget everything)", s):
            self.seed += 1
            self.fresh_net()
            self.play(True)
            return "learning again from scratch"
        if re.search(r"\b(?:word|spell)\b", s) and (word := ml.read_word(s)) or (m := re.fullmatch(r"(?:now |try |use |do |what about |how about |change it to |make it )+(?:the word )?([a-z]{2,12})", s)) and not re.search(rf"\b(?:{'|'.join(w for o in self.options for w, *_ in o[4])})\b", s) and (word := m[1]):
            self.update({"word": word})
            self.restart()
            return f"spelling {word}"
        return None

    def formulas(self):
        if self.net.cell == "lstm":
            return r"c_t = f_t c_{t-1} + i_t \tilde{c}_t", r"h_t = o_t \tanh(c_t)"
        return r"h_t = \tanh(W x_t + U h_{t-1} + b)", r"y_t = \mathrm{softmax}(V h_t)"

    def readout(self):
        now = min(int(self.t.value + 1e-9), self.steps() - 1)
        run = self.net.run()
        chances, letters = run[now][3], self.net.letters
        best = chances.argsort()[::-1][:3]
        lines = [f"after “{self.word[:now + 1]}”: " + ", ".join(f"{letters[i]} {100 * chances[i]:.0f}%" for i in best)]
        if self.net.cell == "lstm":
            f, i, o = (float(g.mean()) for g in run[now][2][:3])
            lines.append(f"keeps {100 * f:.0f}%, lets in {100 * i:.0f}%, shows {100 * o:.0f}%")
        wrong = sum(int(p.argmax()) != want for (*_, p), want in zip(run, self.net.wants))
        lines.append(f"learning: round {self.net.rounds // 10 * 10}" if self.loss >= 0.05 and self.net.rounds < self.enough else "every letter right" if not wrong else f"{wrong} wrong: try more memory")
        return lines


# ---- Hopfield networks ------------------------------------------------------

class Hopfield(Learning):
    """Every pixel is a neuron joined to all the others; together they fall back to a picture they remember."""
    about, title = "hopfield", "Hopfield network"
    dials = (("noise", "pixels flipped", 20, 0, 50, r"noise|damage|noise level|pixels flipped|flipped pixels", "noise"),)
    options = (("rule", "learned by", {"Hebb's rule": "hebb", "projection": "projection"}, "hebb", ((r"(?:the )?hebb\w*(?: s)?(?: rule| learning)?", "hebb", "Hebb's rule"), (r"(?:the )?(?:projection|pseudo-? ?inverse)(?: rule)?", "projection", "the projection rule"))),
               ("joins", "connections", {"show": True, "hide": False}, True, ((r"(?:hide|no|without)(?: the)? (?:connections|lines|weights|links)", False, "connections hidden"), (r"(?:show|with)(?: the)? (?:connections|lines|weights|links)|connections", True, "connections shown"))), MOTION)
    also = ("pictures",)
    parts_called = (("on pixels", r"(?:the )?(?:(?:on|blue|lit) (?:pixels|neurons)|picture)", "on", 1), ("connections", r"(?:the )?(?:connections|weights|lines|links)", "plus minus", 1), ("energy", r"(?:the )?energy(?: graph| curve| line)?", "slope", 0))
    MOST = 8
    PACE = 60  # neurons looked at each second

    def begin(self, params):
        self.off, self.on = self.piece(Fill("#2A3240")), self.piece(Fill(style.MAIN))
        self.plus, self.minus = self.piece(Fill(style.MAIN, 0.5)), self.piece(Fill(style.ACCENT, 0.5))
        self.at_now = self.piece(Stroke(style.INK, 4))
        self.minis, self.names, self.frame = self.piece(Fill(style.MAIN)), self.piece(Fill(style.INK)), self.piece(Stroke(style.GOOD, 4))
        self.slope, self.tip = self.piece(Stroke(style.GOOD, 4)), self.piece(Fill(style.INK))
        names = params.get("pictures") or ("X", "O", "T")
        self.pictures = self.named(names)
        self.seed, self.target, self.noised, self.ruled = 0, 0, None, None
        self.warning = ""

    def named(self, names):
        for name in names:
            if name not in ml.SHAPES and name not in ml.FONT:
                raise RequestError(f"I don't have a picture called “{name}”. I have letters, digits, {', '.join(ml.SHAPES)}.")
        if len(names) > self.MOST:
            raise RequestError(f"I can show up to {self.MOST} stored pictures.")
        return [(name, ml.picture_of(name)) for name in names]

    def setup(self, params):
        wanted = [p for _, p in self.named(params.get("pictures") or ("X", "O", "T"))]
        if "rule" not in params and not all(ml.holds(ml.store(wanted), p) for p in wanted):
            params = params | {"rule": "projection"}  # too alike for the simple rule
        super().setup(params)
        self.d["noise"].show = lambda v: f"{v:.0f}%"
        self.d["noise"].increment = 5
        self.d["noise"].draw()

    def update(self, params):
        if "pictures" in params:
            self.pictures, self.target = self.named(params["pictures"]), 0
            self.ruled = None
        super().update(params)
        if "pictures" in params:
            self.scramble()

    def carry_over(self):
        return {k: v for k, v in super().carry_over().items()} | {"pictures": tuple(n for n, _ in self.pictures if n in ml.SHAPES or n in ml.FONT) or ("X", "O", "T")}

    def settle(self):
        if self.ruled != self.o["rule"].value:
            self.weights, self.ruled = ml.store([p for _, p in self.pictures], self.o["rule"].value), self.o["rule"].value
            if self.noised is not None:
                self.scramble()
        if self.noised != self.v("noise"):
            self.scramble()

    def scramble(self):
        """Start again from a damaged copy of one of the pictures."""
        self.noised = self.v("noise")
        self.start(ml.noisy(self.pictures[self.target][1], self.noised / 100, self.seed))

    def start(self, pixels):
        self.s = np.array(pixels, float)
        self.looked, self.calm, self.wait = 0, 0, 0.7
        self.energies = [ml.energy(self.weights, self.s)]
        self.dirty = True

    def learn(self, pictures):
        self.pictures = pictures
        self.target = min(self.target, len(pictures) - 1)
        self.weights = ml.store([p for _, p in pictures], self.o["rule"].value)

    def key(self):
        return tuple(n for n, _ in self.pictures), ()

    def state(self):
        return tuple((n, tuple(p)) for n, p in self.pictures), tuple(int(v) for v in self.s), self.looked, self.calm, tuple(self.energies), self.seed, self.target, self.noised, self.ruled

    def put_back(self, state):
        pictures, s, self.looked, self.calm, energies, self.seed, self.target, self.noised, self.ruled = state
        self.pictures = [(n, tuple(p)) for n, p in pictures]
        self.s, self.energies = np.array(s, float), list(energies)
        self.weights = ml.store([p for _, p in self.pictures], self.ruled)
        self.wait = 0.0

    # -- Running --

    def order(self, sweep: int) -> np.ndarray:
        return np.random.default_rng([self.seed, sweep]).permutation(len(self.s))

    @property
    def settled(self) -> bool:
        return self.calm >= len(self.s)

    def step(self, dt):
        self.settle()
        if self.playing and not self.settled:
            self.wait -= dt
            while self.wait < 0 and not self.settled:
                self.wait += 1 / self.PACE
                sweep, k = divmod(self.looked, len(self.s))
                i = self.order(sweep)[k]
                pull = self.weights[i] @ self.s
                new = self.s[i] if abs(pull) < 1e-12 else np.sign(pull)
                self.calm = self.calm + 1 if new == self.s[i] else 0
                self.s[i] = new
                self.looked += 1
                self.energies.append(ml.energy(self.weights, self.s))
            self.dirty = True
        super().step(dt)

    # -- Drawing --
    RIGHT, EDGE = 10.3, 18.4

    def cell(self, i):
        r, c = np.divmod(np.asarray(i), ml.GRID)
        return np.column_stack([np.atleast_1d(c) + 0.5, ml.GRID - 0.5 - np.atleast_1d(r)])

    def tiles(self):
        """Where each stored picture goes: (left, bottom, size of a pixel)."""
        count = len(self.pictures)
        across = max(3, -(-count // 2)) if count > 3 else 3
        wide = (self.EDGE - self.RIGHT) / across
        if count <= 3:
            size = min(0.86 * wide, 3.0) / ml.GRID
            return [(self.RIGHT + i * wide, 5.15, size) for i in range(count)]
        size = min(0.86 * wide, 1.75) / ml.GRID
        return [(self.RIGHT + (i % across) * wide, 7.05 - (i // across) * 2.55, size) for i in range(count)]

    def picture(self, sheet):
        sheet.add("lines", 0, corners([(self.RIGHT, 3.3), (self.RIGHT, 0.0), (self.EDGE - 0.2, 0.0)]))
        sheet.add("muted", 0, text("energy", (self.RIGHT + 0.15, 3.35), 0.45), text("neurons looked at", (self.EDGE - 0.2, -0.55), 0.42, "right"))
        self.extent = (-0.2, self.EDGE, -0.6, 9.2)
        return 1

    def redraw(self):
        super().redraw()
        every = self.cell(np.arange(len(self.s)))
        sides = lambda c: np.column_stack([c[:, 0] - 0.46, c[:, 0] + 0.46, c[:, 1] - 0.46, c[:, 1] + 0.46])  # noqa: E731
        self.put(self.on, boxes(sides(every[self.s > 0])) if (self.s > 0).any() else None)
        self.put(self.off, boxes(sides(every[self.s < 0])) if (self.s < 0).any() else None)
        busy = self.looked > 0 and not self.settled
        for piece in (self.plus, self.minus, self.at_now):
            self.put(piece, None)
        if busy:
            sweep, k = divmod(self.looked - 1, len(self.s))
            i = self.order(sweep)[k]
            self.put(self.at_now, outline(sides(every[[i]])[0]))
            if self.o["joins"].value:
                # Each neighbour pulls towards on (blue) or off (yellow); the strongest are enough to see.
                pull = self.weights[i] * self.s
                top = np.argsort(-np.abs(pull))[:30]
                thick = 0.16 * np.abs(pull[top]) / max(np.abs(pull).max(), 1e-9)
                for piece, chosen in ((self.plus, pull[top] > 0), (self.minus, pull[top] < 0)):
                    self.put(piece, links(every[top[chosen]], np.tile(every[i], (chosen.sum(), 1)), thick[chosen]))
        rows, names, match = [], [], self.match()
        frame = None
        for k, ((left, low, size), (name, bits)) in enumerate(zip(self.tiles(), self.pictures)):
            on = every[np.array(bits) > 0] * size + [left, low]
            rows.append(np.column_stack([on[:, 0] - size / 2, on[:, 0] + size / 2 + 0.01, on[:, 1] - size / 2, on[:, 1] + size / 2 + 0.01]))
            names.append(text(name, (left + 4.5 * size, low - 0.42), 0.42, "center"))
            if match == (k, 1):
                frame = outline((left - 0.08, left + 9 * size + 0.08, low - 0.08, low + 9 * size + 0.08))
        self.put(self.minis, boxes(np.concatenate(rows)))
        self.put(self.names, join(names))
        self.put(self.frame, frame)
        e = np.array(self.energies)
        low, high = min(e.min(), min(ml.energy(self.weights, np.array(p, float)) for _, p in self.pictures)), e.max()
        xs = self.RIGHT + (self.EDGE - 0.6 - self.RIGHT) * np.arange(len(e)) / max(len(e) - 1, 120)
        ys = 0.15 + 2.9 * (e - low) / max(high - low, 1e-9)
        self.put(self.slope, corners(np.column_stack([xs, ys])) if len(e) > 1 else None)
        self.put(self.tip, discs([[xs[-1], ys[-1], 0.15]]))

    def match(self) -> tuple[int, int] | None:
        """Which stored picture is showing, and 1, or -1 if it's the negative of it."""
        for k, (_, bits) in enumerate(self.pictures):
            for sign in (1, -1):
                if (self.s == sign * np.array(bits)).all():
                    return k, sign
        return None

    # -- The mouse --

    def pixel(self, a, b):
        return int((ml.GRID - 1 - int(b)) * ml.GRID + int(a)) if 0 <= a < ml.GRID and 0 <= b < ml.GRID else None

    def grab(self, point):
        if not self.plane.contains(point):
            return None
        i = self.pixel(*self.plane.to_maths(point)[:2])
        return Brush(self, i) if i is not None else Tap(self, point)

    def touched(self, a, b):
        for k, (left, low, size) in enumerate(self.tiles()):
            if left <= a <= left + 9 * size and low - 0.5 <= b <= low + 9 * size:
                self.show(k)
                return True
        return False

    def show(self, k):
        self.seed, self.target = self.seed + 1, k
        self.scramble()
        self.play(True)

    def find(self, name) -> int:
        for k, (n, _) in enumerate(self.pictures):
            if n.lower() == name.lower():
                return k
        raise RequestError(f"It hasn't stored “{name}”. It knows {', '.join(n for n, _ in self.pictures)}.")

    def heard(self, s):
        one = r"(?:the |an? )?(?:letter |digit |number |picture |pattern |shape )*([a-z0-9]|" + "|".join([*ml.SHAPES, r"yours \d"]) + ")(?: (?:picture|pattern|shape))?"
        if m := re.fullmatch(rf"(?:remember|store|save|memori[sz]e|learn|add|keep) (?:this|it|that|what i drew|my drawing|(?:this|the current) (?:one|picture|pattern|drawing|state))(?: (?:as|too|pattern|picture))*", s):
            count = 1 + sum(n.startswith("yours") for n, _ in self.pictures)
            self.add(f"yours {count}", tuple(int(v) for v in self.s))
            return "remembered"
        if m := re.fullmatch(rf"(?:also )?(?:remember|store|memori[sz]e|learn|add|teach it|include)(?: also)? {one}(?: too| as well)?", s):
            name = m[1].upper() if len(m[1]) == 1 else m[1]
            self.named([name])
            self.add(name, ml.picture_of(name))
            self.scramble()
            return f"{name} stored"
        if m := re.fullmatch(rf"(?:add|store|remember|learn) (?:another|a|one more|1 more|a new)(?: (?:letter|picture|pattern|digit|shape|memory))?(?: too)?", s):
            have = {n for n, _ in self.pictures}
            best = max((n for n in [*ml.FONT, *ml.SHAPES] if n not in have), key=lambda n: -max(abs(np.dot(ml.picture_of(n), p)) for _, p in self.pictures))
            self.add(best, ml.picture_of(best))
            self.scramble()
            return f"{best} stored"
        if m := re.fullmatch(rf"(?:forget|remove|delete|drop|take out|take away)(?: (?:it|the last(?: one| picture| letter| pattern)?)|(?: {one}))", s):
            k = self.find(m[1]) if m[1] else len(self.pictures) - 1
            if len(self.pictures) == 1:
                raise RequestError("It needs at least 1 picture to remember.")
            gone = self.pictures[k][0]
            self.learn([*self.pictures[:k], *self.pictures[k + 1:]])
            self.scramble()
            return f"{gone} forgotten"
        if m := re.fullmatch(r"(?:make it |with |add |use |set it to |try )*(\d+) ?(?:%|percent)(?: (?:noise|noisy|damaged?|flipped|wrong|of (?:the |them|it)?(?:pixels)?(?: flipped)?))?", s):
            self.update({"noise": int(m[1])})
            return f"{m[1]}% flipped"
        if m := re.fullmatch(r"(?:(?:flip|damage|change|add) )?(?:a (?:few|lot) )?(more|fewer|less|no)(?: of)?(?: the)? (?:pixels|noise|damage)(?: flipped)?|(?:without|remove (?:the|all)(?: the)?) (?:noise|damage)", s):
            now = self.v("noise")
            self.update({"noise": 0 if m[1] in (None, "no") else min(now + 10, 50) if m[1] == "more" else max(now - 10, 0)})
            return f"{self.v('noise')}% flipped"
        if m := re.fullmatch(rf"(?:show|recall|start (?:from|with|at)|try|use|go to|damage|scramble|break|what about|find|recogni[sz]e)(?: me)?(?: a| an)?(?: noisy| damaged| broken)? {one}", s):
            self.show(self.find(m[1]))
            return f"a damaged {m[1]}"
        if re.fullmatch(r"(?:(?:run|try|do|start|recall|scramble|go|damage)(?: it| this)?(?: again| over)?|again|restart|more damage|another (?:go|try|1)|shuffle(?: it)?|next(?: 1)?|(?:recall )?(?:another|the next)(?: 1| picture| letter| pattern)?)", s) and s not in ("start", "go", "run"):
            self.show((self.target + 1) % len(self.pictures) if re.search(r"next|another (?:1|pic|let|pat)|another$", s) else self.target)
            return "again"
        if re.fullmatch(r"(?:clear|blank|wipe|empty)(?: (?:the )?(?:grid|pixels|picture|it))?|(?:a )?blank (?:grid|picture)", s):
            self.play(False)
            self.start((-1,) * len(self.s))
            return "a blank grid to draw on"
        if re.fullmatch(r"(?:random|(?:start )?(?:from |with )?(?:a )?(?:random|completely random)(?: (?:picture|pixels|state|noise|start))?|randomi[sz]e(?: it)?)", s):
            self.seed += 1
            self.start(np.where(np.random.default_rng(self.seed).random(len(self.s)) < 0.5, 1, -1))
            self.play(True)
            return "random pixels"
        return None

    def add(self, name, bits):
        if len(self.pictures) >= self.MOST:
            raise RequestError(f"I can show up to {self.MOST} stored pictures.")
        if any(tuple(p) == tuple(bits) or n == name for n, p in self.pictures):
            raise RequestError("It already remembers that one.")
        self.learn([*self.pictures, (name, tuple(bits))])
        self.target = len(self.pictures) - 1

    def formulas(self):
        return r"s_i = \mathrm{sign}\left(\sum_j w_{ij} s_j\right)", r"E = -\frac{1}{2} \sum_{i,j} w_{ij} s_i s_j"

    def readout(self):
        shaky = [n for n, p in self.pictures if not ml.holds(self.weights, p)]
        lines = [f"{len(self.s)} neurons, {len(self.pictures)} stored"]
        if self.settled:
            match = self.match()
            lines.append("settled on something it made up" if match is None else f"settled: it remembered {self.pictures[match[0]][0]}" if match[1] > 0 else f"settled on the negative of {self.pictures[match[0]][0]}")
        elif not self.playing:
            lines.append("paused")
        else:
            lines.append("each neuron goes with the others' pull")
        if shaky:
            lines += [f"too alike to hold {', '.join(shaky[:3])}" + (": try projection" if self.ruled == "hebb" else "")]
        else:
            lines += ["click pixels to change them"]
        return lines


class Brush:
    """Turning pixels on or off by clicking and dragging over them."""

    def __init__(self, visual, i):
        self.visual = visual
        visual.remember_now()
        self.wanted = -visual.s[i]
        visual.held = True
        self.paint(i)

    def paint(self, i):
        visual = self.visual
        if visual.s[i] != self.wanted:
            s = visual.s.copy()
            s[i] = self.wanted
            visual.start(s)

    def drag(self, point):
        i = self.visual.pixel(*self.visual.plane.to_maths(point)[:2])
        if i is not None:
            self.paint(i)

    def release(self):
        self.visual.held = False


# ---- Gradient descent -------------------------------------------------------

class Descent(Timed):
    """Walking downhill, in the steepest direction each time."""
    about, title, what = "descent", "Gradient descent", "step"
    across = up = True
    seconds_each, rest = 0.28, 8.0
    uses = [f"h{k}" for k in range(8)] + "main ink muted".split()
    options = (("method", "method", {"plain": "plain", "momentum": "momentum", "Adam": "adam"}, "plain", tuple((rf"(?:with |use |using )?(?:the )?(?:{words})(?: method| optimi[sz]er| descent)?", name, name) for name, words in ml.METHOD_WORDS)),
               ("land", "going down", {"bowl": "bowl", "valley": "valley", "2 dips": "two dips", "saddle": "saddle", "bumpy": "bumpy"}, "bowl", tuple((rf"(?:an? |the )?(?:{words})(?: surface| landscape| function| shape)?", name, name) for name, words in ml.LAND_WORDS)), MOTION)
    also = ("height", "rate")
    parts_called = (("path", r"(?:the )?(?:path|route|trail|steps|walk)", "trail", 0), ("level curves", r"(?:the )?(?:level curves?|contours?(?: lines)?|rings)", " ".join(f"layers.h{k}" for k in range(8)), 0), ("curve", r"(?:the )?(?:curve|function|graph|loss)", "layers.main", 0))

    def begin(self, params):
        self.height, self.start, self.known = None, (-4.0, 1.9), None
        self.chosen_rate = False  # until someone sets it, the rate is one that works
        self.trail, self.dots = self.piece(Stroke(style.ACCENT, 4)), self.piece(Fill(style.ACCENT))
        self.way = self.piece(Fill(style.THIRD))
        self.ball, self.grip = self.piece(Fill(style.INK)), self.piece(Fill(style.HANDLE))

    def setup(self, params):
        for k in range(8):
            LAYERS.setdefault(f"h{k}", lambda k=k: Stroke(blend(style.MAIN, "#33405A", k / 7), 2.6))
        super().setup(params)

    def extra_controls(self):
        self.rate = Slider("learning rate", 0.3, 0.01, 4.0, 0.01, lambda v: f"{v:.2f}")
        return [self.rate, *super().extra_controls()]

    def update(self, params):
        if "rate" in params:
            if not 0.001 <= params["rate"] <= 4:
                raise RequestError("The learning rate can be 0.01 to 4 here.")
            set_slider(self.rate, max(params["rate"], 0.01))
            self.chosen_rate = True
        if "height" in params:
            self.height = params["height"]
            if self.flat:  # one letter: a curve to roll down
                letter = next(iter(self.height.free_symbols), X)
                self.height = self.height.subs(letter, X)
                if abs(self.start[0]) > 3:
                    self.start = (-3.0, 0.0)
        elif "land" in params:
            self.height = None
        super().update({k: v for k, v in params.items() if k not in ("height", "rate")})
        if {"height", "land", "method", "rate"} & set(params):
            self.restart()

    def carry_over(self):
        return super().carry_over() | ({"height": self.height} if self.height is not None else {}) | ({"rate": self.rate.target} if self.chosen_rate else {})

    @property
    def expr(self):
        return self.height if self.height is not None else ml.LANDSCAPES[self.o["land"].value]

    @property
    def flat(self) -> bool:
        return len(self.expr.free_symbols) < 2

    def key(self):
        return (self.expr,), ()

    def state(self):
        return self.start, self.height, self.chosen_rate

    def put_back(self, state):
        self.start, self.height, self.chosen_rate = tuple(state[0]), state[1], state[2]

    def choose(self, choice, value, note):
        run = super().choose(choice, value, note)

        def chosen():
            if choice is self.o["land"]:
                self.height = None
            return run()
        return chosen

    def settle(self):
        if self.height is not None and self.o["land"].value is not None and self.known and self.known[1] == "own" and self.known[2] != self.o["land"].value:
            self.height = None  # clicked another shape
        elif self.height is not None:
            self.o["land"].set(None)
            self.o["land"].draw()
        what = self.expr, self.o["method"].value
        if self.known is None or self.known[0] != self.expr:
            self.prepare_maths()
        if what != getattr(self, "suited", what) or self.known is None:
            self.suit_rate()
        self.suited = what
        asked = self.expr, "own" if self.height is not None else "listed", self.o["land"].value, self.start, self.rate.target, self.o["method"].value
        if asked != self.known:
            self.known = asked
            self.path = self.walk(self.rate.target)
        super().settle()

    def walk(self, rate):
        return ml.descend(self.slope, self.start[:1] if self.flat else self.start, rate, self.o["method"].value)

    def suit_rate(self):
        """Start with the biggest of a few rates that doesn't fly off, unless one was asked for."""
        if self.chosen_rate:
            return
        for rate in (0.3, 0.1, 0.03, 0.01):
            path = self.walk(rate)
            if len(path) > ml.STEPS and float(self.level(*path[-1])) <= float(self.level(*path[0])) and np.abs(path).max() < 9:
                break
        set_slider(self.rate, rate)

    def prepare_maths(self):
        letters = [X] if self.flat else [X, Y]
        f = sp.lambdify(letters, self.expr, "numpy")
        slopes = [sp.lambdify(letters, sp.diff(self.expr, v), "numpy") for v in letters]

        def level(*at):
            with np.errstate(all="ignore"):
                return np.broadcast_to(np.asarray(f(*at), float), np.broadcast(*at).shape).copy()

        def slope(at):
            with np.errstate(all="ignore"):
                return np.array([float(g(*at)) for g in slopes])
        self.level, self.slope = level, slope
        start = np.array(self.start[:len(letters)], float)
        if not (np.isfinite(level(*start)).all() and np.isfinite(slope(start)).all()):
            self.start = (2.0, 1.0)
            if not np.isfinite(level(*np.array(self.start[:len(letters)]))).all():
                raise RequestError("I can't start on that function. Try: gradient descent on x^2 + y^2")

    def steps(self):
        return len(self.path) - 1

    def picture(self, sheet):
        if self.flat:
            xs = np.linspace(-12, 12, 2400)
            ys = self.level(xs)
            good = np.isfinite(ys) & (np.abs(ys) < 1e4)
            edges = np.flatnonzero(np.diff(np.r_[0, good.astype(int), 0]))
            sheet.add("main", 0, *(corners(np.column_stack([xs[a:b], ys[a:b]])) for a, b in zip(edges[::2], edges[1::2]) if b - a > 1))
            return 1
        xs, ys = np.linspace(-9, 9, 181), np.linspace(-5, 5, 101)
        heights = np.ma.masked_invalid(self.level(*np.meshgrid(xs, ys)))
        seen = heights[20:81, 35:146].compressed()
        low, high = np.percentile(seen, [0, 97]) if len(seen) else (0, 1)
        made = contourpy.contour_generator(xs, ys, heights)
        for k, level in enumerate(low + (high - low) * ((np.arange(16) + 0.35) / 16) ** 2):  # closer together near the bottom
            sheet.add(f"h{k // 2}", k, *(corners(line) for line in made.lines(level) if len(line) > 1))
        return 16

    def framing(self):
        self.draft()
        if not self.flat:
            half = 5.4
            return (-half, half), (-half / flat_plane_ratio(), half / flat_plane_ratio())
        xs = np.linspace(-5, 5, 400)
        ys = self.level(xs)
        ys = ys[np.isfinite(ys)]
        low = np.percentile(ys, 1)
        high = max(float(self.level(np.array(self.start[0]))), low + 0.04 * (np.percentile(ys, 97) - low), low + 0.5)
        pad = 0.15 * (high - low)
        return (-5.0, 5.0), (low - pad, high + 2 * pad)

    def places(self, at) -> np.ndarray:
        """Where points of the walk are on the picture."""
        at = np.asarray(at, float)
        return np.column_stack([at[:, 0], self.level(at[:, 0])]) if self.flat else at

    def redraw(self):
        super().redraw()
        plane, t = self.plane, min(self.t.value, self.steps())
        k, part = int(t + 1e-9), t - int(t + 1e-9)
        walked = self.path[:k + 1]
        now = walked[-1] + (self.path[k + 1] - walked[-1]) * part if k < self.steps() else walked[-1]
        screen = plane.to_screen(*self.places([*walked, now]).T)
        screen = np.clip(screen, -40, 40)
        self.trail.draw(corners(screen)) if len(screen) > 1 else self.trail.draw()
        self.dots.draw(discs(np.column_stack([screen[1:-1], np.full(max(len(screen) - 2, 0), 0.055)]))) if len(screen) > 2 else self.dots.draw()
        self.ball.draw(circle(screen[-1], 0.12))
        self.grip.draw(circle(screen[0], 0.11))
        g = self.slope(now)
        size = np.linalg.norm(g)
        long = 0.9 * np.tanh(size)  # on the screen
        if size > 1e-6 and long > 0.12:
            way = np.array([-np.sign(g[0]), 0]) if self.flat else -g / size * [plane.x_scale, plane.y_scale]
            self.way.draw(arrow(screen[-1], screen[-1] + long * way / np.hypot(*way), 0.06))
        else:
            self.way.draw()

    def handle_at(self, a, b, near):
        place = self.places([self.start[:1 if self.flat else 2]])[0]
        if np.hypot((place[0] - a) * self.plane.x_scale, (place[1] - b) * self.plane.y_scale) > 0.25:
            return None
        return Pull(self, self.move_start)

    def variables(self):
        def put(i):
            return lambda v: self.move_start(*(v if k == i else old for k, old in enumerate(self.start[:2])))
        ends = ((-8.0, 8.0),) if self.flat else ((-8.0, 8.0), (-4.5, 4.5))
        return [Variable(f"start ${name}$", lambda i=i: float(self.start[i]), put(i), low, high, 0.1, across=len(ends)) for i, (name, (low, high)) in enumerate(zip("xy", ends))]

    def move_start(self, a, b):
        a, b = round(float(np.clip(a, -8, 8)), 2), round(float(np.clip(b, -4.5, 4.5)), 2)
        if np.isfinite(self.slope((a,) if self.flat else (a, b))).all():
            self.start = (a, self.start[1]) if self.flat else (a, b)
            self.restart()

    def touched(self, a, b):
        self.move_start(a, b)
        return True

    def knobs(self):
        return [Knob("learning rate", r"\b(?:the )?(?:learning rate|rate|step size)\b", lambda: self.rate.target, self.put_rate, 0.01, 4.0, nudge=None, more=r"\b(?:faster|bigger steps)\b", less=r"\b(?:slower|smaller steps)\b"), *super().knobs()]

    def put_rate(self, value):
        self.chosen_rate = True
        set_slider(self.rate, value)
        self.restart()

    def heard(self, s):
        if m := re.fullmatch(rf"(?:now |please )?(?:start|begin|drop it|put it|put the ball|start it|move the start|set the start)(?: again)?(?: (?:at|from|to))? (?:x = )?\(?({NUM})(?:[ ,]+(?:and )?(?:y = )?({NUM}))?\)?", s):
            a, b = float(m[1]), float(m[2]) if m[2] else self.start[1]
            if abs(a) > 8 or abs(b) > 4.5:
                raise RequestError("It can start with x from -8 to 8 and y from -4.5 to 4.5.")
            self.move_start(a, b)
            return f"starting at {a:g}" + ("" if self.flat else f", {b:g}")
        if re.fullmatch(r"(?:(?:run|try|do|go|start|roll)(?: it| this)?(?: down)? (?:again|over)|again|restart(?: .*)?)", s):
            self.restart()
            self.play(True)
            return "from the start"
        return None

    def formulas(self):
        rate, grad = f"{self.rate.target:g}", "f'(x)" if self.flat else r"\nabla f"
        rule = {"plain": rf"x \leftarrow x - {rate}\,{grad}", "momentum": rf"v \leftarrow 0.9v + {grad},\ \ x \leftarrow x - {rate}v", "adam": rf"x \leftarrow x - {rate}\,\hat{{m}} / \sqrt{{\hat{{v}}}}"}[self.o["method"].value]
        return rf"f = {sp.latex(self.expr)}", rule

    def readout(self):
        k = min(int(self.t.value + 1e-9), self.steps())
        at = self.path[k]
        where = ", ".join(f"{v:.2f}" for v in at).replace("-", "−")
        height = float(self.level(*at))
        flew = len(self.path) < ml.STEPS + 1
        last = float(np.linalg.norm(self.slope(self.path[-1])))
        end = ["the steps are too big: it flies off"] if flew else ["it reaches the bottom of a dip" if last < 0.02 else "it's still going after 60 steps"]
        return [f"at ({where}), height ${number(height, 3)}$" if not self.flat else f"at {where}, height ${number(height, 3)}$", *(end if k >= self.steps() else ["the arrow points downhill"])]


# ---- Convolution ------------------------------------------------------------

class Convolution(Timed):
    """A small filter slid over a picture: what a convolutional network's first layer does."""
    about, title, what = "convolution", "Convolution", "place"
    first, seconds_each, rest = 1, 0.3, 6.0
    dials = (("stride", "stride", 1, 1, 3, r"strides?", "stride"), ("pad", "padding", 0, 0, 2, r"padding|pad", "padding"))
    options = (("kernel", "filter finds", {"| edges": "upright", "− edges": "level", "outlines": "outline", "blur": "blur", "max": "max"}, "upright", tuple((rf"(?:an? |the )?(?:{words})(?: filter| kernel| detector)?", name, name) for name, words in ml.FILTER_WORDS)), MOTION)
    also = ("image",)
    parts_called = (("filter", r"(?:the )?(?:filter|kernel)", "weights.pieces", 1), ("window", r"(?:the )?(?:window|patch)", "window", 0), ("output", r"(?:the )?(?:output|feature map|result)", "made.pieces", 1))

    def begin(self, params):
        self.image = ml.eight_by_eight("square")
        self.pixels, self.weights, self.made = self.piece(Shades()), self.piece(Shades()), self.piece(Shades())
        self.beams = self.piece(Fill(style.ACCENT, 0.16))
        self.window = self.piece(Stroke(style.ACCENT, 5))
        self.figures, self.dark = self.piece(Fill(style.INK)), self.piece(Fill(style.BACKGROUND))

    def update(self, params):
        if params.get("kernel") == "max" and "stride" not in params:
            params = params | {"stride": 2}  # as pooling is usually done
        if "image" in params:
            name = params["image"]
            if isinstance(name, str):
                if name not in ml.FONT and name not in ("square", "cross"):
                    raise RequestError("I have letters, digits, a square and a cross.")
                name = ml.eight_by_eight(name)
            self.image = tuple(tuple(int(v) for v in row) for row in name)
        super().update({k: v for k, v in params.items() if k != "image"})

    def carry_over(self):
        return super().carry_over() | {"image": self.image}

    def state(self):
        return self.image

    def put_back(self, state):
        self.image = tuple(tuple(row) for row in state)

    def settle(self):
        made = self.image, self.o["kernel"].value, self.v("stride"), self.v("pad")
        if getattr(self, "worked", None) != made:
            self.worked, self.out = made, ml.convolve(self.image, *made[1:])
        super().settle()

    def steps(self):
        return self.out.size

    def key(self):
        return super().key() + (self.image,)

    forgets = False

    def grids(self):
        """(left, bottom, size of a cell, cells across) for the picture, the filter and the result."""
        n, m = 8 + 2 * self.v("pad"), len(self.out)
        k = self.filter_size()
        cell = 8 / n
        small = min(8 / m, 1.0)
        return (0.0, 0.0, cell, n), (11.0 - 0.55 * k, 4 - 0.55 * k, 1.1, k), (14.0 + 4 - small * m / 2, 4 - small * m / 2, small, m)

    def filter_size(self):
        return 2 if self.o["kernel"].value == "max" else 3

    def picture(self, sheet):
        for (left, low, size, n), words in zip(self.grids(), ("picture", "filter", "result")):
            sheet.add("muted", 0, text(words, (left + n * size / 2, low + n * size + 0.25), 0.55, "center"))
        self.extent = (-0.2, 22.2, -1.2, 9.3)
        return 1

    @staticmethod
    def cells(grid):
        """Edges of every cell, along the top row first."""
        left, low, size, n = grid
        r, c = np.divmod(np.arange(n * n), n)
        g = 0.03 * size
        return np.column_stack([left + c * size + g, left + (c + 1) * size - g, low + (n - 1 - r) * size + g, low + (n - r) * size - g])

    def redraw(self):
        super().redraw()
        image, kernel, out = self.grids()
        name, k = self.o["kernel"].value, self.filter_size()
        padded = np.pad(np.array(self.image, float), self.v("pad"))
        self.pixels.draw(self, padded, self.cells(image), boxes)
        weights = np.ones((2, 2)) * 0.25 if name == "max" else np.array(ml.FILTERS[name], float)
        self.weights.draw(self, weights / np.abs(weights).max() * 0.5, self.cells(kernel), boxes)
        done = min(int(self.t.value + 1e-9) + 1, self.out.size)
        flat = self.out.ravel()
        scale = max(np.abs(flat).max(), 1e-9)
        self.made.draw(self, flat[:done] / scale, self.cells(out)[:done], boxes)
        figures, dark = [], []

        def label(words, box, size, shade):  # dark on a bright cell, and bright on a dark one
            (dark if abs(shade) > 0.55 else figures).append(text(words, ((box[0] + box[1]) / 2, (box[2] + box[3]) / 2 - 0.35 * size), size, "center", max_width=0.9 * (box[1] - box[0])))
        for v, box in zip(padded.ravel(), self.cells(image)):
            label(str(int(v)), box, 0.42 * image[2], v)
        for v, box in zip(np.ravel(weights), self.cells(kernel)):
            label("max" if name == "max" else r"$\frac{1}{9}$" if name == "blur" else str(int(v)).replace("-", "−"), box, 0.5, 0)
        for v, box in zip(flat[:done], self.cells(out)):
            label(f"{v:.1f}".lstrip("0") if name == "blur" and 0 < v < 1 else f"{v:.0f}".replace("-", "−"), box, 0.42 * out[2], v / scale)
        self.put(self.figures, join(figures))
        self.put(self.dark, join(dark))
        # The window, and where what it finds goes.
        r, c = divmod(done - 1, len(self.out))
        left, low, size, n = image
        a, b = left + c * self.v("stride") * size, low + (n - r * self.v("stride")) * size
        here = (a, a + k * size, b - k * size, b)
        there = self.cells(out)[done - 1]
        self.put(self.window, join([outline(here), outline(there)]))
        self.put(self.beams, many([[(here[1], here[3]), (there[0], there[3]), (there[0], there[2]), (here[1], here[2]), (here[1], here[3])]]))

    def touched(self, a, b):
        left, low, size, n = self.grids()[0]
        c, r = int((a - left) // size) - self.v("pad"), n - 1 - int((b - low) // size) - self.v("pad")
        if 0 <= r < 8 and 0 <= c < 8:
            self.image = tuple(tuple(1 - v if (i, j) == (r, c) else v for j, v in enumerate(row)) for i, row in enumerate(self.image))
            return True
        left, low, size, n = self.grids()[2]
        c, r = int((a - left) // size), n - 1 - int((b - low) // size)
        if 0 <= r < n and 0 <= c < n:
            self.jump(r * n + c)
            return True
        return False

    def heard(self, s):
        if m := re.fullmatch(r"(?:please |now )?(?:use|show|try|make it|change (?:it|the picture) to|what about|on|a picture of|with)(?: me)?(?: (?:the|a|an|picture of))*(?: (?:letter|digit|number))? ([a-z0-9]|square|cross)(?: (?:picture|image))?", s):
            self.update({"image": m[1].upper() if len(m[1]) == 1 else m[1]})
            return f"a picture of {m[1]}"
        if re.fullmatch(r"(?:no|without|remove (?:the |all )?(?:the )?)\s?padding", s):
            self.update({"pad": 0})
            return "no padding"
        if re.fullmatch(r"(?:clear|blank|wipe|empty)(?: (?:the )?(?:picture|image|grid|it))?", s):
            self.image = ((0,) * 8,) * 8
            return "a blank picture"
        if re.fullmatch(r"(?:run|start|do|go)?(?: it)? ?(?:again|over)|restart", s):
            self.restart()
            self.play(True)
            return "from the start"
        return None

    def formulas(self):
        if self.o["kernel"].value == "max":
            return r"\mathrm{result} = \max(\mathrm{window})", ""
        n, s, p = 8, self.v("stride"), self.v("pad")
        return r"\mathrm{result} = \sum \mathrm{filter} \times \mathrm{window}", rf"\lfloor \frac{{{n} + 2 \cdot {p} - 3}}{{{s}}} \rfloor + 1 = {len(self.out)}\ \mathrm{{across}}"

    def readout(self):
        done = min(int(self.t.value + 1e-9), self.out.size - 1)
        r, c = divmod(done, len(self.out))
        value = self.out[r, c]
        k, s = self.filter_size(), self.v("stride")
        patch = np.pad(np.array(self.image, float), self.v("pad"))[r * s:r * s + k, c * s:c * s + k]
        if self.o["kernel"].value == "max":
            return [f"biggest of {', '.join(str(int(v)) for v in patch.ravel())}: {value:.0f}", "click pixels to change them"]
        used = [w for w, v in zip(np.ravel(ml.FILTERS[self.o["kernel"].value]), patch.ravel()) if v]
        total = "0" if not used else " + ".join(str(w) if w >= 0 else f"({w})" for w in used).replace("-", "−")
        lines = wrapped(f"{total} = {sum(used)}".replace("-", "−") + (f", over 9 = {value:.2f}" if self.o["kernel"].value == "blur" else ""))
        return [*lines[:2], "click pixels to change them"]


# ---- k-means ----------------------------------------------------------------

class Clusters(Timed):
    """k-means: join each point to its nearest centre, move each centre to the middle of its points, repeat."""
    about, title, what = "kmeans", "k-means clustering", "round"
    first, seconds_each, rest = 1, 1.9, 1.2
    dials = (("k", "centres (k)", 3, 1, 8, r"centres|centers|centroids|clusters|k|means", "number of centres"), ("groups", "groups in the points", 3, 1, 6, r"groups(?: in the points)?|blobs|crowds", "number of groups"))
    parts_called = (("centres", r"(?:the )?(?:centres?|centers?|centroids?)", "middles", 0), ("points", r"(?:the )?(?:points|dots|data)", " ".join(f"colours.{k}" for k in range(8)), 1))

    def begin(self, params):
        self.seed, self.data_seed, self.starts, self.made_for, self.rounds = 0, 0, None, None, []
        self.ties = [self.piece(Fill(c, 0.4)) for c in style.PALETTE[:8]]
        self.plain = self.piece(Fill(style.MUTED))
        self.colours = [self.piece(Fill(c)) for c in style.PALETTE[:8]]
        self.rings, self.middles = self.piece(Fill(style.BACKGROUND)), self.piece(Stroke(style.INK, 4))
        self.hearts = [self.piece(Fill(c)) for c in style.PALETTE[:8]]

    def scatter(self):
        """Centres starting on points picked at random."""
        spots = ml.crowds(self.v("groups"), self.data_seed)
        rng = np.random.default_rng([self.seed, self.data_seed])
        self.starts = tuple(map(tuple, spots[rng.permutation(len(spots))[:self.v("k")]].tolist()))

    def settle(self):
        wanted = self.v("groups"), self.data_seed
        if self.starts is None or len(self.starts) != self.v("k") or self.made_for and self.made_for[0] != wanted:
            self.scatter()
        if self.made_for != (wanted, self.starts):
            fresh = self.made_for is not None
            self.made_for = wanted, self.starts
            self.rounds = ml.cluster(ml.crowds(*wanted), self.starts)
            if fresh and not self.held:
                self.restart()
        super().settle()

    def steps(self):
        return len(self.rounds)

    def key(self):
        return (self.v("groups"), self.v("k")), ()

    def state(self):
        return self.seed, self.data_seed, self.starts

    def put_back(self, state):
        self.seed, self.data_seed, starts = state
        self.starts, self.made_for = tuple(map(tuple, starts)), ((self.v("groups"), self.data_seed), None)

    def restore(self, saved):
        at = saved[0]
        super().restore(saved)
        if self.starts != saved[1][2] and len(saved[1][2]) == self.v("k"):  # the sliders were put back after them
            self.starts = tuple(map(tuple, saved[1][2]))
            self.settle()
        for control, value, *limits in at[0]:
            if control is self.t:
                self.t.target = self.t.value = min(value, self.t.high)

    def picture(self, sheet):
        self.extent = (-5.1, 5.1, -2.55, 2.55)
        return 1

    def moment(self):
        """(round, centres now, how far the points have been joined up, which centre each point has)."""
        r = min(int(self.t.value + 1e-9), len(self.rounds) - 1)
        part = float(np.clip(self.t.value - r, 0, 1))
        centres, nearest = self.rounds[r]
        joined = min(part / 0.3, 1)
        if r + 1 < len(self.rounds) and part > 0.55:
            u = (part - 0.55) / 0.45
            centres = centres + (self.rounds[r + 1][0] - centres) * u * u * (3 - 2 * u)
        return r, centres, joined, nearest

    def redraw(self):
        super().redraw()
        spots = ml.crowds(self.v("groups"), self.data_seed)
        r, centres, joined, nearest = self.moment()
        old = self.rounds[r - 1][1] if r else np.full(len(spots), -1)
        which = np.where(np.arange(len(spots)) < joined * len(spots), nearest, old)
        size = 0.07
        rows = np.column_stack([spots, np.full(len(spots), size)])
        for k in range(8):
            mine = which == k
            self.put(self.colours[k], discs(rows[mine]) if mine.any() else None)
            self.put(self.ties[k], links(spots[mine], np.tile(centres[k], (mine.sum(), 1)), np.full(mine.sum(), 0.02)) if mine.any() else None)
            self.put(self.hearts[k], discs([[*centres[k], 0.13]]) if k < len(centres) else None)
        self.put(self.plain, discs(rows[which < 0]) if (which < 0).any() else None)
        self.put(self.rings, discs([[*c, 0.24] for c in centres]))
        self.put(self.middles, discs([[*c, 0.2] for c in centres]))

    def handle_at(self, a, b, near):
        centres = self.moment()[1]
        gaps = np.hypot(*(centres - [a, b]).T)
        i = int(gaps.argmin())
        if gaps[i] > max(near, 0.25):
            return None
        frozen = centres.copy()

        def move(p, q):
            frozen[i] = np.clip([p, q], (-5, -2.5), (5, 2.5))
            self.starts = tuple(map(tuple, frozen.tolist()))
            self.t.target = self.t.value = 0.0
        return Pull(self, move)

    def heard(self, s):
        if re.fullmatch(r"(?:(?:run|try|do|start|go)(?: it| this)? (?:again|over)|again|restart|(?:new|different|other|random) (?:starting (?:places|points|centres|centers)|starts?|centres|centers|centroids)|move the centres)", s):
            self.seed += 1
            self.scatter()
            self.restart()
            self.play(True)
            return "new starting places"
        if re.fullmatch(r"(?:give me |use |try |show )?(?:some )?(?:new|different|other|more) (?:points|data|dots)", s):
            self.data_seed += 1
            return "new points"
        return None

    def formulas(self):
        spots = ml.crowds(self.v("groups"), self.data_seed)
        centres, nearest = self.rounds[min(int(self.t.value + 1e-9), len(self.rounds) - 1)]
        return r"\min \sum_i |x_i - c_{\mathrm{nearest}}|^2", rf"= {ml.spread(spots, centres, nearest):.1f}"

    def readout(self):
        r = min(int(self.t.value + 1e-9), len(self.rounds) - 1)
        part = self.t.value - r
        if self.t.value >= len(self.rounds) or r == len(self.rounds) - 1 and part > 0.55:
            return [f"nothing changes: done in {len(self.rounds)} round{'' if len(self.rounds) == 1 else 's'}", "drag a centre to start elsewhere"]
        return ["each point joins its nearest centre" if part < 0.55 else "each centre moves to the middle", "drag a centre to start elsewhere"]


# ---- Activation functions ---------------------------------------------------

class Activation(Learning):
    """The bend each neuron puts on what it adds up."""
    about, title = "activation", "Activation function"
    across = up = True
    uses = "violet main ink muted".split()
    options = (("f", "function", {name: name for name in ml.ACTIVATIONS}, "sigmoid", tuple((rf"(?:an? |the )?(?:{words})(?: function)?", name, name) for name, words in ml.ACT_WORDS)),
               ("slope", "its slope", {"show": True, "hide": False}, True, ((r"(?:hide|no|without)(?: (?:the|its))? (?:slope|derivative|gradient)", False, "slope hidden"), (r"(?:show|with)?(?: (?:the|its))? ?(?:slope|derivative|gradient)", True, "slope shown"))))
    parts_called = (("curve", r"(?:the )?(?:curve|function|graph|activation)", "layers.main", 0), ("slope", r"(?:the |its )?(?:slope|derivative|gradient)", "layers.violet", 0))

    def begin(self, params):
        self.drop = self.piece(Stroke(style.MUTED, 2))
        self.slope_dot, self.dot = self.piece(Fill(style.THIRD)), self.piece(Fill(style.HANDLE))

    def extra_controls(self):
        self.z = Slider("input z", 1.0, -5.0, 5.0, 0.1, lambda v: f"{v:.1f}".replace("-", "−"))
        return [self.z]

    def parts_now(self):
        return ml.ACTIVATIONS[self.o["f"].value]

    def picture(self, sheet):
        xs = np.linspace(-12, 12, 1601)
        name = self.o["f"].value
        runs = [xs[xs < -1e-9], xs[xs > 1e-9]] if name in ("relu", "leaky", "step") else [xs]
        for run in runs:
            sheet.add("main", 0, corners(np.column_stack([run, self.parts_now()[0](run)])))
            if self.o["slope"].value:
                sheet.add("violet", 1, corners(np.column_stack([run, self.parts_now()[1](run)])))
        return 2

    def framing(self):
        self.draft()
        low, high = {"sigmoid": (-0.35, 1.35), "step": (-0.35, 1.35), "tanh": (-1.4, 1.4)}.get(self.o["f"].value, (-1.2, 4.2))
        return (-5.5, 5.5), (low, high)

    def redraw(self):
        super().redraw()
        z, (f, slope, *_), plane = self.z.value, self.parts_now(), self.plane
        at, over, steep = plane.to_screen(z, float(f(z)))[0], plane.to_screen(z, 0)[0], plane.to_screen(z, float(slope(z)))[0]
        self.drop.draw(corners([over, at, plane.to_screen(0, float(f(z)))[0]]))
        self.dot.draw(circle(at, 0.12))
        self.slope_dot.draw(*([circle(steep, 0.09)] if self.o["slope"].value else []))

    def grab(self, point):
        if self.plane.contains(point):
            at = self.plane.to_screen(self.z.value, float(self.parts_now()[0](self.z.value)))[0]
            if np.hypot(*(at - point[:2])) < 0.3:
                return Pull(self, lambda a, b: self.z.set(a))
        return None

    def knobs(self):
        return [Knob("input", r"\b(?:the )?(?:inputs?|z|points?|dot)\b", lambda: self.z.target, lambda v: set_slider(self.z, v), -5.0, 5.0)]

    @property
    def playing(self):
        return False

    def formulas(self):
        _, _, shown, slope = self.parts_now()
        return shown, slope if self.o["slope"].value else ""

    def readout(self):
        z, (f, slope, *_) = self.z.target, self.parts_now()
        lines = [f"in: {z:.1f}", f"out: {float(f(z)):.3f}"]
        if self.o["slope"].value:
            lines.append(f"slope: {float(slope(z)):.3f}" + (", so it barely learns here" if abs(float(slope(z))) < 0.05 else ""))
        return [line.replace("-", "−") for line in lines]


LEARNING = {c.about: c for c in (Mlp, Perceptron, Rnn, Hopfield, Descent, Convolution, Clusters, Activation)}
