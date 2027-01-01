"""Machine learning: the arithmetic of small networks, and reading requests for them.

Everything here is small enough to work out live with numpy. No drawing; see visuals/learning.py.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable

import numpy as np
import sympy as sp

from mathaide.analysis import x
from mathaide.graphs import y


class LearnError(ValueError):
    """What was asked for can't be shown; the message is shown to the user."""


# ---- Activation functions ---------------------------------------------------

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -60, 60)))


def _gelu(z):  # the usual close approximation
    return 0.5 * z * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))


def _slope_of(f):
    return lambda z: (f(z + 1e-5) - f(z - 1e-5)) / 2e-5


ACTIVATIONS = {  # the function, its slope, how it's written, its slope written
    "sigmoid": (sigmoid, lambda z: sigmoid(z) * (1 - sigmoid(z)), r"\sigma(z) = \frac{1}{1 + e^{-z}}", r"\sigma'(z) = \sigma(z)(1 - \sigma(z))"),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2, r"\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}", r"\tanh'(z) = 1 - \tanh^2(z)"),
    "relu": (lambda z: np.maximum(z, 0.0), lambda z: (np.asarray(z) > 0) * 1.0, r"\mathrm{ReLU}(z) = \max(0, z)", r"\mathrm{slope}\ 0\ \mathrm{or}\ 1"),
    "leaky": (lambda z: np.where(np.asarray(z) > 0, z, 0.1 * np.asarray(z)), lambda z: np.where(np.asarray(z) > 0, 1.0, 0.1), r"\max(0.1z, z)", r"\mathrm{slope}\ 0.1\ \mathrm{or}\ 1"),
    "gelu": (_gelu, _slope_of(_gelu), r"\mathrm{GELU}(z) = z\,\Phi(z)", ""),
    "step": (lambda z: (np.asarray(z) >= 0) * 1.0, lambda z: np.zeros_like(np.asarray(z, float)), r"1\ \mathrm{if}\ z \geq 0,\ \mathrm{else}\ 0", r"\mathrm{slope}\ 0"),
}


# ---- Points to learn from ---------------------------------------------------

@lru_cache(64)
def points(name: str, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Points between about -1 and 1, and which of two groups each belongs to."""
    rng = np.random.default_rng(100 + seed)
    n = 60
    which = np.repeat([0, 1], n)
    if name in ("and", "or", "xor"):
        spots = np.array([(-0.6, -0.6), (-0.6, 0.6), (0.6, -0.6), (0.6, 0.6)])
        return spots, {"and": np.array([0, 0, 0, 1]), "or": np.array([0, 1, 1, 1]), "xor": np.array([0, 1, 1, 0])}[name]
    if name == "circles":
        r = np.r_[rng.uniform(0, 0.38, n), rng.uniform(0.62, 0.92, n)]
        a = rng.uniform(0, 2 * np.pi, 2 * n)
        return np.column_stack([r * np.cos(a), r * np.sin(a)]), 1 - which
    if name == "corners":
        spots = rng.uniform(0.1, 0.9, (2 * n, 2)) * np.where(rng.random((2 * n, 2)) < 0.5, -1, 1)
        return spots, (spots[:, 0] * spots[:, 1] < 0).astype(int)
    if name == "moons":
        a = np.r_[np.linspace(0, np.pi, n), np.linspace(0, np.pi, n)]
        spots = np.column_stack([np.where(which, 0.28 - 0.55 * np.cos(a), -0.28 + 0.55 * np.cos(a)), np.where(which, 0.2 - 0.7 * np.sin(a), -0.2 + 0.7 * np.sin(a))])
        return spots + rng.normal(0, 0.05, spots.shape), which
    if name == "spiral":
        t = np.r_[np.linspace(0.08, 1, n), np.linspace(0.08, 1, n)]
        a = 1.25 * np.pi * 1.5 * t + np.pi * which
        return np.column_stack([0.92 * t * np.cos(a), 0.92 * t * np.sin(a)]) + rng.normal(0, 0.015, (2 * n, 2)), which
    gap, spread = (0.2, 0.3) if name == "overlap" else (0.48, 0.15)
    if name == "few":  # not many, and a line fits between them
        which, spread = np.repeat([0, 1], 9), 0.19
    spots = np.where(which[:, None], 1, -1) * np.array([gap, 0.7 * gap]) + rng.normal(0, spread, (len(which), 2))
    return np.clip(spots, -0.95, 0.95), which


# ---- A feed-forward network -------------------------------------------------

class Net:
    """A multi-layer perceptron, trained with the whole set at once by Adam."""

    def __init__(self, sizes, act="tanh", seed=0):
        self.sizes, self.act, self.seed = tuple(sizes), act, seed
        rng = np.random.default_rng(seed)
        self.weights = [rng.normal(0, 1, (b, a)) * np.sqrt((2 if act == "relu" else 1.3) / a) for a, b in zip(self.sizes, self.sizes[1:])]
        self.biases = [rng.normal(0, 0.15, b) + (0.1 if act == "relu" else 0) for b in self.sizes[1:]]
        self.rounds = 0
        self.rest()

    def rest(self):
        """Forget the momentum of the training so far."""
        self.moments = [[np.zeros_like(p), np.zeros_like(p)] for p in self.params()]
        self.beats = 0

    def params(self):
        return [*self.weights, *self.biases]

    def forward(self, inputs) -> list[np.ndarray]:
        """What every layer gives for each row of inputs."""
        f = ACTIVATIONS[self.act][0]
        out = [np.atleast_2d(np.asarray(inputs, float))]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = out[-1] @ w.T + b
            if i < len(self.weights) - 1:
                out.append(f(z))
            elif z.shape[1] == 1:
                out.append(sigmoid(z))
            else:  # chances that add up to 1
                e = np.exp(z - z.max(axis=1, keepdims=True))
                out.append(e / e.sum(axis=1, keepdims=True))
        return out

    def loss(self, inputs, targets) -> float:
        p = np.clip(self.forward(inputs)[-1], 1e-9, 1 - 1e-9)
        targets = np.asarray(targets, float).reshape(len(p), -1)
        if p.shape[1] == 1:
            return float(-np.mean(targets * np.log(p) + (1 - targets) * np.log(1 - p)))
        return float(-np.mean(np.sum(targets * np.log(p), axis=1)))

    def slopes(self, inputs, targets):
        """Backpropagation: how the loss changes with each weight and each bias."""
        layers = self.forward(inputs)
        targets = np.asarray(targets, float).reshape(len(layers[0]), -1)
        blame = (layers[-1] - targets) / len(targets)
        dw, db = [], []
        for i in range(len(self.weights) - 1, -1, -1):
            dw.insert(0, blame.T @ layers[i])
            db.insert(0, blame.sum(axis=0))
            if i:
                a = layers[i]
                f = {"tanh": 1 - a * a, "sigmoid": a * (1 - a), "relu": (a > 0) * 1.0}[self.act]
                blame = (blame @ self.weights[i]) * f
        return dw, db

    def train(self, inputs, targets, rounds=1, rate=0.03):
        for _ in range(rounds):
            dw, db = self.slopes(inputs, targets)
            self.beats += 1
            adam(self.params(), [*dw, *db], self.moments, self.beats, rate)
        self.rounds += rounds

    def packed(self):
        return [w.copy() for w in self.weights], [b.copy() for b in self.biases], self.rounds, self.seed, [[m.copy() for m in pair] for pair in self.moments], self.beats

    def unpack(self, kept):
        weights, biases, self.rounds, self.seed, moments, self.beats = kept
        self.weights, self.biases = [np.array(w, float).reshape(b, a) for w, a, b in zip(weights, self.sizes, self.sizes[1:])], [np.array(b, float) for b in biases]
        self.moments = [[np.array(m, float).reshape(p.shape) for m in pair] for p, pair in zip(self.params(), moments)]


def adam(params, slopes, moments, beat, rate):
    """One step of the Adam method, changing the parameters in place."""
    for p, g, m in zip(params, slopes, moments):
        m[0] = 0.9 * m[0] + 0.1 * g
        m[1] = 0.999 * m[1] + 0.001 * g * g
        p -= rate * (m[0] / (1 - 0.9**beat)) / (np.sqrt(m[1] / (1 - 0.999**beat)) + 1e-8)


def perceptron_step(weights, bias, spots, which, rate, start=0):
    """Rosenblatt's rule: find the next point on the wrong side and move the line towards it.

    Returns (weights, bias, the point used), or None if every point is right.
    """
    signs = np.where(which, 1, -1)
    wrong = np.flatnonzero((spots @ weights + bias) * signs <= 0)
    if not len(wrong):
        return None
    i = int(wrong[np.searchsorted(wrong, start) % len(wrong)])
    return weights + rate * signs[i] * spots[i], bias + rate * signs[i], i


# ---- A recurrent network that learns to spell -------------------------------

class Speller:
    """Reads a word a letter at a time and guesses the next; its memory is all it knows of the past."""

    def __init__(self, word: str, size=6, cell="plain", seed=0):
        self.word, self.size, self.cell, self.seed = word, size, cell, seed
        self.letters = sorted(set(word))
        self.reads = [self.letters.index(c) for c in word[:-1]]
        self.wants = [self.letters.index(c) for c in word[1:]]
        n, rng = len(self.letters), np.random.default_rng(seed)
        gates = 4 if cell == "lstm" else 1
        self.W = rng.normal(0, 0.5, (gates * size, n + size))
        self.b = np.zeros(gates * size)
        if cell == "lstm":
            self.b[:size] = 1.0  # start by remembering
        else:
            self.W[:, n:] = 0.9 * np.linalg.qr(rng.normal(size=(size, size)))[0]
        self.V, self.c = rng.normal(0, 0.5, (n, size)), np.zeros(n)
        self.rounds = 0
        self.rest()

    def rest(self):
        self.moments, self.beats = [[np.zeros_like(p), np.zeros_like(p)] for p in self.params()], 0

    def params(self):
        return [self.W, self.b, self.V, self.c]

    def advance(self, letter: int, h, c):
        """The next memory from a letter and the memory before; works on many rows of memory at once."""
        n, s = len(self.letters), self.size
        z = h @ self.W[:, n:].T + self.W[:, letter] + self.b
        if self.cell != "lstm":
            return np.tanh(z), c, None
        f, i, o = sigmoid(z[..., :s]), sigmoid(z[..., s:2 * s]), sigmoid(z[..., 2 * s:3 * s])
        g = np.tanh(z[..., 3 * s:])
        c = f * c + i * g
        return o * np.tanh(c), c, (f, i, o, g)

    def run(self):
        """For each letter read: the memory h, the long-term memory c, the gates, and the chance of each next letter."""
        h, c = np.zeros(self.size), np.zeros(self.size)
        out = []
        for letter in self.reads:
            h, c, gates = self.advance(letter, h, c)
            e = self.V @ h + self.c
            e = np.exp(e - e.max())
            out.append((h, c, gates, e / e.sum()))
        return out

    def slopes(self):
        """Backpropagation through time: (loss, how it changes with each parameter)."""
        n, s, steps = len(self.letters), self.size, self.run()
        dW, db, dV, dc = (np.zeros_like(p) for p in self.params())
        loss, many = 0.0, len(steps)
        later_h, later_c = np.zeros(s), np.zeros(s)
        for t in range(many - 1, -1, -1):
            h, c, gates, p = steps[t]
            before = steps[t - 1] if t else (np.zeros(s), np.zeros(s))
            loss -= np.log(max(p[self.wants[t]], 1e-12)) / many
            miss = p.copy()
            miss[self.wants[t]] -= 1
            miss /= many
            dV += np.outer(miss, h)
            dc += miss
            dh = self.V.T @ miss + later_h
            if self.cell == "lstm":
                f, i, o, g = gates
                squashed = np.tanh(c)
                dcell = dh * o * (1 - squashed**2) + later_c
                dz = np.concatenate([dcell * before[1] * f * (1 - f), dcell * g * i * (1 - i), dh * squashed * o * (1 - o), dcell * i * (1 - g * g)])
                later_c = dcell * f
            else:
                dz = dh * (1 - h * h)
            dW[:, self.reads[t]] += dz
            dW[:, n:] += np.outer(dz, before[0])
            db += dz
            later_h = self.W[:, n:].T @ dz
        return loss, [dW, db, dV, dc]

    def train(self, rounds=1, rate=0.03):
        for _ in range(rounds):
            slopes = self.slopes()[1]
            size = np.sqrt(sum(float((g * g).sum()) for g in slopes))
            if size > 2:  # the usual cure for slopes that explode
                slopes = [g * 2 / size for g in slopes]
            self.beats += 1
            adam(self.params(), slopes, self.moments, self.beats, rate)
        self.rounds += rounds

    def echoes(self, t: int) -> np.ndarray:
        """How much the memory at each step up to t still shapes the one at t; 1 for t itself."""
        steps, out = self.run(), np.ones(t + 1)
        s, tiny = self.size, 1e-4
        for k in range(t):
            h, c = steps[k][0], steps[k][1]
            hs, cs = np.tile(h, (2 * s, 1)), np.tile(c, (2 * s, 1))
            hs[:s] += tiny * np.eye(s)
            cs[s:] += tiny * np.eye(s)
            if self.cell != "lstm":
                hs, cs = hs[:s], cs[:s]
            for letter in self.reads[k + 1:t + 1]:
                hs, cs, _ = self.advance(letter, hs, cs)
            change = (hs - steps[t][0]) / tiny
            if self.cell == "lstm":
                change = np.concatenate([change, (cs - steps[t][1]) / tiny], axis=1)
            out[k] = np.linalg.norm(change, 2)
        return out

    def packed(self):
        return [p.copy() for p in self.params()], self.rounds, self.seed, [[m.copy() for m in pair] for pair in self.moments], self.beats

    def unpack(self, kept):
        params, self.rounds, self.seed, moments, self.beats = kept
        self.W, self.b, self.V, self.c = (np.array(p, float).reshape(q.shape) for p, q in zip(params, self.params()))
        self.moments = [[np.array(m, float).reshape(p.shape) for m in pair] for p, pair in zip(self.params(), moments)]


# ---- A Hopfield network -----------------------------------------------------

GRID = 9  # pixels across and down
FONT = {  # seven rows of five pixels
    "A": "01110 10001 10001 11111 10001 10001 10001", "B": "11110 10001 10001 11110 10001 10001 11110", "C": "01111 10000 10000 10000 10000 10000 01111", "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111", "F": "11111 10000 10000 11110 10000 10000 10000", "G": "01111 10000 10000 10011 10001 10001 01111", "H": "10001 10001 10001 11111 10001 10001 10001",
    "I": "11111 00100 00100 00100 00100 00100 11111", "J": "00111 00010 00010 00010 00010 10010 01100", "K": "10001 10010 10100 11000 10100 10010 10001", "L": "10000 10000 10000 10000 10000 10000 11111",
    "M": "10001 11011 10101 10101 10001 10001 10001", "N": "10001 11001 10101 10011 10001 10001 10001", "O": "01110 10001 10001 10001 10001 10001 01110", "P": "11110 10001 10001 11110 10000 10000 10000",
    "Q": "01110 10001 10001 10001 10101 10010 01101", "R": "11110 10001 10001 11110 10100 10010 10001", "S": "01111 10000 10000 01110 00001 00001 11110", "T": "11111 00100 00100 00100 00100 00100 00100",
    "U": "10001 10001 10001 10001 10001 10001 01110", "V": "10001 10001 10001 10001 10001 01010 00100", "W": "10001 10001 10001 10101 10101 11011 10001", "X": "10001 10001 01010 00100 01010 10001 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100", "Z": "11111 00001 00010 00100 01000 10000 11111",
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110", "2": "01110 10001 00001 00110 01000 10000 11111", "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110", "6": "01110 10000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00001 01110",
}


def _shape(test: Callable) -> tuple[int, ...]:
    m = GRID // 2
    return tuple(1 if test(c - m, m - r) else -1 for r in range(GRID) for c in range(GRID))


SHAPES = {  # pictures as different from each other as they can be, each about half filled
    "plus": _shape(lambda a, b: abs(a) <= 1 or abs(b) <= 1), "ring": _shape(lambda a, b: 2.3 < np.hypot(a, b) < 4.6), "checks": _shape(lambda a, b: ((a + 4) // 3 + (b + 4) // 3) % 2 == 0),
    "stripes": _shape(lambda a, b: (b + 4) % 4 < 2), "half": _shape(lambda a, b: a < 0), "diagonal": _shape(lambda a, b: a + b > 0), "square": _shape(lambda a, b: max(abs(a), abs(b)) <= 2),
    "heart": _shape(lambda a, b: (a * a + (b * 1.1 + 0.3 - 0.75 * abs(a) ** 0.8) ** 2) <= 13), "arrow": _shape(lambda a, b: (b >= 0 and abs(a) <= 4 - b) or (b < 0 and abs(a) <= 1)),
}


def picture_of(name: str) -> tuple[int, ...]:
    """The pixels of a letter, a digit or one of the shapes: 1 for on, -1 for off."""
    if name in SHAPES:
        return SHAPES[name]
    small = np.array([[int(v) for v in row] for row in FONT[name.upper()].split()])
    big = np.zeros((GRID, GRID), int)
    for r, c in zip(*np.nonzero(small)):  # thickened, so there's as much letter as background
        big[1 + r - (r > 3):3 + r - (r > 3), 1 + c + (c > 2):3 + c + (c > 2)] = 1
    return tuple(int(v) for v in np.where(big, 1, -1).ravel())


def store(pictures, rule="hebb") -> np.ndarray:
    """The weights that remember some pictures."""
    p = np.array(pictures, float)
    if rule == "hebb":
        w = p.T @ p / p.shape[1]
    else:  # the projection rule: also allows for how alike they are
        w = p.T @ np.linalg.pinv(p @ p.T) @ p
    np.fill_diagonal(w, 0)
    return w


def energy(weights, state) -> float:
    return float(-0.5 * state @ weights @ state)


def holds(weights, picture) -> bool:
    """Whether the network stays put when shown a picture."""
    s = np.array(picture, float)
    return bool((weights @ s * s >= -1e-9).all())


def noisy(picture, share: float, seed: int) -> tuple[int, ...]:
    """A picture with that share of its pixels flipped."""
    out = np.array(picture)
    flipped = np.random.default_rng(seed).permutation(len(out))[:int(round(share * len(out)))]
    out[flipped] *= -1
    return tuple(int(v) for v in out)


# ---- Gradient descent -------------------------------------------------------

LANDSCAPES = {"bowl": x**2 / 4 + y**2 / 3, "valley": x**2 / 16 + 1.2 * y**2, "two dips": (x**2 - 4) ** 2 / 16 + y**2 / 2 + x / 3, "saddle": x**2 / 4 - y**2 / 4 + y**4 / 48, "bumpy": x**2 / 9 + y**2 / 9 + sp.sin(2 * x) / 2 + sp.cos(2 * y) / 2}
STEPS = 60


def descend(slope: Callable, start, rate: float, method: str, steps=STEPS) -> np.ndarray:
    """Every place gradient descent visits, stopping early if it flies off."""
    at, out = np.array(start, float), [np.array(start, float)]
    speed, size = np.zeros_like(at), np.zeros_like(at)
    for k in range(1, steps + 1):
        g = slope(at)
        if method == "momentum":
            speed = 0.9 * speed + g
            at = at - rate * speed
        elif method == "adam":
            speed, size = 0.9 * speed + 0.1 * g, 0.999 * size + 0.001 * g * g
            at = at - rate * (speed / (1 - 0.9**k)) / (np.sqrt(size / (1 - 0.999**k)) + 1e-8)
        else:
            at = at - rate * g
        if not np.isfinite(at).all() or np.abs(at).max() > 60:
            break
        out.append(at)
    return np.array(out)


# ---- Convolution ------------------------------------------------------------

FILTERS = {
    "upright": ((1, 0, -1), (1, 0, -1), (1, 0, -1)), "level": ((1, 1, 1), (0, 0, 0), (-1, -1, -1)), "outline": ((-1, -1, -1), (-1, 8, -1), (-1, -1, -1)),
    "blur": ((1, 1, 1), (1, 1, 1), (1, 1, 1)), "max": None,
}


def convolve(image, name: str, stride=1, pad=0) -> np.ndarray:
    """Slide a filter over a picture, as neural networks do it: multiply and add, without flipping."""
    image = np.pad(np.asarray(image, float), pad)
    size = 2 if name == "max" else 3
    spots = range(0, image.shape[0] - size + 1, stride)
    out = np.array([[image[r:r + size, c:c + size].max() if name == "max" else (image[r:r + size, c:c + size] * FILTERS[name]).sum() for c in spots] for r in spots])
    return out / 9 if name == "blur" else out


def eight_by_eight(name: str) -> tuple[tuple[int, ...], ...]:
    """A letter or shape as a picture of 0s and 1s."""
    if name in FONT:
        small = [[int(v) for v in row] for row in FONT[name].split()]
        return ((0,) * 8, *((0, 0, *row, 0) for row in small))
    return tuple(tuple(int(np.clip(test, 0, 1)) for test in row) for row in {
        "square": [[1 <= r <= 6 and 1 <= c <= 6 and not (3 <= r <= 4 and 3 <= c <= 4) for c in range(8)] for r in range(8)],
        "cross": [[2 < r < 5 or 2 < c < 5 for c in range(8)] for r in range(8)]}[name])


# ---- k-means ----------------------------------------------------------------

@lru_cache(64)
def crowds(groups: int, seed: int) -> np.ndarray:
    """Points in some loose groups, kept apart from each other."""
    rng = np.random.default_rng(300 + seed)
    middles: list = []
    gap = 3.4
    while len(middles) < groups:
        spot = rng.uniform((-4.0, -1.9), (4.0, 1.9))
        if all(np.hypot(*(spot - m)) > gap for m in middles):
            middles.append(spot)
        gap *= 0.995
    return np.clip(np.concatenate([m + rng.normal(0, 0.42, (26, 2)) for m in middles]), (-4.95, -2.45), (4.95, 2.45))


def cluster(spots, starts, most=40) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each round of k-means: (the centres, which one each point is nearest), until nothing changes."""
    centres, out = np.array(starts, float), []
    for _ in range(most):
        nearest = np.hypot(*(spots[:, None] - centres[None]).transpose(2, 0, 1)).argmin(axis=1)
        if out and (nearest == out[-1][1]).all():
            break
        out.append((centres, nearest))
        centres = np.array([spots[nearest == k].mean(axis=0) if (nearest == k).any() else c for k, c in enumerate(centres)])
    return [*out, (centres, out[-1][1])] if not np.allclose(centres, out[-1][0]) else out


def spread(spots, centres, nearest) -> float:
    return float(((spots - centres[nearest]) ** 2).sum())


# ---- Reading requests -------------------------------------------------------

MOST_ENDS, MOST_HIDDEN, MOST_LAYERS = 10, 8, 5
DATA_WORDS = [("xor", r"xor|exclusive or"), ("circles", r"circles?|rings?|bull ?s ?eye"), ("moons", r"moons?|crescents?"), ("spiral", r"spirals?"), ("corners", r"corners?|checker ?board|quadrants?"),
              ("overlap", r"overlapping|noisy|messy"), ("blobs", r"blobs?|2 groups|separable|clusters?|easy")]
ACT_WORDS = [("leaky", r"leaky[ -]?relu|leaky"), ("relu", r"re ?-?lu|rectif\w+(?: linear)?(?: units?)?"), ("gelu", r"gelu"), ("tanh", r"tanh|hyperbolic tan(?:gent)?"), ("sigmoid", r"sigmoid|logistic function"), ("step", r"step function|heaviside")]
NOT_YET = (r"\b(transformers?|self-? ?attention|attention (?:mechanism|heads?|layers?)|multi-? ?head attention|language models?|llms?|gans?|generative adversarial|diffusion models?|reinforcement learning|q-? ?learning|support vector|svms?|"
           r"decision trees?|random forests?|boltzmann|graph neural|principal components?|word embeddings?|nearest neighbou?rs?)\b")
OFFER = "For machine learning I have: perceptrons, neural networks, RNNs and LSTMs, Hopfield networks, gradient descent, convolution, k-means and activation functions."
ABOUT_ML = r"\b(?:machine|deep) learning\b|\bartificial intelligence\b|^ (?:(?:show me|some|do|a) )*(?:ai|ml) $"


def word_for(s: str, table) -> str | None:
    return next((name for name, words in table if re.search(rf"\b(?:{words})\b", s)), None)


def numbers(text: str) -> tuple[int, ...]:
    return tuple(int(v) for v in re.findall(r"\d+", text))


LIST = r"\d+(?:(?: ?, ?(?:and )?| and | ?- ?| )\d+)+"


def read_sizes(s: str) -> dict:
    """How many inputs, hidden layers, neurons and outputs a request asks for."""
    out: dict = {}
    for key, words in (("inputs", r"(?:inputs?|features?)(?: (?:neurons?|nodes?|units?))?"), ("outputs", r"(?:outputs?|classes)(?: (?:neurons?|nodes?|units?))?")):
        if m := re.search(rf"\b(\d+) {words}\b", s):
            out[key], s = int(m[1]), s[:m.start()] + " , " + s[m.end():]
    if m := re.search(rf"\bhidden layers?(?: sizes?)?(?: (?:of|with|to|are|=|as|sized?))* ?({LIST})", s) or re.search(rf"\b({LIST}) (?:hidden )?(?:neurons|nodes|units)? ?in (?:the|its|each) hidden layers?\b", s):
        out["hidden"] = numbers(m[1])
    elif m := re.search(rf"\b(?:layers?(?: sizes?)?|network|net|perceptron|mlp|sizes)(?: (?:of|with|to|are|=|as|sized?|layers))* ?({LIST})", s) or re.search(rf"\b(\d+(?: ?- ?\d+){{2,}})\b", s):
        whole = numbers(m[1])
        if len(whole) < 3:
            out["hidden"] = whole
        else:
            out["inputs"], out["hidden"], out["outputs"] = whole[0], whole[1:-1], whole[-1]
    else:
        many = re.search(r"\b(\d+)[ -](?:hidden[ -])?(?:dense |fully connected )?layers?(?! with \d+ layers)\b", s)
        rest = re.sub(r"\s+", " ", s[:many.start()] + " , " + s[many.end():] if many else s)
        each = re.search(r"\b(\d+) (?:hidden )?(?:neurons?|nodes?|units?)\b", rest) or (many and re.search(r", (?:of|with)(?: size)? (\d+)\b", rest))
        if many:
            out["layers"] = int(many[1])
        if each:
            out["neurons"] = int(each[1])
    return out


def check_sizes(found: dict):
    for key, name, most in (("inputs", "inputs", MOST_ENDS), ("outputs", "outputs", MOST_ENDS), ("neurons", "neurons in a layer", MOST_HIDDEN)):
        if key in found and not 1 <= found[key] <= most:
            raise LearnError(f"I can draw 1 to {most} {name}.")
    hidden = found.get("hidden", ())
    if len(hidden) > MOST_LAYERS or found.get("layers", 0) > MOST_LAYERS:
        raise LearnError(f"I can draw up to {MOST_LAYERS} hidden layers.")
    if hidden and not 1 <= min(hidden) <= max(hidden) <= MOST_HIDDEN:
        raise LearnError(f"I can draw 1 to {MOST_HIDDEN} neurons in a layer.")


def filled(about: str, **settings) -> tuple[str, dict]:
    return "learning", {"about": about} | {k: v for k, v in settings.items() if v is not None}


def read_word(s: str) -> str | None:
    """The word in "an rnn that spells banana"."""
    m = re.search(r"\b(?:word|spell(?:s|ing)?|writ(?:es|ing)|reading|reads|learn(?:s|ing)?|says?|predict(?:s|ing)?|on|for|with)(?: (?:the|to|spell|word|letters?|of|a|in))* [\"'“]?([a-z]{2,})[\"'”]? *$", s)
    return m[1] if m and not re.fullmatch(r"letters?|words?|text|sequences?|memory|units?|steps?|time|cells?|lstms?|rnns?|networks?|me|us|it|this|that|next|hidden|neurons|class|students", m[1]) else None


def read_learning(s: str, expression: Callable | None = None) -> tuple[str, dict] | None:
    """(kind, params) for a request about machine learning; None for anything else."""
    said = lambda pattern: re.search(pattern, s)  # noqa: E731
    if said(r"\bhop ?-?field\b|\bassociative memor(?:y|ies)\b"):
        names = None
        s = s.replace(" + ", " plus ")  # it was a shape, not a sum
        if m := said(r"\b(?:stor\w+|remember\w*|with|of|for|memori\w+|patterns?|letters?|digits?|numbers?|shapes?)\b (?:the )?(?:patterns? |letters? |digits? |numbers? |shapes? )*((?:(?:[a-z0-9]|" + "|".join(SHAPES) + r")(?: ?, ?(?:and )?| and | |$))+)\s*$"):
            names = tuple(dict.fromkeys(n.upper() if len(n) == 1 else n for n in re.findall(r"[a-z]{3,}|[a-z0-9]", re.sub(r"\band\b", " ", m[1]))))
        noise = said(r"\b(\d+) ?(?:%|percent)(?: (?:noise|noisy|damaged?|flipped|wrong))?")
        return filled("hopfield", pictures=names or None, noise=int(noise[1]) if noise else None, rule="projection" if said(r"\bprojection\b|\bpseudo") else "hebb" if said(r"\bhebb") else None)
    if said(r"\brnns?\b|\brecurrent\b|\blstms?\b|\blong short[ -]?term\b|\bvanishing gradients?\b|\bback ?-?prop\w* through time\b|\bcharacter[- ]level\b"):
        units = said(r"\b(\d+)(?: hidden| memory)? (?:units?|neurons?|cells?|nodes?)\b")
        return filled("rnn", cell="lstm" if said(r"\blstms?\b|\blong short") else "plain" if said(r"\brnns?\b|\bplain\b|\bvanilla\b|\bvanishing\b") else None, word=read_word(s), n=int(units[1]) if units else None,
                      view="folded" if said(r"\bfolded\b|\brolled\b|\bloop\b") and not said(r"\bunfolded\b|\bunrolled\b") else None)
    if said(r"\bconvolution\w*\b|\bconvolv\w+\b|\bcnns?\b|\bconv ?nets?\b|\b(?:max|average)[ -]?pool\w*\b|\b(?:sobel|edge detect\w+|image (?:filters?|kernels?))\b"):
        kernel = word_for(s, FILTER_WORDS)
        stride, pad = said(r"\bstride (?:of )?(\d+)\b"), said(r"\bpadding (?:of )?(\d+)\b") or said(r"\b(\d+) padding\b")
        letter = said(r"\b(?:letter|digit|number) ([a-z0-9])\b")
        return filled("convolution", kernel=kernel, stride=int(stride[1]) if stride else None, pad=int(pad[1]) if pad else 1 if said(r"\bwith padding\b") else None, image=letter[1].upper() if letter else None)
    if said(r"\bk[ -]?means?\b|\bclustering\b|\bcluster (?:the |these |some )?(?:points|data)\b|\bcentroids?\b"):
        m = said(r"\b(\d+)[ -](?:clusters?|centres?|centers?|centroids?|groups|means)\b") or said(r"\bk ?(?:=|of|is|equals) ?(\d+)\b")
        return filled("kmeans", k=int(m[1]) if m else None)
    if said(r"\bgradient (?:descent|descend\w*|decent)\b|\bsteepest descent\b|\blearning rates?\b|\bloss (?:landscapes?|surfaces?)\b|\boptimi[sz]ers?\b|\badam optimi[sz]\w+\b|\bmomentum (?:descent|optimi[sz]\w+|method)\b"):
        rate = said(r"\b(?:learning )?rate (?:of |= ?|is |to )?(\d*\.?\d+)")
        on = said(r"\b(?:on|of|for|over|down|minimi[sz]\w+)\b (?:the )?(?:function |surface )?(?:f ?\( ?x ?(?:, ?y ?)?\) ?= ?|z ?= ?|y ?= ?)?((?:(?!with\b|using\b|starting\b|from\b|at\b).)*[xy](?:(?!with\b|using\b|starting\b|from\b|at\b).)*)")
        height = None
        if on and expression and re.search(r"(?<![a-z])\d*[xy](?![a-z])", on[1]) and not re.search(r"[a-wz]{5,}", on[1]):
            height = expression(re.sub(r"[, ]+$", "", on[1]), {"x": x, "y": y})
            if not height.free_symbols:
                height = None
        return filled("descent", height=height, land=None if height is not None else word_for(s, LAND_WORDS), method=word_for(s, METHOD_WORDS), rate=float(rate[1]) if rate else None)
    if said(r"\b(?:activation|squashing|transfer) functions?\b|\b(?:sigmoid|relu|gelu|leaky relu|rectified linear)\b(?!.*\b(?:network|net|mlp|perceptron|layers?)\b)|\blogistic function\b"):
        return filled("activation", f=word_for(s, ACT_WORDS))
    if (m := said(r"\bauto ?-?encoders?\b")):
        return filled("mlp", **({"inputs": 6, "hidden": (4, 2, 4), "outputs": 6} | read_sizes(s)))
    layered = said(r"\bmulti-? ?layer(?:ed)?\b|\bmlps?\b|\bhidden layers?\b|\bneural (?:network|net|nets)s?\b|\bfeed-? ?forward\b|\bdeep (?:network|net)s?\b|\bfully[ -]connected (?:network|net|layers?)\b|\bdense layers?\b|\bback ?-?prop\w*\b|\bforward (?:pass|propagation)\b|\blogistic regression\b|\bdecision boundar(?:y|ies)\b|"
                   r"\b(?:re ?-?lu|tanh|sigmoid|dense) (?:network|net)s?\b|\b(?:network|net) (?:with|of)\b.*\blayers?\b|\b\d+(?: ?- ?\d+){2,} (?:network|net)\b")
    if not layered and said(r"\bperceptrons?\b|\b(?:artificial|single) neurons?\b|\brosenblatt\b"):
        gate = "xor" if said(r"\bxor\b|\bexclusive or\b") else next((g for g in ("xor", "and", "or") if said(rf"\b{g}(?: gate| problem| function)\b|\b(?:learn\w*|for|on|does|do|doing|with) (?:the )?{g}\b(?= *$)")), None)
        return filled("perceptron", data=gate or ("overlap" if said(r"\b(?:overlapping|noisy|messy|not separable|inseparable)\b") else None))
    if layered:
        found = read_sizes(s)
        check_sizes(found)
        if said(r"\blogistic regression\b"):
            found = {"hidden": (), "data": "blobs"}
        elif said(r"\bdeep\b") and not {"hidden", "layers"} & set(found):
            found["hidden"] = (found.pop("neurons", 5),) * 4
        pulse = "back" if said(r"\bback ?-?prop|\bbackward\b") else "forward" if said(r"\bforward (?:pass|propagation)\b") else None
        return filled("mlp", **({"data": word_for(s, DATA_WORDS), "act": word_for(s, [a for a in ACT_WORDS if a[0] in ("relu", "tanh", "sigmoid")]), "pulse": pulse} | found))
    if m := said(NOT_YET):
        raise LearnError(f"I can't show {m[1]} yet. {OFFER}")
    if said(ABOUT_ML):
        return "learning", {}
    return None


FILTER_WORDS = [("max", r"(?:max(?:imum)?[ -]?)?pool\w*"), ("upright", r"vertical(?: edges?| lines?)?|upright(?: edges?)?|sobel"), ("level", r"horizontal(?: edges?| lines?)?|level(?: edges?)?"), ("outline", r"outlines?|all (?:the )?edges|laplacian|edge detect\w+"), ("blur", r"blur\w*|smooth\w*|average|mean|box filter")]
LAND_WORDS = [("valley", r"valley|ravine|narrow|long|ill-? ?conditioned|stretched"), ("two dips", r"2 (?:dips|minima|minimums|valleys|wells)|local minim\w+|double well"), ("saddle", r"saddle(?: point)?"), ("bumpy", r"bumpy|bumps|rough|wavy|many (?:dips|minima)|non-? ?convex"), ("bowl", r"bowl|convex|simple|round")]
METHOD_WORDS = [("adam", r"adam"), ("momentum", r"momentum|heavy ball"), ("plain", r"plain|vanilla|ordinary|basic|without momentum|no momentum")]
