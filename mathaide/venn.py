"""Where the outlines of 2 to 5 sets go, so that every combination of them has a place."""
from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

MOST = 5
LETTERS = "ABCDE"
FRAME = (4.7, 2.45)  # half the width and height of the box around them
# (centre x, centre y, half width, half height, turned by). Circles can't make every
# combination of 4 or more sets, but ellipses can, up to 5.
_FOUR = [(.35, .40, .36, .225, 140), (.50, .50, .36, .225, 140), (.50, .50, .36, .225, 40), (.65, .40, .36, .225, 40)]
_FIVE = [(.428, .449, .435, .25, 155), (.469, .543, .435, .25, 82), (.558, .523, .435, .25, 10), (.578, .432, .435, .25, 118), (.489, .383, .435, .25, 46)]


def _placed(rows, scale, middle):
    return [((cx - middle[0]) * scale, (cy - middle[1]) * scale, a * scale, b * scale, np.radians(turn)) for cx, cy, a, b, turn in rows]


SHAPES = {
    2: [(-1.1, 0.0, 1.9, 1.9, 0.0), (1.1, 0.0, 1.9, 1.9, 0.0)],
    3: [(-1.0, 0.82, 1.35, 1.35, 0.0), (1.0, 0.82, 1.35, 1.35, 0.0), (0.0, -0.75, 1.35, 1.35, 0.0)],
    4: _placed(_FOUR, 6.0, (0.5, 0.45)),
    5: _placed(_FIVE, 4.7, (0.504, 0.5)),
}


def outline(shape, count=97, part=1.0, grow=0.0) -> np.ndarray:
    cx, cy, a, b, turn = shape
    at = np.linspace(0, 2 * np.pi * part, count)
    x, y = (a + grow) * np.cos(at), (b + grow) * np.sin(at)
    return np.column_stack([cx + x * np.cos(turn) - y * np.sin(turn), cy + x * np.sin(turn) + y * np.cos(turn)])


def holds(shape, x, y):
    """Whether points are inside an outline."""
    cx, cy, a, b, turn = shape
    along, across = (x - cx) * np.cos(turn) + (y - cy) * np.sin(turn), -(x - cx) * np.sin(turn) + (y - cy) * np.cos(turn)
    return (along / a) ** 2 + (across / b) ** 2 < 1


@lru_cache(maxsize=None)
def places(count: int) -> dict[tuple, tuple[float, float, float]]:
    """The roomiest spot in every combination, and how far it is from an edge."""
    from scipy.ndimage import distance_transform_edt
    step = 0.02
    xs, ys = np.arange(-FRAME[0], FRAME[0] + step, step), np.arange(-FRAME[1], FRAME[1] + step, step)
    x, y = np.meshgrid(xs, ys)
    inside = [holds(shape, x, y) for shape in SHAPES[count]]
    out = {}
    for who in product((False, True), repeat=count):
        here = np.pad(np.logical_and.reduce([yes if w else ~yes for w, yes in zip(who, inside)]), 1)
        far = distance_transform_edt(here)[1:-1, 1:-1]
        j, i = np.unravel_index(np.argmax(far), far.shape)
        out[who] = float(xs[i]), float(ys[j]), float(far[j, i] * step)
    return out


@lru_cache(maxsize=None)
def label_spots(count: int) -> list[tuple[float, float, str]]:
    """(x, y, side it's written from) for each set's name, just outside its own outline."""
    if count == 2:
        ways = [(-0.75, 0.75), (0.75, 0.75)]
    elif count == 3:
        ways = [(-0.75, 0.75), (0.75, 0.75), (0.95, -0.7)]
    else:
        ways = None
    out = []
    for k, shape in enumerate(SHAPES[count]):
        if ways:
            x, y = np.array(shape[:2]) + np.array(ways[k]) * (shape[2] + 0.12)
        else:  # beside the tip that's further out
            ring = outline(shape, 181, grow=0.14)
            others = [holds((s[0], s[1], s[2] + 0.2, s[3] + 0.2, s[4]), *ring.T) for i, s in enumerate(SHAPES[count]) if i != k]
            free = ring[~np.logical_or.reduce(others) & (np.abs(ring[:, 1]) < FRAME[1] - 0.12)]
            x, y = free[np.argmax(np.abs(free[:, 0]) * 1.2 + np.abs(free[:, 1]))]
        out.append((float(x), float(y), "right" if x < -0.15 else "left"))
    return out
