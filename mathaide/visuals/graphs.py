"""What the graphs beyond "one function of x" have in common."""
from __future__ import annotations

import numpy as np

from mathaide.analysis import number
from mathaide.pieces import Slider
from mathaide.visuals.base import Adjustable, Visual


class Graph(Adjustable, Visual):
    """A graph remade whenever what it's of changes, with handles that undo covers."""
    keeps: tuple = ()  # the settings another version of it keeps

    def __init__(self, params):
        self.points: list = []  # what the handles drag
        self.asked = {k: v for k, v in params.items() if k in self.keeps}
        super().__init__(params)

    def needs_rebuild(self, params):
        return True

    def carry_over(self):
        return dict(self.asked)

    def snapshot(self):
        return super().snapshot(), [tuple(p.target) for p in self.points]

    def restore(self, saved):
        kept, points = saved
        for point, value in zip(self.points, points):
            point.set(value)
        super().restore(kept)

    handles: list = []

    def grab(self, point):
        return next((h for h in reversed(self.handles) if h.hit(point)), None)


class Runner(Slider):
    """A slider that can run along by itself."""

    def __init__(self, label, low, high, seconds=8.0):
        super().__init__(label, low, low, high, (high - low) / 400, lambda v: f"{v:.2f}".replace("-", "−"))
        self.seconds, self.running = seconds, True

    def step(self, dt) -> bool:
        if not self.running:
            return super().step(dt)
        self.value = self.target = self.low + (self.target - self.low + dt * (self.high - self.low) / self.seconds) % (self.high - self.low)
        return True

    def drag(self, point):
        super().drag(point)
        self.value = self.target


def short(value: float, digits: int = 3) -> str:
    """A number for the readout, where what rounding leaves behind is nothing."""
    return number(0.0 if abs(value) < 1e-9 else value, digits)


def fit(plane, points, margin=0.12, least=1.0):
    """Show all the points, with the same scale both ways."""
    points = np.asarray(points, float)
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) == 0:
        return
    low, high = np.percentile(points, 1, axis=0), np.percentile(points, 99, axis=0)
    inner = (points >= low - 0.5 * (high - low)) & (points <= high + 0.5 * (high - low))
    points = points[inner.all(axis=1)]  # one branch shooting off shouldn't shrink the rest
    low, high = points.min(axis=0), points.max(axis=0)
    shape = (plane.right - plane.left) / (plane.top - plane.bottom)
    half = max((high - low)[0] / 2, (high - low)[1] / 2 * shape, least) * (1 + 2 * margin)
    middle = (low + high) / 2
    plane.look_at((middle[0] - half, middle[0] + half), y_centre=middle[1])
