"""What the statistics visuals share: a view that follows the data, and grips."""
from __future__ import annotations

import numpy as np

from mathaide import style
from mathaide.pieces import Fill, circle
from mathaide.visuals.base import Adjustable, Visual


class Grips:
    """Any number of draggable dots, drawn as one piece."""

    def __init__(self, visual, put, radius=0.1, colour=style.HANDLE):
        self.visual, self.put, self.radius = visual, put, radius
        self.dots = Fill(colour)
        self.spots = np.zeros((0, 2))
        self.which = None

    def draw(self, xs, ys):
        plane = self.visual.plane
        self.spots = plane.to_screen(xs, ys) if len(np.atleast_1d(xs)) else np.zeros((0, 2))
        self.dots.draw(*(circle(p, self.radius) for p in self.spots if plane.contains(p)))

    def grab(self, point):
        if not len(self.spots):
            return None
        gaps = np.hypot(*(self.spots - np.asarray(point[:2])).T)
        self.which = int(np.argmin(gaps))
        if gaps[self.which] > max(0.22, self.radius + 0.1) or not self.visual.plane.contains(self.spots[self.which]):
            return None
        self.visual.past.append(self.visual.snapshot())
        self.visual.holding = True
        return self

    def drag(self, point):
        self.put(self.which, *self.visual.plane.to_maths(point))
        self.visual.dirty = True

    def release(self):
        self.visual.holding = False


class Chart(Adjustable, Visual):
    """A visual whose view glides along when its contents outgrow it."""
    formula_size = 0.32
    across = up = True
    snug = (0.45, 0.4)  # how much of the view must be in use, across and up, before it closes in

    def __init__(self, params):
        self.holding, self.goal, self.framed = False, None, None
        self.past: list = []
        self.grips: list[Grips] = []
        super().__init__(params)
        self.plane.across, self.plane.up = self.across, self.up
        self.plane.look_at(*self.framing())
        self.framed = self.framing()

    def framing(self) -> tuple[tuple[float, float], tuple[float, float]]:
        """The x and y ranges that suit what the controls are heading for."""
        raise NotImplementedError

    def tidy(self, s: str) -> str:
        return s

    def said(self, s: str) -> str | None:
        """Changes particular to this visual; what was done, or None."""
        return None

    def grab(self, point):
        return next((held for g in self.grips if (held := g.grab(point))), None)

    # -- State beyond the controls, for undo --

    def state(self):
        return None

    def put_back(self, state):
        pass

    def snapshot(self):
        return super().snapshot(), self.state()

    def restore(self, saved):
        controls, state = saved
        self.put_back(state)
        super().restore(controls)
        self.goal, self.framed = None, self.framing()

    # -- The view --

    def step(self, dt):
        self._follow(dt)
        super().step(dt)

    def _follow(self, dt):
        wanted = self.framing()
        if self.holding:
            return
        plane = self.plane
        if wanted != self.framed:
            self.framed = wanted
            for (low, high), (seen_low, seen_high), least in zip(wanted, plane.remember(), self.snug):
                slack = 0.03 * (high - low)
                if low < seen_low - slack or high > seen_high + slack or high - low < least * (seen_high - seen_low):
                    self.goal, self.gliding = np.ravel(wanted), plane.remember()
        if self.goal is None:
            return
        if plane.remember() != self.gliding:  # moved by hand meanwhile
            self.goal = None
            return
        now = np.ravel(plane.remember())
        gap = self.goal - now
        done = np.abs(gap / np.repeat([self.goal[1] - self.goal[0], self.goal[3] - self.goal[2]], 2)).max() < 2e-3
        now = self.goal if done else now + gap * (1 - np.exp(-7 * dt))
        plane.look_at(now[:2], now[2:])
        self.gliding = plane.remember()
        self.goal = None if done else self.goal
        self.dirty = True

    # -- Drawing in maths coordinates --

    def bar(self, left, right, low, high) -> list[np.ndarray]:
        return self.plane.polygon([(left, low), (right, low), (right, high), (left, high)]) if high - low > 1e-12 or low - high > 1e-12 else []

    def spot(self, xv, yv, radius) -> list[np.ndarray]:
        return [circle(self.plane.to_screen(xv, yv)[0], radius)] if self.plane.shows(xv, yv) else []


def flat_plane_ratio() -> float:
    """Width over height of the plot, for charts that need equal scales."""
    return (style.PLOT[1] - style.PLOT[0]) / (style.PLOT[3] - style.PLOT[2])


