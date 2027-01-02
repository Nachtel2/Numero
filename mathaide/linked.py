"""Small sliders for the numbers on the screen that follow from others: angles, areas, entries of a matrix.

A control such as `Slider` holds a number. These hold nothing: each one shows a number that belongs to the
visual and, when dragged, asks the visual to change so that the number becomes that. So they all follow each
other, and there is nothing extra to undo or to save.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import groupby
from typing import Callable

import numpy as np

from mathaide import style
from mathaide.analysis import number
from mathaide.pieces import Eased, Fill, Stroke, circle, corners, text
from mathaide.request import RequestError

GAP = 0.2  # between sliders side by side
ROW, TIGHT = 0.54, 0.4  # the height of a row, and the least it can be
ROUND = (1, 1.5, 2, 3, 4, 5, 6, 8, 10)


def brief(value: float) -> str:
    return number(0.0 if abs(value) < 1e-9 else value, 3).replace("-", "−")


def degrees(value: float) -> str:
    return f"{number(round(value, 1), 4)}°".replace("-", "−")


@dataclass
class Variable:
    """A number on the screen: how to read it, and how to make it something else."""
    label: str
    get: Callable[[], float]
    put: Callable[[float], None]  # may raise RequestError, if it can't be that
    low: float | None = None      # without these, whatever suits the number it is now
    high: float | None = None
    step: float | None = None
    across: int = 2               # how many of its kind fit side by side
    signed: bool = True
    show: Callable[[float], str] = brief


def coordinates(point, names, low=None, high=None, step=None, **more) -> list[Variable]:
    """The parts of a gliding point, each with a slider."""
    def put(i):
        def run(value):
            now = point.target
            now[i] = value
            point.set(now)
        return run
    return [Variable(name, lambda i=i: float(point.target[i]), put(i), low, high, step, **more) for i, name in enumerate(names)]


def tidy_above(value: float) -> float:
    """The next round number up."""
    ten = 10.0 ** np.floor(np.log10(value))
    return float(next(r for r in ROUND if r * ten >= value * (1 - 1e-9)) * ten)


class Link:
    """Where one slider is, and how far it goes."""

    def __init__(self, variable: Variable):
        self.variable = variable
        self.place = Eased(variable.get())
        self.left = self.right = self.row = 0.0
        self.stretch()

    def stretch(self):
        """Choose ends and steps to suit the number."""
        v, now = self.variable, self.variable.get()
        size = tidy_above(max(2 * abs(now), 5.0) if v.signed or not now else max(2 * abs(now), 1e-2))
        high = size if v.high is None else v.high
        step = v.step or 10.0 ** np.floor(np.log10(size / 40))
        low = (-size if v.signed else step) if v.low is None else v.low
        self.step_size, self.low, self.high = step, min(low, now), max(high, now)

    def follow(self, dt, held) -> bool:
        now = float(self.variable.get())
        if not np.isfinite(now):
            return False
        changed = now != self.place.target
        self.place.target = now
        v = self.variable
        outgrown = v.high is None and abs(now) < self.high / 12 and self.high > (5 if v.signed else 0.1)
        if not held and (not self.low - 1e-9 <= now <= self.high + 1e-9 or changed and outgrown):
            self.stretch()
        return self.place.step(dt) or changed

    def aim(self, across: float):
        """Make the number what it is at this place along the slider, or as near as it can be."""
        share = np.clip((across - self.left) / (self.right - self.left), 0, 1)
        wanted = round((self.low + share * (self.high - self.low)) / self.step_size) * self.step_size
        wanted = float(np.clip(round(wanted, 10), self.low, self.high))
        now = float(self.variable.get())
        if abs(wanted - now) < 1e-9 or self.attempt(wanted):
            return
        good, bad = now, wanted
        for _ in range(7):  # it can't be that: go as far that way as it can
            middle = (good + bad) / 2
            good, bad = (middle, bad) if self.attempt(middle) else (good, middle)

    def attempt(self, value) -> bool:
        try:
            self.variable.put(value)
        except RequestError:
            return False
        return True


class Linked:
    """All of a visual's small sliders, drawn as one."""

    def __init__(self, visual):
        self.visual = visual
        self.links: list[Link] = []
        self.named: list[tuple] = []
        self.held: Link | None = None
        self.stale = True
        self.track, self.filled = Stroke(style.AXIS, 3.5), Stroke(style.ACCENT, 3.5)
        self.knobs, self.words = Fill(style.HANDLE), Fill(style.INK)
        self.mobjects = [self.track, self.filled, self.knobs, self.words]

    def refresh(self) -> bool:
        """Notice numbers that have come or gone; True if any have."""
        found = self.visual.variables()
        named = [(v.label, v.across, v.signed) for v in found]
        if named == self.named:
            for link, variable in zip(self.links, found):
                before, link.variable = link.variable, variable
                if link is not self.held and (before.low, before.high) != (variable.low, variable.high):
                    link.stretch()
                    self.stale = True
            return False
        self.named, self.links, self.held = named, [Link(v) for v in found], None
        return True

    def rows(self) -> list[list[Link]]:
        out = []
        for across, run in groupby(self.links, key=lambda link: link.variable.across):
            run = list(run)
            out += [run[i:i + across] for i in range(0, len(run), across)]
        return out

    def place(self, top: float, height: float, most: int):
        """Lay out as many rows as there's room for."""
        rows = self.rows()
        left, right = style.SIDE[:2]
        for i, row in enumerate(rows):
            across = row[0].variable.across
            wide = (right - left - GAP * (across - 1)) / across
            for k, link in enumerate(row):
                link.left = left + k * (wide + GAP)
                link.right, link.row = link.left + wide, top - (i + 1) * height + 0.1
        self.shown = [link for row in rows[:most] for link in row]
        self.stale = True

    shown: list[Link] = []

    def step(self, dt) -> bool:
        moved = [link.follow(dt, link is self.held) for link in self.links]
        if any(moved) or self.stale:
            self.draw()
        return any(moved)

    def draw(self):
        self.stale = False
        tracks, filled, knobs, words = [], [], [], []
        for link in self.shown:
            share = float(np.clip((link.place.value - link.low) / max(link.high - link.low, 1e-12), 0, 1))
            at = link.left + share * (link.right - link.left)
            value = text(link.variable.show(link.place.target), (link.right, link.row + 0.13), 0.19, "right")
            room = float(value[:, 0].min()) - link.left - 0.06 if len(value) else link.right - link.left
            tracks.append(corners([(link.left, link.row), (link.right, link.row)]))
            filled.append(corners([(link.left, link.row), (max(at, link.left + 1e-3), link.row)]))
            knobs.append(circle((at, link.row), 0.085))
            words += [text(link.variable.label, (link.left, link.row + 0.13), 0.24 if link.variable.label.startswith("$") and link.variable.label.endswith("$") else 0.19, max_width=max(room, 0.1)), value]
        self.track.draw(*tracks)
        self.filled.draw(*filled)
        self.knobs.draw(*knobs)
        self.words.draw(*words)

    # -- The mouse --

    def grab(self, point) -> bool:
        near = [link for link in self.shown if link.left - 0.1 <= point[0] <= link.right + 0.1 and -0.16 < point[1] - link.row < 0.2]
        self.held = min(near, key=lambda link: abs(point[0] - (link.left + link.right) / 2), default=None)
        return self.held is not None

    def drag(self, point):
        if self.held:
            self.held.aim(point[0])
            self.visual.dirty = True

    def release(self):
        self.held = None
        self.visual.let_go()
