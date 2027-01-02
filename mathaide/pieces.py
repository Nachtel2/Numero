"""Reusable drawing pieces, each a single manim VMobject updated in place.

Text and formulas are typeset by matplotlib's mathtext (Computer Modern, a couple
of milliseconds each) instead of LaTeX, which is too slow to redraw mid-drag.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath

from mathaide import style
from mathaide.manim import Mobject, VMobject

_TEXT = FontProperties(family="DejaVu Sans", math_fontfamily="cm")
_UNIT = 72.0  # typeset large, then scale


# ---- Paths: (N, 3) arrays in manim's anchor/handle/anchor layout -----------

def corners(points) -> np.ndarray:
    """Straight segments through the given (n, 2) points."""
    pts = np.asarray(points, dtype=float)
    out = np.zeros((2 * len(pts) - 1, 3))
    out[0::2, :2] = pts
    out[1::2, :2] = (pts[:-1] + pts[1:]) / 2
    return out


def join(paths) -> np.ndarray:
    """Several separate paths as one point array."""
    parts = []
    last = None
    for path in paths:
        if len(path) < 3:
            continue
        if last is not None:
            parts.append(np.array([last, path[0]]))  # manim's "pen up" marker
            path_body = path[1:]
        else:
            path_body = path
        parts.append(path_body)
        last = path[-1]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def rectangle(left, right, bottom, top) -> np.ndarray:
    return corners([(left, bottom), (right, bottom), (right, top), (left, top), (left, bottom)])


def surround(box) -> list[np.ndarray]:
    """Everything on screen outside a box, for covering what pokes out of it."""
    left, right, bottom, top = box
    return [rectangle(-9, 9, top, 5), rectangle(-9, 9, -5, bottom), rectangle(-9, left, bottom, top), rectangle(right, 9, bottom, top)]


def dashes(p, q, length=0.12) -> list[np.ndarray]:
    """A dashed line between two screen points."""
    p, q = np.asarray(p, float)[:2], np.asarray(q, float)[:2]
    n = max(1, round(np.hypot(*(q - p)) / length / 2))
    ends = [(p + (q - p) * (2 * i) / (2 * n - 1), p + (q - p) * (2 * i + 1) / (2 * n - 1)) for i in range(n)]
    return [corners(pair) for pair in ends]


def circle(centre, radius) -> np.ndarray:
    n = 16
    angles = np.linspace(0, 2 * np.pi, 2 * n + 1)
    reach = np.where(np.arange(2 * n + 1) % 2, radius / np.cos(np.pi / n), radius)
    out = np.zeros((2 * n + 1, 3))
    out[:, 0] = centre[0] + reach * np.cos(angles)
    out[:, 1] = centre[1] + reach * np.sin(angles)
    return out


@lru_cache(maxsize=4096)
def _glyphs(text: str) -> tuple[np.ndarray, float]:
    """Typeset text at unit size: points with the baseline at y=0, and the width."""
    if not text.strip():
        return np.zeros((0, 3)), 0.0
    try:
        path = TextPath((0, 0), text, size=_UNIT, prop=_TEXT)
    except ValueError:  # formula mathtext can't typeset: show its source instead
        path = TextPath((0, 0), text.replace("$", ""), size=_UNIT, prop=_TEXT)
    outlines, current = [], []
    for verts, code in path.iter_segments(curves=True, simplify=False):
        v = verts.reshape(-1, 2)
        if code == path.MOVETO:
            if len(current) > 1:
                outlines.append(np.array(current))
            current = [v[0]]
        elif code == path.LINETO:
            current += [(current[-1] + v[0]) / 2, v[0]]
        elif code == path.CURVE3:
            current += [v[0], v[1]]
        elif code == path.CURVE4:
            p0, (p1, p2, p3) = current[-1], v
            mid = (p0 + 3 * p1 + 3 * p2 + p3) / 8
            current += [(p0 + 3 * p1) / 4, mid, (3 * p2 + p3) / 4, p3]
        elif code == path.CLOSEPOLY and current:
            current += [(current[-1] + current[0]) / 2, current[0]]
    if len(current) > 1:
        outlines.append(np.array(current))
    flat = [np.column_stack([o, np.zeros(len(o))]) / _UNIT for o in outlines]
    points = join(flat)
    return points, float(points[:, 0].max()) if len(points) else 0.0


def text_width(text: str, size: float) -> float:
    return _glyphs(text)[1] * size


def text(content: str, at, size: float, align: str = "left", max_width: float | None = None) -> np.ndarray:
    """Points for text whose baseline starts/centres/ends at `at`."""
    points, width = _glyphs(content)
    if max_width and width * size > max_width:
        size = max_width / width
    shift = {"left": 0.0, "center": width / 2, "right": width}[align]
    return (points - [shift, 0, 0]) * size + [at[0], at[1], 0]


def matrix(rows, left, baseline, size) -> tuple[list[np.ndarray], float]:
    """Paths for a bracketed matrix or column vector, and its width."""
    cells = [[_glyphs(f"${cell}$") for cell in row] for row in rows]
    widths = [max(row[j][1] for row in cells) * size for j in range(len(cells[0]))]
    gap, line, pad, bar = 0.45 * size, 1.15 * size, 0.18 * size, 0.045 * size
    middle = baseline + 0.32 * size  # the height a minus sign sits at
    paths, at = [], left + pad + bar
    for j, width in enumerate(widths):
        for i, row in enumerate(cells):
            points, w = row[j]
            y = middle + ((len(rows) - 1) / 2 - i) * line - 0.32 * size
            paths.append(points * size + [at + (width - w * size) / 2, y, 0])
        at += width + gap
    total = at - gap + pad + bar - left
    half, lip = len(rows) * line / 2 + 0.05 * size, 0.16 * size
    for edge, inward in ((left, 1), (left + total, -1)):
        x0, x1, x2 = edge, edge + inward * bar, edge + inward * lip
        paths.append(corners([
            (x0, middle - half), (x2, middle - half), (x2, middle - half + bar), (x1, middle - half + bar),
            (x1, middle + half - bar), (x2, middle + half - bar), (x2, middle + half), (x0, middle + half),
            (x0, middle - half)]))
    return paths, total


def formula(items, at, size, max_width=None) -> np.ndarray:
    """A line of maths. Items are LaTeX strings, or lists of rows for matrices."""
    items = [items] if isinstance(items, str) else items

    def lay_out(size):
        paths, left = [], at[0]
        for item in items:
            if isinstance(item, str):
                if item:
                    paths.append(text(f"${item}$", (left, at[1]), size))
                    left += text_width(f"${item}$", size)
            else:
                drawn, width = matrix(item, left + 0.14 * size, at[1], size)
                paths += drawn
                left += width + 0.2 * size
            left += 0.12 * size
        return paths, left - at[0]

    paths, width = lay_out(size)
    if max_width and width > max_width:
        paths, width = lay_out(size * max_width / width)
    return join(paths)


def arrow(start, end, thickness=0.055, head=True) -> np.ndarray:
    """A filled arrow between two screen points."""
    start, end = np.asarray(start, float)[:2], np.asarray(end, float)[:2]
    length = np.hypot(*(end - start))
    if length < 1e-6:
        return np.zeros((0, 3))
    along = (end - start) / length
    side = np.array([-along[1], along[0]])
    t = thickness / 2
    if not head:
        return corners([start + side * t, start - side * t, end - side * t, end + side * t, start + side * t])
    tip = min(0.26, 0.5 * length)
    neck = end - along * tip
    return corners([start + side * t, start - side * t, neck - side * t, neck - side * tip * 0.42, end,
                    neck + side * tip * 0.42, neck + side * t, start + side * t])


# ---- Mobjects ---------------------------------------------------------------

class Stroke(VMobject):
    def __init__(self, color, width=3.0, opacity=1.0):
        super().__init__(stroke_color=color, stroke_width=width, stroke_opacity=opacity, fill_opacity=0)

    def draw(self, *paths):
        self.set_points(join(paths))
        return self


class Fill(VMobject):
    def __init__(self, color, opacity=1.0, outline=0.0):
        super().__init__(
            fill_color=color, fill_opacity=opacity,
            stroke_color=color, stroke_width=outline, stroke_opacity=1.0 if outline else 0.0,
        )

    def draw(self, *paths):
        self.set_points(join(paths))
        return self

    def get_shader_data(self):
        # manim fills by fanning triangles out from one base point. Across a whole
        # line of text the rounding errors show as streaks, so give every separate
        # outline its own base point.
        self.get_joint_angles()
        base = self.data["base_normal"]
        start = 0
        for end in self.get_subpath_end_indices():
            base[start:end + 1:2] = self.data["point"][start]
            start = end + 2
        return Mobject.get_shader_data(self)


# ---- Coordinates ------------------------------------------------------------

class Plane:
    """Maths coordinates inside a rectangle of the screen, with grid and labels."""

    across = up = True  # whether each axis is numbered; charts of named things don't need both

    def __init__(self, box=style.PLOT):
        self.left, self.right, self.bottom, self.top = box
        self.backdrop = Fill(style.PANEL).draw(rectangle(*box))
        self.grid = Stroke(style.GRID, 1.5)
        self.axes = Stroke(style.AXIS, 2.5)
        self.labels = Fill(style.MUTED)
        self.mobjects = [self.backdrop, self.grid, self.axes, self.labels]
        self.look_at((-6.0, 6.0))

    def look_at(self, xs, ys=None, y_centre=0.0):
        """Show an x range; y keeps the same scale unless a range is given."""
        self.x0, self.x1 = map(float, xs)
        if ys is None:
            half = (self.x1 - self.x0) * (self.top - self.bottom) / (self.right - self.left) / 2
            ys = (y_centre - half, y_centre + half)
        self.y0, self.y1 = map(float, ys)
        self._draw()

    def remember(self):
        return (self.x0, self.x1), (self.y0, self.y1)

    def restore(self, view):
        self.look_at(*view)

    def pan(self, dx, dy):
        mx, my = dx / self.x_scale, dy / self.y_scale
        self.look_at((self.x0 - mx, self.x1 - mx), (self.y0 - my, self.y1 - my))

    def zoom(self, factor, point):
        cx, cy = self.to_maths(point)
        width = (self.x1 - self.x0) * factor
        if 1e-3 < width < 1e4:
            self.look_at([cx + (v - cx) * factor for v in (self.x0, self.x1)],
                         [cy + (v - cy) * factor for v in (self.y0, self.y1)])

    @property
    def x_scale(self):
        return (self.right - self.left) / (self.x1 - self.x0)

    @property
    def y_scale(self):
        return (self.top - self.bottom) / (self.y1 - self.y0)

    def to_screen(self, xs, ys) -> np.ndarray:
        xs, ys = np.broadcast_arrays(np.atleast_1d(xs), np.atleast_1d(ys))
        return np.column_stack([
            self.left + (xs - self.x0) * self.x_scale,
            self.bottom + (ys - self.y0) * self.y_scale,
        ])

    def to_maths(self, point):
        return (self.x0 + (point[0] - self.left) / self.x_scale,
                self.y0 + (point[1] - self.bottom) / self.y_scale)

    def contains(self, point) -> bool:
        return self.left <= point[0] <= self.right and self.bottom <= point[1] <= self.top

    def shows(self, xv, yv) -> bool:
        return bool(self.x0 <= xv <= self.x1 and self.y0 <= yv <= self.y1)

    def samples(self, n=700) -> np.ndarray:
        return np.linspace(self.x0, self.x1, n)

    def segment(self, p, q):
        """The visible part of a straight line, as two maths points, or None."""
        p, q = np.asarray(p, float), np.asarray(q, float)
        d, enter, leave = q - p, 0.0, 1.0
        for k, (low, high) in enumerate(((self.x0, self.x1), (self.y0, self.y1))):
            if d[k] == 0:
                if not low <= p[k] <= high:
                    return None
                continue
            a, b = sorted(((low - p[k]) / d[k], (high - p[k]) / d[k]))
            enter, leave = max(enter, a), min(leave, b)
        return (p + enter * d, p + leave * d) if enter < leave else None

    def line(self, p, q) -> list[np.ndarray]:
        part = self.segment(p, q)
        return [] if part is None else [corners(self.to_screen(*np.transpose(part)))]

    def arrow(self, p, q) -> list[np.ndarray]:
        part = self.segment(p, q)
        if part is None:
            return []
        return [arrow(*self.to_screen(*np.transpose(part)), head=self.shows(*q))]

    def polygon(self, points) -> list[np.ndarray]:
        """A filled shape cut to the box."""
        shape = [np.asarray(p, float) for p in points]
        for k, limit, sign in ((0, self.x0, 1), (0, self.x1, -1), (1, self.y0, 1), (1, self.y1, -1)):
            kept = []
            for a, b in zip(shape, shape[1:] + shape[:1]):
                in_a, in_b = sign * (a[k] - limit) >= 0, sign * (b[k] - limit) >= 0
                if in_a:
                    kept.append(a)
                if in_a != in_b:
                    kept.append(a + (b - a) * (limit - a[k]) / (b[k] - a[k]))
            shape = kept
            if len(shape) < 3:
                return []
        return [corners(self.to_screen(*np.transpose([*shape, shape[0]])))]

    def clamp_y(self, ys) -> np.ndarray:
        return np.clip(ys, self.y0, self.y1)

    def curve(self, xs, ys) -> list[np.ndarray]:
        """Paths for a curve, cut cleanly where it leaves the box or is undefined."""
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        inside = np.isfinite(ys) & (ys >= self.y0) & (ys <= self.y1)
        edges = np.flatnonzero(np.diff(np.concatenate([[0], inside.astype(int), [0]])))
        paths = []
        for start, stop in zip(edges[0::2], edges[1::2]):
            px, py = list(xs[start:stop]), list(ys[start:stop])
            for i, j, at_front in ((start, start - 1, True), (stop - 1, stop, False)):
                if 0 <= j < len(xs) and np.isfinite(ys[j]):
                    wall = self.y1 if ys[j] > self.y1 else self.y0
                    t = (wall - ys[i]) / (ys[j] - ys[i]) if ys[j] != ys[i] else 0
                    point = (xs[i] + t * (xs[j] - xs[i]), wall)
                    px.insert(0, point[0]) if at_front else px.append(point[0])
                    py.insert(0, point[1]) if at_front else py.append(point[1])
            if len(px) > 1:
                paths.append(corners(self.to_screen(px, py)))
        return paths

    def path(self, xs, ys, jump=np.inf) -> list[np.ndarray]:
        """Paths for any line through the points, cut at every edge of the box.

        Steps longer than `jump` on the screen are gaps: the two sides of a pole.
        """
        points = self.to_screen(xs, ys)
        p, d = points[:-1], np.diff(points, axis=0)
        enter, leave = np.zeros(len(d)), np.ones(len(d))
        with np.errstate(all="ignore"):
            shown = np.isfinite(d).all(axis=1) & (np.hypot(*d.T) < jump)
            for k, low, high in ((0, self.left, self.right), (1, self.bottom, self.top)):
                a, b = (low - p[:, k]) / d[:, k], (high - p[:, k]) / d[:, k]
                still = d[:, k] == 0
                shown &= ~still | ((p[:, k] >= low) & (p[:, k] <= high))
                enter = np.where(still, enter, np.maximum(enter, np.minimum(a, b)))
                leave = np.where(still, leave, np.minimum(leave, np.maximum(a, b)))
            shown &= enter < leave
            starts, ends = p + enter[:, None] * d, p + leave[:, None] * d
        which = np.flatnonzero(shown)
        if len(which) == 0:
            return []
        breaks = np.flatnonzero((np.diff(which) > 1) | (leave[which[:-1]] < 1) | (enter[which[1:]] > 0)) + 1
        return [corners(np.concatenate([starts[run], ends[run[-1:]]])) for run in np.split(which, breaks)]

    def _draw(self):
        lines, axes, labels = [], [], []
        size = 0.17
        axis_y = float(np.clip(self.to_screen(0, 0)[0, 1], self.bottom + 0.3, self.top))
        axis_x = float(np.clip(self.to_screen(0, 0)[0, 0], self.left + 0.05, self.right - 0.55))
        for v in ticks(self.x0, self.x1, 11) if self.across else []:
            sx = self.to_screen(v, 0)[0, 0]
            line = corners([(sx, self.bottom), (sx, self.top)])
            (axes if v == 0 else lines).append(line)
            if v != 0 and self.left + 0.25 < sx < self.right - 0.25:
                labels.append(text(tick_label(v), (sx, axis_y - 0.24), size, "center"))
        for v in ticks(self.y0, self.y1, 7) if self.up else []:
            sy = self.to_screen(0, v)[0, 1]
            line = corners([(self.left, sy), (self.right, sy)])
            (axes if v == 0 else lines).append(line)
            if v != 0 and self.bottom + 0.15 < sy < self.top - 0.15:
                labels.append(text(tick_label(v), (axis_x + 0.08, sy - 0.06), size))
        self.grid.draw(*lines)
        self.axes.draw(*axes)
        self.labels.draw(*labels)


class PolarPlane(Plane):
    """The same plane, ruled in circles and angles."""

    def _draw(self):
        middle = self.to_screen(0, 0)[0]
        corner = [np.hypot(a, b) for a in (self.x0, self.x1) for b in (self.y0, self.y1)]
        inside = self.shows(0, 0)
        far, near = max(corner), 0.0 if inside else min(abs(v) for v in (self.x0, self.x1, self.y0, self.y1))
        rings = [r for r in ticks(near, far, 7 if inside else 12) if r > 0][:40]
        turn = np.linspace(0, 2 * np.pi, 181)
        self.grid.draw(*(p for r in rings for p in self.path(r * np.cos(turn), r * np.sin(turn))),
                       *(p for k in range(24) if k % 6 for p in self.line((0, 0), (far * np.cos(k * np.pi / 12), far * np.sin(k * np.pi / 12)))))
        self.axes.draw(*self.line((-far, 0), (far, 0)), *self.line((0, -far), (0, far)))
        labels = [text(tick_label(r), at + [0.06, -0.22], 0.17) for r in rings for at in self.to_screen(r, 0)
                  if self.left < at[0] < self.right - 0.3 and self.bottom + 0.3 < at[1] < self.top]
        out = min(self.top - middle[1], middle[1] - self.bottom, middle[0] - self.left, self.right - middle[0]) - 0.22
        if inside and out > 0.8:
            for k, name in enumerate(("", r"\pi/6", r"\pi/3", r"\pi/2", r"2\pi/3", r"5\pi/6", r"\pi", r"7\pi/6", r"4\pi/3", r"3\pi/2", r"5\pi/3", r"11\pi/6")):
                if name:
                    labels.append(text(f"${name}$", middle + out * np.array([np.cos(k * np.pi / 6), np.sin(k * np.pi / 6)]) + [0, -0.06], 0.18, "center"))
        self.labels.draw(*labels)


def ticks(lo, hi, about) -> list[float]:
    raw = (hi - lo) / about
    power = 10.0 ** np.floor(np.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw * 0.999)
    return [float(k * step) for k in range(int(np.ceil(lo / step)), int(np.floor(hi / step)) + 1)]


def tick_label(value) -> str:
    return f"{value:.6g}".replace("-", "−")


# ---- Controls ---------------------------------------------------------------

class Eased:
    """A value that glides to its target, so every change is an animation."""

    def __init__(self, value, speed=9.0):
        self.value = self.target = float(value)
        self.speed = speed

    def step(self, dt) -> bool:
        gap = self.target - self.value
        if gap == 0:
            return False
        self.value = self.target if abs(gap) < 1e-4 else self.value + gap * (1 - np.exp(-self.speed * dt))
        return True


class EasedPoint:
    """A point (or list of numbers) that glides to its target."""

    def __init__(self, value):
        self.parts = [Eased(v) for v in value]

    @property
    def value(self) -> np.ndarray:
        return np.array([p.value for p in self.parts])

    @property
    def target(self) -> np.ndarray:
        return np.array([p.target for p in self.parts])

    def set(self, value):
        for part, v in zip(self.parts, value):
            part.target = float(v)

    def step(self, dt) -> bool:
        return any([p.step(dt) for p in self.parts])


class Slider(Eased):
    def __init__(self, label, value, low, high, step, show=tick_label):
        super().__init__(value)
        self.label, self.low, self.high, self.increment, self.show = label, low, high, step, show
        self.row = 0.0
        self.hidden = False
        self.track = Stroke(style.AXIS, 5)
        self.filled = Stroke(style.ACCENT, 5)
        self.knob = Fill(style.HANDLE)
        self.words = Fill(style.INK)
        self.mobjects = [self.track, self.filled, self.knob, self.words]

    height = 0.88
    tight = 0.64

    def place(self, top):
        self.row = top - 0.62
        self.draw()

    def set(self, value):
        value = round(float(value) / self.increment) * self.increment
        self.target = float(np.clip(round(value, 10), self.low, self.high))

    def draw(self):
        if self.hidden:
            for piece in self.mobjects:
                piece.draw()
            return
        left, right = style.SIDE[:2]
        shown = np.clip(self.value, self.low, self.high)
        at = left + (right - left) * (shown - self.low) / (self.high - self.low)
        self.track.draw(corners([(left, self.row), (right, self.row)]))
        self.filled.draw(corners([(left, self.row), (max(at, left + 1e-3), self.row)]))
        self.knob.draw(circle((at, self.row), 0.13))
        self.words.draw(text(self.label, (left, self.row + 0.27), 0.23),
                        text(self.show(self.target), (right, self.row + 0.27), 0.23, "right"))

    def grab(self, point) -> bool:
        left, right = style.SIDE[:2]
        return not self.hidden and left - 0.2 <= point[0] <= right + 0.2 and abs(point[1] - self.row) < 0.25

    def drag(self, point):
        left, right = style.SIDE[:2]
        self.set(self.low + (self.high - self.low) * (point[0] - left) / (right - left))


class Choice:
    """A row of options, one of which is selected."""
    height = 0.88
    tight = 0.82  # the least it can take up without touching what's below

    def __init__(self, label, options: dict[str, object], value):
        self.label, self.options, self.value = label, options, value
        self.row = 0.0
        self.chosen = Fill(style.ACCENT, 0.22)
        self.words = Fill(style.INK)
        self.mobjects = [self.chosen, self.words]

    def place(self, top):
        self.row = top - 0.6
        self.draw()

    def _cells(self):
        left, right = style.SIDE[:2]
        widths = np.full(len(self.options), (right - left) / len(self.options))
        needed = np.array([text_width(name, 0.2) + 0.14 for name in self.options])
        if (needed > widths).any():  # long names get more of the row
            widths = needed * (right - left) / needed.sum()
        ends = left + np.r_[0, np.cumsum(widths)]
        return [(name, value, a, b) for (name, value), a, b in zip(self.options.items(), ends, ends[1:])]

    def set(self, value):
        self.value = value

    def draw(self):
        words = [text(self.label, (style.SIDE[0], self.row + 0.27), 0.23)]
        self.chosen.draw()  # none, if it's set to something that isn't listed
        for name, value, a, b in self._cells():
            words.append(text(name, ((a + b) / 2, self.row - 0.1), 0.2, "center", max_width=b - a - 0.06))
            if value == self.value:
                self.chosen.draw(rectangle(a, b, self.row - 0.23, self.row + 0.15))
        self.words.draw(*words)

    def step(self, dt) -> bool:
        return False

    def grab(self, point) -> bool:
        for _, value, a, b in self._cells():
            if a <= point[0] < b and abs(point[1] - self.row + 0.04) < 0.22:
                self.value = value
                return True
        return False

    def drag(self, point):
        pass
