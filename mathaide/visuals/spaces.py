"""Matrices with up to three rows and columns, seen as transformations of space."""
from __future__ import annotations

from itertools import product

import numpy as np

from mathaide import style
from mathaide.analysis import number
from mathaide.manim import CameraFrame, Cone, Cube, Cylinder, SGroup, ThreeDAxes
from mathaide.pieces import Choice, Eased, Fill, Slider, Stroke, circle, rectangle, surround, text
from mathaide.visuals.base import TipHandle
from mathaide.visuals.matrices import MatrixVisual, clean, rows
from mathaide.visuals.vectors import COLOURS as ARROW_COLOURS
from mathaide.visuals.vectors import LETTERS, Vectors, column

COLOURS = (style.MAIN, style.ACCENT, style.THIRD)
HATS = (r"\hat{\imath}", r"\hat{\jmath}", r"\hat{k}")
ORIGIN = np.zeros(3)


class View:
    """Where manim's 3D camera is. Dragging turns it and scrolling zooms."""

    def __init__(self):
        self.left, self.right, self.bottom, self.top = style.PLOT
        self.backdrop = Fill(style.PANEL).draw(rectangle(*style.PLOT))
        self.mobjects = [self.backdrop]
        # Covers whatever pokes out of the panel, since 3D pieces can't be cut to it.
        self.mask = Fill(style.BACKGROUND).draw(*surround(style.PLOT))
        self.frame = CameraFrame(fovy=np.radians(25))
        self.theta, self.phi, self.scale = Eased(-65, 4.0), Eased(82, 4.0), Eased(1.0, 6.0)  # degrees
        self.theta.target, self.phi.target = -28, 68
        self.angles = [self.theta, self.phi, self.scale]

    def remember(self):
        return [angle.target for angle in self.angles]

    def restore(self, view):
        for angle, value in zip(self.angles, view):
            angle.target = value

    def look(self, radius):
        self.scale.target = radius / (0.44 * (self.top - self.bottom))

    def aim(self):
        """Point the camera so that the origin sits in the middle of the panel."""
        self.frame.reorient(self.theta.value, self.phi.value, 0)
        across, up, _ = self.frame.get_inverse_camera_rotation_matrix()
        middle = (self.left + self.right) / 2 * across + (self.bottom + self.top) / 2 * up
        self.frame.move_to(-middle)

    def world(self, p) -> np.ndarray:
        """Where maths coordinates go in manim's space. Zooming scales the maths, not
        the camera, because manim's line widths follow the camera."""
        return np.asarray(p, float) / self.scale.value

    def depth(self, p) -> float:
        """How much smaller perspective draws things at p, as in manim's shader."""
        z = self.frame.to_fixed_frame_point(self.world(p))[2]
        return 1 - z / self.frame.get_focal_distance()

    def to_screen(self, p) -> np.ndarray:
        return self.frame.to_fixed_frame_point(self.world(p))[:2] / self.depth(p)

    def contains(self, point) -> bool:
        return self.left <= point[0] <= self.right and self.bottom <= point[1] <= self.top

    def to_maths(self, point):
        return point[0], point[1]

    def pan(self, dx, dy):
        self.theta.value = self.theta.target = self.theta.target - 30 * dx
        self.phi.value = self.phi.target = float(np.clip(self.phi.target + 30 * dy, 1, 179))

    def zoom(self, factor, point):
        self.scale.value = self.scale.target = float(np.clip(self.scale.target * factor, 0.05, 200))


class Solid(SGroup):
    """manim surfaces that are redrawn by transforming their original shape."""

    def __init__(self, *surfaces):
        super().__init__(*surfaces)
        self.original = [{key: s.data[key].astype(float) for key in s.pointlike_data_keys} for s in surfaces]

    def place(self, which, matrix, shift=ORIGIN):
        surface = self.submobjects[which]
        for key, points in self.original[which].items():
            surface.data[key][:] = points @ np.transpose(matrix) + shift
        surface.note_changed_data()


class SolidArrow(Solid):
    def __init__(self, colour, opacity=1.0):
        looks = dict(color=colour, opacity=opacity, shading=(0.2, 0.2, 0.3))
        super().__init__(Cylinder(height=1, radius=1, resolution=(17, 2), **looks).shift([0, 0, 0.5]),
                         Cone(resolution=(25, 5), **looks))
        self.apply_depth_test()

    def draw(self, tip):
        """An arrow from the origin."""
        length = np.linalg.norm(tip)
        if length < 1e-6:
            for which in (0, 1):
                self.place(which, np.zeros((3, 3)))
            return
        along = tip / length
        side = np.cross(along, [0, 0, 1] if abs(along[2]) < 0.9 else [1, 0, 0])
        side /= np.linalg.norm(side)
        turned = np.column_stack([side, np.cross(along, side), along])
        head = min(0.3, 0.5 * length)
        self.place(0, turned * [0.03, 0.03, length - head])
        self.place(1, turned * [0.35 * head, 0.35 * head, head], along * (length - head))


class SpaceHandle(TipHandle):
    """Drags a tip parallel to the screen, staying in the space it belongs to."""

    def draw(self, at):
        spot = self.visual.plane.to_screen(at) if at is not None else None
        self.position = spot if spot is not None and self.visual.plane.contains(spot) else None
        self.dot.draw(*([circle(spot, 0.09)] if self.position is not None else []))

    def drag(self, point):
        view, at = self.visual.plane, self.point.target
        p = np.append(at, np.zeros(3 - len(at)))
        away = (np.asarray(point[:2]) - view.to_screen(p)) * view.depth(p) * view.scale.value
        camera = view.frame.get_inverse_camera_rotation_matrix()[:2, :len(at)]
        self.point.set(np.round((at + np.linalg.pinv(camera, rcond=0.2) @ away) / self.snap) * self.snap)

    def release(self):
        self.visual.fit()


def path(p, q) -> np.ndarray:
    return np.array([p, (np.add(p, q)) / 2, q], float)


class InSpace:
    """The turning camera, axes and floor that every 3D visual stands on."""
    formula_size = 0.27

    def build_space(self):
        self.plane = View()
        self.eased += self.plane.angles
        self.axes = ThreeDAxes((-4, 4), (-4, 4), (-4, 4)).set_stroke(style.AXIS, 2)
        self.axes_unit, self.far = 1.0, 4.0
        self.floor = Stroke(style.GRID, 1.5)
        self.axis_names = Fill(style.MUTED)
        self.names = Fill(style.INK)

    def draw_space(self):
        view = self.plane
        view.aim()
        scale = view.scale.value
        unit = float(next((u for u in (1, 2, 5, 10, 20, 50, 100, 200) if 4 * u > 1.8 * scale), 500))
        self.axes.scale(unit / scale / self.axes_unit, about_point=ORIGIN)
        self.axes_unit, self.far = unit / scale, 4 * unit
        far, marks = self.far, np.arange(-4, 5) * unit
        self.floor.draw(*(self.line(*ends) for k in marks
                          for ends in (((k, -far, 0), (k, far, 0)), ((-far, k, 0), (far, k, 0)))))
        self.axis_names.draw(*(p for name, e in zip("xyz", np.eye(3)) for p in self._name(name, 1.05 * far * e, 0.24)))

    def line(self, p, q):
        return path(self.plane.world(p), self.plane.world(q))

    def _name(self, latex, tip, size=0.27):
        view = self.plane
        spot = view.to_screen(tip)
        out = spot - view.to_screen(ORIGIN)
        spot = spot + 0.22 * out / max(np.hypot(*out), 1e-9) + [0, -0.08]
        return [text(f"${latex}$", spot, size, "left" if out[0] >= 0 else "right")] if view.contains(spot) and view.contains(spot + [0, 0.2]) else []


class Spaces(InSpace, MatrixVisual):
    title = "Matrix as a transformation of space"

    def setup(self, params):
        wide = np.shape(params["matrices"][-1])[1]
        self.load(params, [-1.0, 1.0, 2.0] if wide == 3 else [-1.0, 2.0])
        self.build_space()
        steps = len(self.columns)
        self.progress = Slider("apply" if steps == 1 else "apply $B$, then $A$", steps, 0, steps, 0.01,
                               lambda v: f"{v / steps:.0%}")
        self.progress.value, self.progress.speed = 0.0, 2.6
        self.controls = [self.progress]
        if self.square:
            self.eigen = Choice("eigenvectors", {"off": False, "on": True}, params.get("eigen", False))
            self.controls.append(self.eigen)
        if self.product:
            self.title = "Matrix product: one transformation after another"

        self.grid = Stroke(style.MAIN, 1.5, 0.45)
        self.cube = Solid(*Cube(color=style.ACCENT, opacity=0.13, side_length=1).shift([0.5, 0.5, 0.5]).submobjects)
        self.edges = Stroke(style.ACCENT, 2, 0.7)
        self.eigen_lines = Stroke(style.HANDLE, 2.5)
        self.basis = [SolidArrow(colour) for colour in COLOURS[:self.size[1]]]
        self.before, self.after = SolidArrow(style.GOOD, 0.4), SolidArrow(style.GOOD)
        self.vector_handle = SpaceHandle(self, self.vector)
        self.basis_handles = [] if self.product else [SpaceHandle(self, c) for c in self.columns[0]]
        # In manim's 3D space; everything else stays flat on the screen.
        self.solids = [self.floor, self.axes, self.grid, self.cube, self.edges, self.eigen_lines,
                       *self.basis, self.after, self.before]
        self.over = [*self.solids, self.plane.mask, self.axis_names, self.names, self.vector_handle.dot,
                     *(h.dot for h in self.basis_handles)]
        self.fit()
        self.plane.scale.value = self.plane.scale.target

    def fit(self):
        m, v = self.total(), self.vector.target
        self.plane.look(max(2.6, 1.15 * max(np.linalg.norm(p) for p in (*m.T, m @ v, v, m.sum(axis=1)))))

    def current(self) -> np.ndarray:
        """3x3: the transformation as far as the slider has taken it."""
        out, left = np.eye(3), self.progress.value
        for i in reversed(range(len(self.columns))):
            out = part_way(self.matrix(i), float(np.clip(left, 0, 1))) @ out
            left -= 1
        return out

    def redraw(self):
        view, m, n = self.plane, self.current(), self.size[1]
        self.draw_space()
        line, far = self.line, self.far

        square = np.diag([1.0] * n + [0.0] * (3 - n))
        lines = [ends for k in range(-2, 3) for ends in (((-2, k, 0), (2, k, 0)), ((k, -2, 0), (k, 2, 0)))]
        self.grid.draw(*(line(m @ square @ a, m @ square @ b) for a, b in (lines if n > 1 else [((-2, 0, 0), (2, 0, 0))])))
        for which in range(len(self.cube.submobjects)):
            self.cube.place(which, view.world(m @ square))
        corners = [np.array(c) for c in product((0, 1), repeat=n)]
        self.edges.draw(*(line(m[:, :n] @ c, m[:, :n] @ c + m[:, i]) for c in corners for i in range(n) if c[i] == 0))

        tips = [m[:, i] for i in range(n)]
        for arrow, tip in zip(self.basis, tips):
            arrow.draw(view.world(tip))
        v = np.zeros(3)
        v[:n] = self.vector.value
        self.before.draw(view.world(v))
        self.after.draw(view.world(m @ v))
        done = self.progress.value > self.progress.high - 0.005
        names = [*zip(HATS, tips), (r"\mathbf{v}", v)]
        if done:
            names.append((r"AB\mathbf{v}" if self.product else r"A\mathbf{v}", m @ v))
        self.names.draw(*(p for latex, tip in names for p in self._name(latex, tip)))
        self.vector_handle.draw(v)
        for handle, tip in zip(self.basis_handles, tips):
            handle.draw(tip if done else None)
        self.eigen_lines.draw(*(
            line(-far * full, far * full) for _, e in (self.eigenpairs() if self.square and self.eigen.value else [])
            for full in [np.append(e, np.zeros(3 - n))]))

    def formulas(self):
        a, v, total = rows(self.matrix(0, True)), column(self.vector.target), self.total()
        result = column(total @ self.vector.target)
        if self.product:
            return ["AB =", a, rows(self.matrix(1, True)), "=", rows(total)], [r"AB\mathbf{v} =", result]
        return ["A =", a], [r"A\mathbf{v} =", a, v, "=", result]

    def readout(self):
        m, (high, wide) = self.total(), self.size
        rank = int(np.linalg.matrix_rank(m, tol=1e-9))
        lines = []
        if self.square:
            det = float(np.linalg.det(m)) if rank == high else 0.0
            lines.append(f"determinant = {number(det)}")
            if det:
                lines.append(f"{('lengths', 'areas', 'volumes')[high - 1]} scale by {number(abs(det))}" + (", flipped" if det < 0 else ""))
        else:
            lines.append(f"takes {wide}D vectors to {high}D")
        if rank < wide:
            lines.append(f"squashes {('a line', 'a plane', 'space')[wide - 1]} to {('a point', 'a line', 'a plane')[rank]}")
        elif not self.square:
            lines.append("nothing gets squashed together")
        if self.square and self.eigen.value:
            lines += self.eigen_notes()
        return [*lines, "", "drag the background to turn"]

    def eigen_notes(self):
        pairs, m = self.eigenpairs(), self.total()
        if np.allclose(m, m[0, 0] * np.eye(len(m))):
            return [rf"every direction: $\lambda$ = {number(m[0, 0])}"]
        return [rf"$\lambda$ = {number(l)} along ({', '.join(number(c) for c in np.round(clean(e), 6) + 0.0)})" for l, e in pairs] \
            or ["no real eigenvectors"]

    def grab(self, point):
        return next((h for h in (*self.basis_handles, self.vector_handle) if h.hit(point)), None)


def part_way(m: np.ndarray, t: float) -> np.ndarray:
    """3x3: between doing nothing (t=0) and m (t=1), turning where m turns."""
    full = np.zeros((3, 3))
    full[:m.shape[0], :m.shape[1]] = m
    if m.shape[0] != m.shape[1] or np.linalg.det(m) <= 1e-9:
        return np.eye(3) + t * (full - np.eye(3))
    if len(m) < 3:
        full[range(len(m), 3), range(len(m), 3)] = 1  # leave unused directions alone
    u, s, vt = np.linalg.svd(full)
    stretch = vt.T @ np.diag(s) @ vt
    return turn(u @ vt, t) @ (np.eye(3) + t * (stretch - np.eye(3)))


def turn(rotation: np.ndarray, t: float) -> np.ndarray:
    """A rotation by the fraction t of the given one, about the same axis."""
    angle = np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1))
    if angle < 1e-7:
        return np.eye(3)
    # R + R^T - (tr R - 1) I is a multiple of (axis)(axis)^T, even for a half turn
    outer = rotation + rotation.T - (np.trace(rotation) - 1) * np.eye(3)
    axis = outer[:, np.argmax(np.diag(outer))]
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])

    def by(a):
        return np.eye(3) + np.sin(a) * cross + (1 - np.cos(a)) * cross @ cross
    if np.abs(by(angle) - rotation).max() > np.abs(by(-angle) - rotation).max():
        angle = -angle
    return by(t * angle)


class SpaceVectors(InSpace, Vectors):
    """One to four vectors in space: combining them, their dot product or their cross product."""
    title = "Vectors in space"
    dims = 3
    modes = {"combine": "combine", "dot": "dot", "cross": "cross"}
    partner = (-1.0, 1.0, 1.0)
    spare = [(1.0, -2.0, 1.0), (-1.0, -1.0, 2.0), (2.0, 1.0, 0.0), (0.0, 2.0, 1.0), (-2.0, 1.0, 1.0)]
    handle_type = SpaceHandle

    def setup(self, params):
        self.load(params)
        self.build_space()
        self.shape = Solid(*Cube(color=style.GOOD, opacity=0.12, side_length=1).shift([0.5, 0.5, 0.5]).submobjects)
        self.edges, self.helpers = Stroke(style.GOOD, 2, 0.6), Stroke(style.MUTED, 2)
        self.arrows = [SolidArrow(colour) for colour in ARROW_COLOURS[:len(self.tips)]]
        self.ghosts = [SolidArrow(colour, 0.35) for colour in ARROW_COLOURS[:len(self.tips)]] if self.many else []
        self.result = SolidArrow(style.GOOD)
        self.solids = [self.floor, self.axes, self.shape, self.edges, self.helpers, *self.ghosts, *self.arrows, self.result]
        self.over = [*self.solids, self.plane.mask, self.axis_names, self.names, *(h.dot for h in self.handles)]
        self.fit()
        self.plane.scale.value = self.plane.scale.target

    def fit(self):
        self.fitted = self.mode.value
        points = [t.target for t in self.tips]
        if self.pair:
            points.append(np.cross(*points) if self.fitted == "cross" else points[0] + points[1])
        elif self.many:
            points += list(np.cumsum(points, axis=0))
        self.plane.look(max(2.6, 1.15 * max(np.linalg.norm(p) for p in points)))

    def redraw(self):
        if self.fitted != self.mode.value:
            self.fit()
        self.draw_space()
        world, line, grow = self.plane.world, self.line, self.reveal
        if self.many:
            self.draw_many()
            return
        u = self.tips[0].value
        v = self.tips[1].value if self.pair else ORIGIN
        a, b = self.scales[0].value, self.scales[1].value
        mode = self.mode.value if self.pair else "single"
        self.hide_scales(mode in ("dot", "cross"))
        names = [(r"\mathbf{u}", u), (r"\mathbf{v}", v)][:len(self.tips)]
        sides, helpers, result = None, [], ORIGIN
        if mode == "dot":
            result = u @ v / max(u @ u, 1e-12) * u
            reach = 2 * self.far / max(np.linalg.norm(u), 1e-9)
            helpers = [line(v, result), line(-reach * u, reach * u)]
        elif mode == "cross":
            result, sides = np.cross(u, v), (u, v)
            names.append((r"\mathbf{u} \times \mathbf{v}", result))
        elif mode == "combine":
            result, sides = a * u + b * v, (a * u, b * v)
            names.append((r"a\mathbf{u} + b\mathbf{v}", result))
        else:  # how far along each axis: across the floor, then up
            x, y, z = u
            helpers = [line(p, q) for p, q in ((ORIGIN, (x, 0, 0)), ((x, 0, 0), (x, y, 0)), (ORIGIN, (x, y, 0)), ((x, y, 0), u))]
            if abs(a - 1) > 1e-3:
                result = a * u
                names.append((r"a\mathbf{u}", result))
        p, q = sides or (ORIGIN, ORIGIN)
        for which in range(len(self.shape.submobjects)):
            self.shape.place(which, world(np.column_stack([p, q, ORIGIN])))
        self.edges.draw(*([line(ORIGIN, p), line(p, p + q), line(p + q, q), line(q, ORIGIN)] if sides else []))
        self.helpers.draw(*helpers)
        for arrow, tip in zip(self.arrows, (u, v)):
            arrow.draw(world(tip * grow))
        self.result.draw(world(result * grow))
        self.names.draw(*(points for latex, tip in names if np.linalg.norm(tip) > 1e-9 for points in self._name(latex, tip)))
        for handle, tip in zip(self.handles, self.tips):
            handle.draw(tip.value)

    def draw_many(self):
        world, grow, at, names = self.plane.world, self.reveal, ORIGIN, []
        for arrow, ghost, handle, tip, scale, letter in zip(self.arrows, self.ghosts, self.handles, self.tips, self.scales, LETTERS):
            v = tip.value
            arrow.draw(world(v * grow))
            step = scale.value * v * grow
            ghost.draw(world(step))
            ghost.shift(world(at) if np.linalg.norm(at) > 1e-6 or abs(scale.value - 1) > 1e-3 else [0, 0, -1e3])
            at = at + step
            handle.draw(v)
            names.append((rf"\mathbf{{{letter}}}", v))
        self.result.draw(world(at))
        # Three of them make a box, whose volume says whether they reach all of space.
        sides = np.column_stack([s.value * t.value for s, t in zip(self.scales, self.tips)]) if len(self.tips) == 3 else np.zeros((3, 3))
        for which in range(len(self.shape.submobjects)):
            self.shape.place(which, world(sides * grow))
        self.edges.draw(*(self.line(sides @ c, sides @ c + sides[:, i]) for c in map(np.array, product((0, 1), repeat=3)) for i in range(3) if c[i] == 0) if len(self.tips) == 3 else [])
        self.helpers.draw()
        self.names.draw(*(points for latex, tip in [*names, (r"\mathrm{sum}", at)] if np.linalg.norm(tip) > 1e-9 for points in self._name(latex, tip)))

    def formulas(self):
        given, built = super().formulas()
        if self.pair and self.mode.value == "cross":
            u, v = (t.target for t in self.tips)
            work = [[f"({number(u[i])})({number(v[j])}) - ({number(u[j])})({number(v[i])})"] for i, j in ((1, 2), (2, 0), (0, 1))]
            built = [r"\mathbf{u} \times \mathbf{v} =", work, "=", column(np.cross(u, v))]
        return given, built

    def readout(self):
        u = self.tips[0].target
        turn = ["", "drag the background to turn"]
        if self.many:
            volume = abs(np.linalg.det([t.target for t in self.tips])) if len(self.tips) == 3 else None
            return [*self.span(), *([f"volume of the box = {number(volume, 4)}"] if volume is not None else []), *turn]
        if not self.pair:
            above = np.degrees(np.arctan2(u[2], np.hypot(*u[:2])))
            return [f"{number(abs(above))}° {'above' if above >= 0 else 'below'} the floor", *turn]
        lines = super().readout()
        if self.mode.value == "cross":
            area = float(np.linalg.norm(np.cross(u, self.tips[1].target)))
            lines[-1:] = [f"its length = shaded area = {number(area)}", "at right angles to both"] if area > 1e-9 \
                else ["in line: no area, so it's zero"]
        return [*lines, *turn]
