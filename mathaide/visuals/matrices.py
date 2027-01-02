from __future__ import annotations

import numpy as np

from mathaide import style
from mathaide.analysis import number
from mathaide.edits import Part
from mathaide.examples import describe, matrix_examples
from mathaide.pieces import Choice, EasedPoint, Fill, Slider, Stroke, text
from mathaide.linked import Variable, coordinates
from mathaide.request import RequestError
from mathaide.visuals.base import Editable, TipHandle, Visual
from mathaide.visuals.vectors import ORIGIN, column

IDENTITY = np.eye(2)


class MatrixVisual(Editable, Visual):
    """What the views of a matrix share, whatever its size: one matrix or a product of two, and a vector."""
    kind = "matrix"
    subjects = {"matrices"}

    def load(self, params, usual_vector):
        self.accept(params, "matrices", "vectors", "eigen", "size")
        given = [np.array(m, float) for m in params["matrices"]]
        self.shapes = [m.shape for m in given]
        self.size = (self.shapes[0][0], self.shapes[-1][1])
        self.square = self.size[0] == self.size[1]
        self.product = len(given) == 2
        self.check(params)
        # Stored by column, because the columns are where the basis vectors land.
        self.columns = [[EasedPoint(c) for c in m.T] for m in given]
        self.vector = EasedPoint((params.get("vectors") or [usual_vector[:self.size[1]]])[0])
        self.eased = [*(c for m in self.columns for c in m), self.vector]
        self.remember_start()

    colours = {"blue": "i", "yellow": "j", "purple": "k", "violet": "k", "green": "Av"}

    def parts(self):
        parts = {"v": Part("v", lambda: self.vector.target, self.vector.set),
                 "Av": Part("ABv" if self.product else "Av", lambda: self.total() @ self.vector.target, self.aim_result)}
        if not self.product:
            for letter, c in zip("ijk", self.columns[0]):
                parts[letter] = Part(f"{letter}-hat", lambda c=c: c.target, c.set)
        return parts

    def variables(self):
        """The entries laid out as they're written, then the vector and where it lands."""
        out = []
        for letter, columns in zip("ab", self.columns):
            cells = [coordinates(c, [f"${letter}_{{{i + 1}{j + 1}}}$" for i in range(len(c.parts))], across=len(columns)) for j, c in enumerate(columns)]
            out += [column[i] for i in range(len(cells[0])) for column in cells]
        names = "xyz"
        out += coordinates(self.vector, [f"$v_{names[i]}$" for i in range(self.size[1])], across=self.size[1])

        def land(i):
            def run(value):
                wanted = self.total() @ self.vector.target
                wanted[i] = value
                self.aim_result(wanted)
            return run
        result = "(ABv)" if self.product else "(Av)"
        return out + [Variable(f"${result}_{names[i]}$", lambda i=i: float((self.total() @ self.vector.target)[i]), land(i), across=self.size[0]) for i in range(min(self.size[0], 3))]

    def column_names(self):
        return [] if self.product else list("ijk"[:self.size[1]])

    def aim_result(self, wanted):
        """Move v to wherever makes Av the wanted vector, staying as close as possible to where it is."""
        m, v = self.total(), self.vector.target
        moved = v + np.linalg.pinv(m, rcond=1e-9) @ (wanted - m @ v)
        if not np.allclose(m @ moved, wanted, atol=1e-6):
            raise RequestError("No v gives that: this matrix squashes space, and that point isn't where it lands.")
        self.vector.set(np.round(moved, 9))

    def check(self, params):
        if len(params.get("vectors", [[0] * self.size[1]])[0]) != self.size[1]:
            raise RequestError(f"A {describe(self.size)} matrix acts on vectors with {self.size[1]} number{'s' * (self.size[1] > 1)}.")
        if params.get("eigen") and not self.square:
            raise RequestError("Only square matrices have eigenvectors.")

    def matrix(self, which, target=False) -> np.ndarray:
        return np.column_stack([c.target if target else c.value for c in self.columns[which]])

    def total(self, target=True) -> np.ndarray:
        out = np.eye(self.size[1])
        for i in reversed(range(len(self.columns))):  # the rightmost matrix acts first
            out = self.matrix(i, target) @ out
        return out

    def fit(self):
        """Make room for new numbers."""

    def update(self, params):
        self.accept(params, "matrices", "vectors", "eigen", "size")
        self.check(params)
        for columns, m in zip(self.columns, params.get("matrices", [])):
            for c, value in zip(columns, np.transpose(m)):
                c.set(value)
        if "vectors" in params:
            self.vector.set(params["vectors"][0])
        if "eigen" in params and self.square:
            self.eigen.set(params["eigen"])
            self.eigen.draw()
        if "matrices" in params or "vectors" in params:
            self.fit()

    def needs_rebuild(self, params):
        return "matrices" in params and [np.shape(m) for m in params["matrices"]] != self.shapes

    def eigenpairs(self) -> list[tuple[float, np.ndarray]]:
        """Real eigenvalues, largest first, leaving out repeats of the same direction."""
        values, vectors = np.linalg.eig(self.total())
        pairs = []
        for value, e in sorted(zip(values, vectors.T), key=lambda p: -p[0].real):
            if abs(value.imag) < 1e-7 and all(abs(np.real(e) @ other) < 1 - 1e-7 for _, other in pairs):
                pairs.append((round(float(value.real), 9) + 0.0, np.real(e) / np.linalg.norm(np.real(e))))
        return pairs


class Matrices(MatrixVisual):
    """A 2x2 matrix as a transformation of the plane; two show a product."""
    title = "Matrix as a transformation"
    examples = [dict(matrices=[m]) for m in matrix_examples((2, 2))]

    def setup(self, params):
        self.load(params, [-1.0, 2.0])
        steps = len(self.columns)
        self.progress = Slider("apply" if steps == 1 else "apply $B$, then $A$", steps, 0, steps, 0.01,
                               lambda v: f"{v / steps:.0%}")
        self.progress.value, self.progress.speed = 0.0, 2.6
        self.eigen = Choice("eigenvectors", {"off": False, "on": True}, params.get("eigen", False))
        self.controls = [self.progress, self.eigen]
        if self.product:
            self.title = "Matrix product: one transformation after another"

        self.grid = Stroke(style.MAIN, 1.5, 0.5)
        self.moved_axes = Stroke(style.INK, 2, 0.7)
        self.eigen_lines = Stroke(style.HANDLE, 2.5)
        self.area = Fill(style.ACCENT, 0.2)
        self.i_arrow, self.j_arrow = Fill(style.MAIN), Fill(style.ACCENT)
        self.before, self.after = Fill(style.GOOD, 0.4), Fill(style.GOOD)
        self.names = Fill(style.INK)
        self.vector_handle = TipHandle(self, self.vector)
        self.basis_handles = [] if self.product else [TipHandle(self, c) for c in self.columns[0]]
        self.over = [self.grid, self.moved_axes, self.area, self.eigen_lines, self.before, self.i_arrow,
                     self.j_arrow, self.after, self.names, self.vector_handle.dot,
                     *(h.dot for h in self.basis_handles)]
        self.fit()

    def fit(self):
        m, v = self.total(), self.vector.target
        points = [*m.T, m @ v, v, m.sum(axis=1)]
        half = max(5.0, 1.25 * max(max(abs(p[0]), abs(p[1]) * 1.9) for p in points))
        self.plane.look_at((-half, half))

    def current(self) -> np.ndarray:
        """The transformation as far as the slider has taken it."""
        out, left = IDENTITY, self.progress.value
        for i in reversed(range(len(self.columns))):
            out = part_way(self.matrix(i), float(np.clip(left, 0, 1))) @ out
            left -= 1
        return out

    def redraw(self):
        plane, m = self.plane, self.current()
        reach = 2.5 * max(plane.x1, -plane.x0, plane.y1, -plane.y0)
        try:  # enough lines to cover the view after transforming
            reach = min(60.0, max(reach, reach * np.linalg.norm(np.linalg.inv(m), 2) / 2.5))
        except np.linalg.LinAlgError:
            pass
        spacing = max(1, int(np.ceil(reach / 40)))
        lines, axes = [], []
        for k in range(-int(reach), int(reach) + 1):
            if k % spacing:
                continue
            for p, q in (((k, -reach), (k, reach)), ((-reach, k), (reach, k))):
                (lines if k else axes).extend(plane.line(m @ p, m @ q))
        self.grid.draw(*lines)
        self.moved_axes.draw(*axes)
        i, j = m.T
        self.area.draw(*(plane.polygon([ORIGIN, i, i + j, j]) if abs(np.linalg.det(m)) > 1e-6 else []))
        self.i_arrow.draw(*plane.arrow(ORIGIN, i))
        self.j_arrow.draw(*plane.arrow(ORIGIN, j))
        v = self.vector.value
        self.before.draw(*plane.arrow(ORIGIN, v))
        self.after.draw(*plane.arrow(ORIGIN, m @ v))
        done = self.progress.value > self.progress.high - 0.005
        crowded = min(np.hypot(*(v - i)), np.hypot(*(v - j))) * plane.x_scale < 0.35
        self.names.draw(*(p for latex, tip in (
            (r"\hat{\imath}", i), (r"\hat{\jmath}", j), (r"\ \ ,\ \mathbf{v}" if crowded else r"\mathbf{v}", v),
            ((r"AB\mathbf{v}" if self.product else r"A\mathbf{v}") if done else "", m @ v)) for p in self._name(latex, tip)))
        self.vector_handle.draw(v)
        for handle, tip in zip(self.basis_handles, (i, j)):
            handle.draw(tip) if done else handle.draw((np.inf, np.inf))
        self.eigen_lines.draw(*(
            p for _, e in (self.eigenpairs() if self.eigen.value else []) for p in plane.line(-100 * e, 100 * e)))

    def _name(self, latex, tip):
        if not latex or not self.plane.shows(*tip):
            return []
        spot = self.plane.to_screen(*tip)[0] + 0.2 * tip / max(np.hypot(*tip), 1e-9) + [0, -0.08]
        return [text(f"${latex}$", spot, 0.27, "left" if tip[0] >= 0 else "right")] if self.plane.contains(spot) else []

    def formulas(self):
        a = rows(self.matrix(0, True))
        v = self.vector.target
        if self.product:
            return ["AB =", a, rows(self.matrix(1, True)), "=", rows(self.total())], \
                   [r"AB\mathbf{v} =", rows(self.total()), column(v), "=", column(self.total() @ v)]
        return ["A =", a], [r"A\mathbf{v} =", a, column(v), "=", column(self.total() @ v)]

    def readout(self):
        m = self.total()
        det = float(np.linalg.det(m))
        det = 0.0 if abs(det) < 1e-9 else det
        lines = [f"determinant = {number(det)}"]
        if det == 0:
            lines.append("squashes the plane flat")
        else:
            lines.append(f"areas scale by {number(abs(det))}" + (", flipped" if det < 0 else ""))
        if self.eigen.value:
            pairs = self.eigenpairs()
            if not pairs:
                lines.append("no real eigenvectors")
            elif np.allclose(m, m[0, 0] * IDENTITY):
                lines.append(rf"every direction: $\lambda$ = {number(m[0, 0])}")
            else:
                lines += [rf"$\lambda$ = {number(l)} along ({number(clean(e)[0])}, {number(clean(e)[1])})"
                          for l, e in pairs]
        return lines

    def grab(self, point):
        return next((h for h in (*self.basis_handles, self.vector_handle) if h.hit(point)), None)


def rows(m) -> list[list[str]]:
    return [[number(c + 0.0) for c in row] for row in np.round(m, 6)]


def clean(e) -> np.ndarray:
    """An eigenvector scaled so its largest part is 1."""
    e = e / e[np.argmax(np.abs(e))]
    return np.where(np.abs(e) < 1e-9, 0.0, e)


def part_way(m: np.ndarray, t: float) -> np.ndarray:
    """Between doing nothing (t=0) and m (t=1), turning rather than collapsing."""
    if np.linalg.det(m) <= 1e-9:
        return IDENTITY + t * (m - IDENTITY)
    u, s, vt = np.linalg.svd(m)
    turn = u @ vt
    stretch = vt.T @ np.diag(s) @ vt
    angle = t * np.arctan2(turn[1, 0], turn[0, 0])
    c, n = np.cos(angle), np.sin(angle)
    return np.array([[c, -n], [n, c]]) @ (IDENTITY + t * (stretch - IDENTITY))
