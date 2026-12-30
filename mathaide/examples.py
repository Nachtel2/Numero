"""Matrices to show when a request gives only a size or a kind."""
from __future__ import annotations

import numpy as np

LARGEST = 3  # rows or columns: what can be drawn as space

CHOSEN = {
    (2, 2): [((2, 1), (1, 2)), ((0, -1), (1, 0)), ((1, 1), (0, 1)), ((1, 2), (2, 1)), ((1, 2), (0.5, 1))],
    (3, 3): [((1, -1, 0), (1, 1, 0), (0, 1, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
             ((1, 0, 1), (0, 1, 0), (0, 0, 1)), ((2, 0, 0), (0, 1, 0), (0, 0, 0.5)),
             ((1, 0, 1), (0, 1, 1), (1, 1, 2))],
    (2, 3): [((1, 0, 1), (0, 1, 1)), ((1, 0, 0), (0, 1, 0)), ((2, 1, 0), (0, 1, -1))],
    (1, 1): [((2,),), ((-1,),)],
    (1, 2): [((1, 1),), ((2, -1),)], (2, 1): [((2,), (1,)), ((-1,), (2,))],
    (1, 3): [((1, 1, 1),), ((1, 0, -1),)], (3, 1): [((2,), (1,), (1,)), ((1,), (-1,), (2,))],
    (3, 2): [((1, 0), (0, 1), (1, 1)), ((1, 1), (-1, 1), (0, 1)), ((2, 0), (0, 1), (0, 1))],
}


SPACE_VECTORS = [[(2.0, 0.0, 1.0), (0.0, 2.0, 1.0)], [(2.0, 1.0, 0.0), (-1.0, 1.0, 1.0)], [(1.0, 2.0, 1.0), (2.0, 0.0, 1.0)]]


def as_rows(m) -> tuple:
    return tuple(tuple(float(v) for v in row) for row in np.asarray(m, float))


def matrix_examples(size: tuple[int, int]) -> list[tuple]:
    return [as_rows(m) for m in CHOSEN[size]]


def grow(m, n: int) -> tuple:
    """Extend a 2x2 matrix to n by n, leaving the extra directions alone."""
    out = np.eye(n)
    out[:2, :2] = m
    return as_rows(out)


def band(n: int, *diagonals) -> tuple:
    """A matrix built from (offset, value) diagonals."""
    return as_rows(sum(value * np.eye(n, k=offset) for offset, value in diagonals))


def dependent(n: int) -> tuple:
    """Singular: the last row is the sum of the others."""
    out = np.eye(n) + np.eye(n, k=1)
    out[-1] = out[:-1].sum(axis=0)
    return as_rows(out)


def describe(shape) -> str:
    return f"{shape[0]} by {shape[1]}"
