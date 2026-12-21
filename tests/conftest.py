"""Shared helpers for the test-suite."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

PI = np.pi

#: Canonical coupling coefficients (a, b, c) covering generic and degenerate cases.
COUPLINGS = {
    "XY": (0.5, 0.5, 0.0),
    "XX": (1.0, 0.0, 0.0),
    "Heisenberg": (1.0, 1.0, 1.0),
    "anti-Heisenberg": (1.0, 1.0, -1.0),
    "XXZ": (1.0, 1.0, 0.5),
    "b=c": (1.0, 0.5, 0.5),
    "b=-c": (1.0, 0.5, -0.5),
    "generic+": (1.0, 0.6, 0.25),
    "generic-": (0.9, 0.5, -0.3),
    "near-isotropic": (1.0, 0.999, 0.998),
    "near-XX": (1.0, 1e-3, 1e-4),
}


def weyl_lattice(n: int) -> list[tuple[float, float, float]]:
    """All points of the Weyl chamber on the grid of spacing π/(4n), walls included."""
    points = []
    for i, j, k in itertools.product(range(n + 1), range(n + 1), range(-n, n + 1)):
        if i >= j >= abs(k) and not (i == n and k < 0):
            points.append((i * PI / (4 * n), j * PI / (4 * n), k * PI / (4 * n)))
    return points


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(20251106)


def round_off(matrix: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The matrix as another platform or library version may compute it.

    Every entry is off by a few units in the last place and the zeros are no longer exact. What
    the package returns for a gate must not depend on that.
    """
    noise = rng.normal(size=(3, *matrix.shape))
    return matrix * (1 + 4e-16 * noise[0]) + 1e-16 * (noise[1] + 1j * noise[2])
