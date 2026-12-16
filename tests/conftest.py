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


@pytest.fixture(autouse=True)
def _seed_numpy_global_state() -> None:
    """Make ``cirq.testing.random_unitary`` and ``random_special_unitary`` reproducible.

    Called without ``random_state`` they draw from NumPy's global legacy generator, which is
    reseeded here before every test, so that no test depends on the order of the others.
    """
    np.random.seed(20251106)
