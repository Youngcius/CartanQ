"""Reference data of the tests: common two-qubit gates and their Weyl coordinates.

The coordinates follow Fig. 6(a) of arXiv:2511.06746 and use the convention
``Can(x, y, z) = exp(-i (x XX + y YY + z ZZ))``.
"""

from __future__ import annotations

import numpy as np

from cartanq.utils.linalg import SWAP, canonical_unitary

__all__ = [
    "B",
    "CNOT",
    "CV",
    "CZ",
    "ECP",
    "ISWAP",
    "QFT2",
    "QTSW",
    "SQISW",
    "SQSW",
    "SWAP",
    "WEYL_COORDINATES",
    "fractional_gate",
]

_PI = np.pi

#: Weyl coordinates of well-known two-qubit gates.
WEYL_COORDINATES: dict[str, tuple[float, float, float]] = {
    "CNOT": (_PI / 4, 0.0, 0.0),
    "CZ": (_PI / 4, 0.0, 0.0),
    "CV": (_PI / 8, 0.0, 0.0),
    "iSWAP": (_PI / 4, _PI / 4, 0.0),
    "SQiSW": (_PI / 8, _PI / 8, 0.0),
    "SWAP": (_PI / 4, _PI / 4, _PI / 4),
    "SQSW": (_PI / 8, _PI / 8, _PI / 8),
    "QTSW": (_PI / 16, _PI / 16, _PI / 16),
    "B": (_PI / 4, _PI / 8, 0.0),
    "ECP": (_PI / 4, _PI / 8, _PI / 8),
    "QFT": (_PI / 4, _PI / 4, _PI / 8),
}

CNOT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
)
CZ = np.diag([1, 1, 1, -1]).astype(complex)
#: Controlled-sqrt(X).
CV = np.array(
    [
        [1, 0, 0, 0],
        [0, 1, 0, 0],
        [0, 0, (1 + 1j) / 2, (1 - 1j) / 2],
        [0, 0, (1 - 1j) / 2, (1 + 1j) / 2],
    ],
    dtype=complex,
)
ISWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1j, 0], [0, 1j, 0, 0], [0, 0, 0, 1]], dtype=complex
)
#: Square root of iSWAP.
SQISW = np.array(
    [
        [1, 0, 0, 0],
        [0, 1 / np.sqrt(2), 1j / np.sqrt(2), 0],
        [0, 1j / np.sqrt(2), 1 / np.sqrt(2), 0],
        [0, 0, 0, 1],
    ],
    dtype=complex,
)
#: Square root of SWAP.
SQSW = np.array(
    [
        [1, 0, 0, 0],
        [0, (1 + 1j) / 2, (1 - 1j) / 2, 0],
        [0, (1 - 1j) / 2, (1 + 1j) / 2, 0],
        [0, 0, 0, 1],
    ],
    dtype=complex,
)
#: Fourth root of SWAP.
QTSW = np.array(
    [
        [1, 0, 0, 0],
        [0, (1 + np.exp(1j * _PI / 4)) / 2, (1 - np.exp(1j * _PI / 4)) / 2, 0],
        [0, (1 - np.exp(1j * _PI / 4)) / 2, (1 + np.exp(1j * _PI / 4)) / 2, 0],
        [0, 0, 0, 1],
    ],
    dtype=complex,
)
#: The B gate, from which any two-qubit gate can be built with two uses.
B = canonical_unitary(*WEYL_COORDINATES["B"])
#: The ECP gate.
ECP = canonical_unitary(*WEYL_COORDINATES["ECP"])
#: Two-qubit quantum Fourier transform.
QFT2 = np.array(
    [[1, 1, 1, 1], [1, 1j, -1, -1j], [1, -1, 1, -1], [1, -1j, -1, 1j]], dtype=complex
) / 2


def fractional_gate(name: str, s: float) -> np.ndarray:
    """A fractional power of a named gate, ``Can(s x, s y, s z)``.

    For instance ``fractional_gate("CNOT", 0.5)`` is locally equivalent to CV
    and ``fractional_gate("SWAP", 0.5)`` to the square root of SWAP.
    """
    x, y, z = WEYL_COORDINATES[name]
    return canonical_unitary(s * x, s * y, s * z)
