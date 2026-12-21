"""Synthesis of two-qubit unitaries with at most two B gates.

"Minimum construction of two-qubit quantum operations", https://arxiv.org/abs/quant-ph/0312193.
Local gates need no B gate, gates equivalent to B need one and all others two.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate, RZGate

from ...basics.gates import BGate
from ...utils.weyl import canonical_decompose
from ._layers import Layer, dress, layered_circuit, merge_local

__all__ = ["two_qubit_unitary_to_b_circuit"]


def _interleaver(x: float, y: float, z: float) -> Layer:
    """Single-qubit gates between two B gates that give the coordinates ``(x, y, z)``.

    With ``r = (sin y cos z)²`` the paper has ``sin²b2 = cos 2y cos 2z / (1 - 2r)`` and
    ``cos b3 = 1 - 4r``. Both angles are written as arctangents, which keep full precision where
    arcsin and arccos do not (z = 0, y = 0 and y = π/4), using
    ``1 - 2r = sin²z + cos²z cos 2y`` and ``1 - 2r - cos 2y cos 2z = 2 sin²z cos²y``.
    """
    cos_2y, cos_2z = max(0.0, np.cos(2 * y)), max(0.0, np.cos(2 * z))
    b2 = np.arctan2(np.sqrt(cos_2y * cos_2z), np.sqrt(2) * abs(np.sin(z)) * np.cos(y))
    b3 = 2 * np.arctan2(
        np.sqrt(2) * np.sin(y) * np.cos(z),
        np.sqrt(np.sin(z) ** 2 + np.cos(z) ** 2 * cos_2y),
    )
    rz = RZGate(-b2).to_matrix()
    return (
        RYGate(2 * x if z > 0 else -2 * x).to_matrix(),
        rz @ RYGate(-b3).to_matrix() @ rz,
    )


def two_qubit_unitary_to_b_circuit(unitary: np.ndarray, atol: float = 1e-12) -> QuantumCircuit:
    """Synthesize a two-qubit unitary into B and ``u`` gates, with as few B gates as possible.

    Parameters
    ----------
    unitary:
        A 4x4 unitary matrix whose first tensor factor is qubit 0 of the circuit, so that
        ``Operator(circuit.reverse_bits())`` is ``unitary``, global phase included.
    atol:
        Tolerance on the Weyl coordinates (in radians) when counting the gates needed.
    """
    target = canonical_decompose(unitary)
    x, y, z = target.coordinates
    if x <= atol:
        layers = [merge_local(target)]
    elif max(abs(x - np.pi / 4), abs(y - np.pi / 8), abs(z)) <= atol:
        layers = dress(target, BGate(), [])
    else:
        layers = dress(target, BGate(), [_interleaver(x, y, z)])
    return layered_circuit(unitary, layers, [(BGate(), (0, 1))] * (len(layers) - 1))
