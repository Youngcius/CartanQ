"""Synthesis of two-qubit unitaries with at most three CX gates.

"Optimal quantum circuits for general two-qubit gates", https://arxiv.org/abs/quant-ph/0308006.
A gate with Weyl coordinates ``(x, y, z)`` needs three CX gates, two if ``z = 0``, one if it is
equivalent to CX and none if it is local.

Qiskit's ``TwoQubitBasisDecomposer`` is not used: it first replaces a gate close to the identity,
to SWAP or to another special gate by that gate, which costs up to 2e-5 in the matrix.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, HGate, RXGate, RYGate, RZGate

from ...utils.weyl import canonical_decompose
from ._layers import Layer, dress, layered_circuit, merge_local

__all__ = ["two_qubit_unitary_to_cx_circuit"]

_H = HGate().to_matrix()


def _interleavers(x: float, y: float, z: float) -> list[Layer]:
    """Single-qubit gates between three CX gates that give the coordinates ``(x, y, z)``.

    The circuit of the paper has the control of the first and of the last CX on the other qubit.
    The Hadamard gates turn these two around.
    """
    return [
        (_H, RYGate(2 * y - np.pi / 2).to_matrix() @ _H),
        (_H @ RZGate(2 * z - np.pi / 2).to_matrix(), _H @ RYGate(np.pi / 2 - 2 * x).to_matrix()),
    ]


def two_qubit_unitary_to_cx_circuit(unitary: np.ndarray, atol: float = 1e-12) -> QuantumCircuit:
    """Synthesize a two-qubit unitary into CX and ``u`` gates, with as few CX gates as possible.

    The control of every CX gate is qubit 0.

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
    elif max(abs(x - np.pi / 4), y, abs(z)) <= atol:
        layers = dress(target, CXGate(), [])
    elif abs(z) <= atol:
        # CX (Rx(2x) ⊗ Rz(2y)) CX = exp(-i(x XX + y ZZ))
        layers = dress(target, CXGate(), [(RXGate(2 * x).to_matrix(), RZGate(2 * y).to_matrix())])
    else:
        layers = dress(target, CXGate(), _interleavers(x, y, z))
    return layered_circuit(unitary, layers, [(CXGate(), (0, 1))] * (len(layers) - 1))
