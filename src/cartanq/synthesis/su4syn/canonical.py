"""Synthesis of two-qubit unitaries with one canonical gate: the KAK decomposition as a circuit."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit

from ...basics.gates import CanonicalGate
from ...utils.weyl import canonical_decompose
from ._layers import layered_circuit, merge_local

__all__ = ["two_qubit_unitary_to_canonical_circuit"]


def two_qubit_unitary_to_canonical_circuit(
    unitary: np.ndarray, atol: float = 1e-12
) -> QuantumCircuit:
    """Synthesize a two-qubit unitary into one ``CanonicalGate`` (none if it is local) and ``u`` gates.

    Parameters
    ----------
    unitary:
        A 4x4 unitary matrix whose first tensor factor is qubit 0 of the circuit, so that
        ``Operator(circuit.reverse_bits())`` is ``unitary``, global phase included.
    atol:
        Weyl coordinates (in radians) up to this size count as a local gate.
    """
    target = canonical_decompose(unitary)
    if target.coordinates[0] <= atol:
        return layered_circuit(unitary, [merge_local(target)], [])
    layers = [(target.b1, target.b2), (target.a1, target.a2)]
    gate = CanonicalGate.from_weyl(*target.coordinates)
    return layered_circuit(unitary, layers, [(gate, (0, 1))])
