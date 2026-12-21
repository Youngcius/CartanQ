"""Synthesis of two-qubit unitaries with the discrete ZZ-phase gates RZZ(π/6), RZZ(π/4), RZZ(π/2)."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RZZGate
from qiskit.synthesis import XXDecomposer

from ...utils.weyl import _check_unitary
from ._layers import layered_circuit, refine, split_circuit

__all__ = ["two_qubit_unitary_to_zzphase_circuit"]


def _xx_from_rzz(angle: float) -> QuantumCircuit:
    circuit = QuantumCircuit(2)
    circuit.h([0, 1])
    circuit.append(RZZGate(angle), [0, 1])
    circuit.h([0, 1])
    return circuit


_decomposer = XXDecomposer(
    euler_basis="U",
    embodiments={angle: _xx_from_rzz(angle) for angle in (np.pi / 2, np.pi / 4, np.pi / 6)},
)


def two_qubit_unitary_to_zzphase_circuit(unitary: np.ndarray) -> QuantumCircuit:
    """Synthesize a two-qubit unitary into RZZ(π/6), RZZ(π/4), RZZ(π/2) and ``u`` gates.

    Qiskit's ``XXDecomposer`` chooses the cheapest sequence, the cost of a gate being proportional
    to its angle. Its single-qubit gates can be off by 1e-2 when two Weyl coordinates of the target
    almost coincide, so they are refined afterwards. Two targets whose average fidelity differs from
    1 by less than 1e-9 are the same to Qiskit: near the identity, CNOT, SWAP and other special
    gates (coordinates closer than about 1e-4), the circuit may be that of the special gate.

    Parameters
    ----------
    unitary:
        A 4x4 unitary matrix whose first tensor factor is qubit 0 of the circuit, so that
        ``Operator(circuit.reverse_bits())`` is ``unitary``, global phase included.
    """
    unitary = _check_unitary(unitary)
    layers, gates = split_circuit(_decomposer(unitary, approximate=False).reverse_bits())
    return layered_circuit(unitary, refine(unitary, layers, gates), gates)
