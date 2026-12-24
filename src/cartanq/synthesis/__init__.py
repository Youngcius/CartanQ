"""Synthesis of unitaries into circuits over given two-qubit gates.

* :func:`two_qubit_unitary_to_circuit` and :func:`three_qubit_unitary_to_circuit` take any set of
  two-qubit gates: the first finds the cheapest sequence with GULPS, the second fits a circuit
  numerically;
* the other functions construct the circuit of a two-qubit unitary for one family of gates.

The synthesis functions take a 4x4 or 8x8 matrix whose first tensor factor is qubit 0 of the
returned circuit, i.e. ``cartanq.utils.circuit_to_matrix(circuit)`` reproduces the matrix including its
global phase.
Qiskit orders the factors the other way round: for the matrix of a Qiskit gate use
``circuit.reverse_bits()``. :class:`SynthesisCost` gives the cost of a gate without the synthesis,
:func:`~cartanq.utils.circuit_cost` that of a whole circuit.

This subpackage imports Qiskit, so ``import cartanq`` does not load it.
"""

from .cost import SynthesisCost
from .su4syn import (
    two_qubit_unitary_to_b_circuit,
    two_qubit_unitary_to_canonical_circuit,
    two_qubit_unitary_to_circuit,
    two_qubit_unitary_to_cx_circuit,
    two_qubit_unitary_to_cz_circuit,
    two_qubit_unitary_to_sqisw_circuit,
    two_qubit_unitary_to_zzphase_circuit,
)
from .su8syn import three_qubit_unitary_to_circuit

__all__ = [
    "SynthesisCost",
    "three_qubit_unitary_to_circuit",
    "two_qubit_unitary_to_circuit",
    "two_qubit_unitary_to_b_circuit",
    "two_qubit_unitary_to_canonical_circuit",
    "two_qubit_unitary_to_cx_circuit",
    "two_qubit_unitary_to_cz_circuit",
    "two_qubit_unitary_to_sqisw_circuit",
    "two_qubit_unitary_to_zzphase_circuit",
]
