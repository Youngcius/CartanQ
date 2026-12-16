"""Synthesis of two-qubit unitaries into circuits over a given two-qubit gate.

All functions take a 4x4 matrix whose first tensor factor is qubit 0 of the returned circuit, i.e.
``cartanq.utils.qc2mat(circuit)`` reproduces the matrix including its global phase. Qiskit orders
the factors the other way round: for the matrix of a Qiskit gate use ``circuit.reverse_bits()``.

This subpackage imports Qiskit, so ``import cartanq`` does not load it.
"""

from .berkeley import two_qubit_unitary_to_b_circuit
from .canonical import two_qubit_unitary_to_canonical_circuit
from .cost import SynthesisCost
from .custom import two_qubit_unitary_to_custom_circuit
from .sqisw import two_qubit_unitary_to_sqisw_circuit
from .zzphase import two_qubit_unitary_to_zzphase_circuit

__all__ = [
    "SynthesisCost",
    "two_qubit_unitary_to_b_circuit",
    "two_qubit_unitary_to_canonical_circuit",
    "two_qubit_unitary_to_custom_circuit",
    "two_qubit_unitary_to_sqisw_circuit",
    "two_qubit_unitary_to_zzphase_circuit",
]
