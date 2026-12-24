"""Synthesis of unitaries into circuits over given two-qubit gates.

* :func:`synthesize_2q` and :func:`synthesize_3q` take any set of two-qubit gates: the first finds
  the cheapest sequence with GULPS, the second fits a circuit numerically;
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
    synthesize_2q,
    synthesize_2q_to_b,
    synthesize_2q_to_canonical,
    synthesize_2q_to_cx,
    synthesize_2q_to_cz,
    synthesize_2q_to_sqisw,
    synthesize_2q_to_zzphase,
)
from .su8syn import synthesize_3q

__all__ = [
    "SynthesisCost",
    "synthesize_2q",
    "synthesize_2q_to_b",
    "synthesize_2q_to_canonical",
    "synthesize_2q_to_cx",
    "synthesize_2q_to_cz",
    "synthesize_2q_to_sqisw",
    "synthesize_2q_to_zzphase",
    "synthesize_3q",
]
