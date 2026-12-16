"""Rebase a Haar-random two-qubit unitary to every gate set, under XX coupling."""

from _rebase_common import compare_gate_sets
from qiskit import QuantumCircuit
from qiskit.quantum_info import random_unitary

import cartanq


def random_su4_circuit(seed: int = 42) -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.unitary(random_unitary(4, seed=seed), [0, 1])
    return qc


if __name__ == "__main__":
    compare_gate_sets(random_su4_circuit(), cartanq.AshN(cartanq.xx_coupling(1.0)))
