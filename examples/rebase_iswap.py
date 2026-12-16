"""Rebase CX · (H ⊗ H) · CX, which is locally equivalent to iSWAP, to every gate set, under XX coupling."""

from _rebase_common import compare_gate_sets
from qiskit import QuantumCircuit

import cartanq


def iswap_equiv_circuit() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.h(0)
    qc.h(1)
    qc.cx(0, 1)
    return qc


if __name__ == "__main__":
    compare_gate_sets(iswap_equiv_circuit(), cartanq.AshN(cartanq.xx_coupling(1.0)))
