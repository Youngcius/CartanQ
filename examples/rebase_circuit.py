"""Rebase a circuit from an OpenQASM 2 file to every gate set, under XY coupling.

    python examples/rebase_circuit.py [file.qasm]

Without an argument it takes ``circuits/qec9xz_n17.qasm``, a 17-qubit error-correction circuit.
"""

import sys
from pathlib import Path

from _rebase_common import compare_gate_sets
from qiskit import QuantumCircuit

import cartanq

DEFAULT_QASM = Path(__file__).with_name("circuits") / "qec9xz_n17.qasm"

if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_QASM
    compare_gate_sets(QuantumCircuit.from_qasm_file(str(path)), cartanq.AshN(cartanq.xy_coupling(1.0)))
