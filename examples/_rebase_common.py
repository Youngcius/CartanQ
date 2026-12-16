"""Shared by the ``rebase_*.py`` examples: one circuit in every gate set, and how long each takes.

Each two-qubit gate is assumed to run as a time-optimal AshN pulse (:meth:`cartanq.AshN.duration`)
and single-qubit gates as instantaneous. Durations are in units of π/g, with g the strength of the
coupling. Needs pytket (for TK2) and prettytable: ``pip install -e ".[examples]"``.
"""

from __future__ import annotations

import numpy as np
from prettytable import PrettyTable
from qiskit import QuantumCircuit
from qiskit.circuit import Gate

import cartanq
from cartanq.transforms.rebase import (
    rebase_to_b,
    rebase_to_canonical,
    rebase_to_sqisw,
    rebase_to_tk2,
    rebase_to_zzphase,
)
from cartanq.utils import equal_up_to_global_phase, qc2mat

REBASES = {
    "Canonical": rebase_to_canonical,
    "TK2 (TKET)": rebase_to_tk2,
    "√iSWAP": rebase_to_sqisw,
    "B": rebase_to_b,
    "ZZPhase": rebase_to_zzphase,
}
#: Up to this many qubits the rebased circuits are checked against the original, matrix by matrix.
MAX_QUBITS_TO_VERIFY = 10


def rule(title: str, width: int = 100) -> None:
    print(f"\n── {title} " + "─" * max(0, width - len(title) - 4))


def two_qubit_gates(circuit: QuantumCircuit) -> list[tuple[Gate, list[int]]]:
    return [
        (instruction.operation, [circuit.find_bit(q).index for q in instruction.qubits])
        for instruction in circuit.data
        if isinstance(instruction.operation, Gate) and len(instruction.qubits) == 2
    ]


def durations(circuit: QuantumCircuit, scheme: cartanq.AshN) -> tuple[float, float]:
    """Sum of the two-qubit gate durations and the longest path through them, in units of π/g."""
    ready = np.zeros(circuit.num_qubits)
    total = 0.0
    for gate, qubits in two_qubit_gates(circuit):
        time = float(scheme.duration(gate.to_matrix()))
        ready[qubits] = ready[qubits].max() + time
        total += time
    return total / np.pi, ready.max() / np.pi


def compare_gate_sets(circuit: QuantumCircuit, scheme: cartanq.AshN, draw: bool = True) -> None:
    """Rebase ``circuit`` to every gate set, then print the circuits and a summary table."""
    circuits = {"Original": circuit} | {name: rebase(circuit) for name, rebase in REBASES.items()}
    verify = circuit.num_qubits <= MAX_QUBITS_TO_VERIFY
    target = qc2mat(circuit) if verify else None

    a, b, c = scheme.coefficients
    table = PrettyTable(["gate set", "2q gates", "total (π/g)", "critical path (π/g)", "same unitary"])
    table.title = f"Pulse-level duration under the coupling {a:g} XX + {b:g} YY + {c:g} ZZ"
    table.align = "r"
    table.align["gate set"] = "l"
    table.float_format = ".3"
    for name, result in circuits.items():
        if draw:
            rule(f"{name} circuit")
            print(result)
        total, path = durations(result, scheme)
        same = "-" if not verify else "yes" if equal_up_to_global_phase(qc2mat(result), target, atol=1e-8) else "NO"
        table.add_row([name, len(two_qubit_gates(result)), total, path, same])

    print()
    print(table)
    if not verify:
        print(f"(unitaries not compared: more than {MAX_QUBITS_TO_VERIFY} qubits)")
