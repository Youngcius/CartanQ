"""Helpers for circuits: the matrix of a Qiskit circuit and conversions between Qiskit and TKET.

TKET's TK2 gate is our :class:`~cartanq.basics.CanonicalGate`, with the same parameters. The
conversions keep it as such, which a detour through OpenQASM would not do. They need the optional
package pytket: ``pip install 'cartanq[tket]'``.

Qiskit, pytket and :mod:`cartanq.basics` (which itself builds on ``cartanq.utils``) are imported inside
the functions, because ``import cartanq`` loads this module but not Qiskit.
"""

from __future__ import annotations

from math import pi
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import pytket
    from qiskit import QuantumCircuit

__all__ = ["qc2mat", "qiskit_to_tket", "tket_to_qiskit"]

# Gates with the same definition on both sides, up to a global phase that the conversions track:
# TKET name -> (Qiskit name, number of parameters). TKET's parameters are in units of π.
_SAME_GATES = {
    "X": ("x", 0),
    "Y": ("y", 0),
    "Z": ("z", 0),
    "H": ("h", 0),
    "S": ("s", 0),
    "Sdg": ("sdg", 0),
    "T": ("t", 0),
    "Tdg": ("tdg", 0),
    "SX": ("sx", 0),
    "SXdg": ("sxdg", 0),
    "Rx": ("rx", 1),
    "Ry": ("ry", 1),
    "Rz": ("rz", 1),
    "U3": ("u", 3),
    "CX": ("cx", 0),
    "CZ": ("cz", 0),
    "SWAP": ("swap", 0),
    "ISWAPMax": ("iswap", 0),
    "ZZPhase": ("rzz", 1),
    "CCX": ("ccx", 0),
}
_TO_TKET = {name: op_type for op_type, (name, _) in _SAME_GATES.items()}


def qc2mat(qc: QuantumCircuit) -> np.ndarray:
    """Return the matrix of a circuit in the convention of this package, global phase included.

    The first tensor factor is qubit 0 (big-endian), while ``Operator(qc)`` of Qiskit has it last.
    The circuit must not contain measurements or resets.
    """
    from qiskit.quantum_info import Operator

    return Operator(qc).reverse_qargs().to_matrix()


def qiskit_to_tket(qc: QuantumCircuit) -> pytket.Circuit:
    """Convert a Qiskit circuit; qubit ``i`` of ``qc.qubits`` becomes ``q[i]``.

    Canonical gates become TK2 gates. One- and two-qubit gates unknown to TKET are passed as
    matrices and larger ones are expanded by their definition.
    """
    from pytket import Circuit

    circuit = Circuit(qc.num_qubits, qc.num_clbits)
    _append_to_tket(circuit, qc, range(qc.num_qubits), range(qc.num_clbits))
    return circuit


def _append_to_tket(circuit, qc: QuantumCircuit, qubit_map, clbit_map) -> None:
    from pytket.circuit import OpType, Unitary1qBox, Unitary2qBox
    from qiskit.circuit import Barrier, Gate, Measure, Reset

    from ..basics.gates import CanonicalGate

    circuit.add_phase(float(qc.global_phase) / pi)
    for instruction in qc.data:
        op = instruction.operation
        qubits = [qubit_map[qc.find_bit(q).index] for q in instruction.qubits]
        clbits = [clbit_map[qc.find_bit(c).index] for c in instruction.clbits]
        if isinstance(op, Barrier):
            circuit.add_barrier(qubits)
        elif isinstance(op, Measure):
            circuit.Measure(*qubits, *clbits)
        elif isinstance(op, Reset):
            circuit.Reset(*qubits)
        elif not isinstance(op, Gate):
            raise ValueError(f"cannot convert instruction '{op.name}' to TKET")
        elif op.is_parameterized():
            raise ValueError(f"cannot convert gate '{op.name}' with unbound parameters to TKET")
        elif isinstance(op, CanonicalGate):
            circuit.TK2(*map(float, op.params), *qubits)
        elif op.name in _TO_TKET:
            parameters = [float(p) / pi for p in op.params]
            circuit.add_gate(getattr(OpType, _TO_TKET[op.name]), parameters, qubits)
        elif op.num_qubits == 1:
            circuit.add_unitary1qbox(Unitary1qBox(op.to_matrix()), *qubits)
        elif op.num_qubits == 2:  # TKET: the first tensor factor is the first qubit
            circuit.add_unitary2qbox(Unitary2qBox(op.to_matrix()), *qubits[::-1])
        elif op.definition is not None:
            _append_to_tket(circuit, op.definition, qubits, clbits)
        else:
            raise ValueError(f"cannot convert gate '{op.name}' to TKET")


def tket_to_qiskit(circuit: pytket.Circuit) -> QuantumCircuit:
    """Convert a TKET circuit; qubit ``i`` of ``circuit.qubits`` becomes qubit ``i``.

    TK2 gates become canonical gates and TK1 gates ``u`` gates. Other gates unknown to Qiskit are
    passed as matrices.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate

    from ..basics.gates import CanonicalGate, SQiSWGate

    circuit = circuit.copy()
    circuit.replace_implicit_wire_swaps()
    qubit_index = {q: i for i, q in enumerate(circuit.qubits)}
    clbit_index = {c: i for i, c in enumerate(circuit.bits)}
    qc = QuantumCircuit(circuit.n_qubits, circuit.n_bits)
    phase = float(circuit.phase)
    for command in circuit.get_commands():
        op, name = command.op, command.op.type.name
        qubits = [qubit_index[q] for q in command.qubits]
        if name == "Barrier":
            qc.barrier(qubits)
        elif name == "Measure":
            qc.measure(qubits[0], clbit_index[command.bits[0]])
        elif name == "Reset":
            qc.reset(qubits[0])
        elif command.bits:
            raise ValueError(f"cannot convert classically controlled operation {command}")
        elif name == "TK1":
            alpha, beta, gamma = map(float, op.params)
            qc.u(beta * pi, (alpha - 0.5) * pi, (gamma + 0.5) * pi, qubits[0])
            phase -= (alpha + gamma) / 2
        elif name == "TK2":
            qc.append(CanonicalGate(*map(float, op.params)), qubits)
        elif name == "ISWAP" and abs(float(op.params[0]) - 0.5) < 1e-12:
            qc.append(SQiSWGate(), qubits)
        elif name in _SAME_GATES:
            getattr(qc, _SAME_GATES[name][0])(*(float(p) * pi for p in op.params), *qubits)
        else:
            try:
                matrix = op.get_unitary()
            except RuntimeError as error:
                raise ValueError(f"cannot convert TKET operation {op}") from error
            qc.append(UnitaryGate(matrix), qubits[::-1])
    qc.global_phase = phase * pi
    return qc
