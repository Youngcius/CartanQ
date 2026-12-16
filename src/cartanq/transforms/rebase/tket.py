"""Rebase and optimization through TKET, and the circuit conversions it needs.

TKET's TK2 gate is our :class:`~cartanq.basics.CanonicalGate`, with the same parameters. The
conversions keep it as such, which a detour through OpenQASM would not do. This module needs the
optional package pytket, which is only imported when a function is called.
"""

from __future__ import annotations

from math import pi
from typing import TYPE_CHECKING, TypeVar

from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, Gate, Measure, Reset
from qiskit.circuit.library import UnitaryGate

from ...basics.gates import CanonicalGate, SQiSWGate

if TYPE_CHECKING:
    import pytket

__all__ = ["logical_optimize", "qiskit_to_tket", "rebase_to_tk2", "tket_to_qiskit"]

Circuit = TypeVar("Circuit", "pytket.Circuit", QuantumCircuit)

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


def _import_pytket():
    try:
        import pytket
        import pytket.passes
    except ImportError as error:
        raise ImportError("this function needs TKET: pip install 'cartanq[tket]'") from error
    return pytket


def qiskit_to_tket(qc: QuantumCircuit) -> pytket.Circuit:
    """Convert a Qiskit circuit; qubit ``i`` of ``qc.qubits`` becomes ``q[i]``.

    Canonical gates become TK2 gates. One- and two-qubit gates unknown to TKET are passed as
    matrices and larger ones are expanded by their definition.
    """
    pytket = _import_pytket()
    circuit = pytket.Circuit(qc.num_qubits, qc.num_clbits)
    _append_to_tket(circuit, qc, range(qc.num_qubits), range(qc.num_clbits))
    return circuit


def _append_to_tket(circuit, qc: QuantumCircuit, qubit_map, clbit_map) -> None:
    pytket = _import_pytket()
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
            op_type = getattr(pytket.OpType, _TO_TKET[op.name])
            circuit.add_gate(op_type, parameters, qubits)
        elif op.num_qubits == 1:
            circuit.add_unitary1qbox(pytket.circuit.Unitary1qBox(op.to_matrix()), *qubits)
        elif op.num_qubits == 2:  # TKET: the first tensor factor is the first qubit
            circuit.add_unitary2qbox(pytket.circuit.Unitary2qBox(op.to_matrix()), *qubits[::-1])
        elif op.definition is not None:
            _append_to_tket(circuit, op.definition, qubits, clbits)
        else:
            raise ValueError(f"cannot convert gate '{op.name}' to TKET")


def tket_to_qiskit(circuit: pytket.Circuit) -> QuantumCircuit:
    """Convert a TKET circuit; qubit ``i`` of ``circuit.qubits`` becomes qubit ``i``.

    TK2 gates become canonical gates and TK1 gates ``u`` gates. Other gates unknown to Qiskit are
    passed as matrices.
    """
    pytket = _import_pytket()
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


def _through_tket(circuit: Circuit, transform) -> Circuit:
    """Apply an in-place TKET transformation to a copy of a circuit of either package."""
    pytket = _import_pytket()
    if isinstance(circuit, QuantumCircuit):
        converted = qiskit_to_tket(circuit)
        transform(pytket, converted)
        return tket_to_qiskit(converted)
    if isinstance(circuit, pytket.Circuit):
        circuit = circuit.copy()
        transform(pytket, circuit)
        return circuit
    raise TypeError(f"expected a Qiskit or TKET circuit, got {type(circuit).__name__}")


def logical_optimize(circuit: Circuit) -> Circuit:
    """Optimize a circuit with TKET; the result has CX and ``u`` (TK1) gates.

    Takes and returns a circuit of either Qiskit or TKET.
    """

    def transform(pytket, circ):
        pytket.passes.DecomposeBoxes().apply(circ)
        pytket.passes.FullPeepholeOptimise(allow_swaps=False).apply(circ)

    return _through_tket(circuit, transform)


def rebase_to_tk2(circuit: Circuit, optimize: bool = True) -> Circuit:
    """Rebase a circuit to canonical (TK2) and ``u`` (TK1) gates with TKET.

    Takes and returns a circuit of either Qiskit or TKET. Without ``optimize`` successive TK2 gates
    on the same pair of qubits may remain. Clifford circuits keep Clifford single-qubit gates,
    which :func:`~cartanq.transforms.rebase.synthesize_clifford_circuit` relies on.
    """

    def transform(pytket, circ):
        pytket.passes.DecomposeBoxes().apply(circ)
        if optimize:
            pytket.passes.FullPeepholeOptimise(
                allow_swaps=False, target_2qb_gate=pytket.OpType.TK2
            ).apply(circ)
        pytket.passes.SynthesiseTK().apply(circ)

    return _through_tket(circuit, transform)
