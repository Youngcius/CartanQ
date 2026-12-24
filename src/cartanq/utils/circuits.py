"""Helpers for circuits: the matrix and the cost of a Qiskit circuit, and conversions between Qiskit
and TKET.

TKET's TK2 gate is our :class:`~cartanq.gates.CanonicalGate`, with the same parameters. The
conversions keep it as such, which a detour through OpenQASM would not do. They need the optional
package pytket: ``pip install 'cartanq[tket]'``.

Qiskit, pytket and the subpackages that build on ``cartanq.utils`` are imported inside the functions,
because ``import cartanq`` loads this module but not Qiskit.
"""

from __future__ import annotations

from collections.abc import Callable
from math import pi
from typing import TYPE_CHECKING

import numpy as np

from ..linalg import weyl_coordinates

if TYPE_CHECKING:
    import pytket
    from qiskit import QuantumCircuit
    from qiskit.circuit import Gate

__all__ = ["circuit_cost", "circuit_to_matrix", "qiskit_to_tket", "tket_to_qiskit"]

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


def circuit_to_matrix(circuit: QuantumCircuit | Gate) -> np.ndarray:
    """Return the matrix of a circuit or gate in the convention of this package, global phase included.

    The first tensor factor is qubit 0 (big-endian), while ``Operator(circuit)`` of Qiskit has it last.
    The circuit must not contain measurements or resets.
    """
    from qiskit.quantum_info import Operator

    return Operator(circuit).reverse_qargs().to_matrix()


def circuit_cost(circuit: QuantumCircuit, cost: Callable, absorb_swaps: bool = False) -> tuple[float, float]:
    """Summed cost of the two-qubit gates of a circuit, and the longest path through them.

    Single-qubit gates are free, and so are operations that are not gates, e.g. measurements and
    barriers. Gates on three or more qubits have no cost and raise ``ValueError``: unroll them
    before, as the functions of :mod:`~cartanq.transforms.rebase` do.

    Parameters
    ----------
    cost:
        Cost of two-qubit gates as a function of an array of Weyl coordinates in radians, e.g. a
        :class:`~cartanq.synthesis.SynthesisCost` or :meth:`cartanq.AshN.duration`.
    absorb_swaps:
        Whether the circuit counts as :func:`~cartanq.transforms.mapping.absorb_swaps` leaves it:
        with its SWAPs merged into other gates on the same pair, also past gates that commute. By
        default every gate counts as it is, and a SWAP as a gate of its own.

    Examples
    --------
    >>> from qiskit import QuantumCircuit
    >>> from qiskit.circuit.library import CXGate
    >>> from cartanq.synthesis import SynthesisCost
    >>> circuit = QuantumCircuit(3)
    >>> _ = circuit.cx(0, 1), circuit.cx(0, 2), circuit.swap(0, 1)
    >>> cost = SynthesisCost([CXGate()], [1.0])
    >>> circuit_cost(circuit, cost)
    (5.0, 5.0)
    >>> circuit_cost(circuit, cost, absorb_swaps=True)
    (3.0, 3.0)
    """
    from qiskit.circuit import Gate
    from qiskit.quantum_info import Operator

    gates = [i for i in circuit.data if isinstance(i.operation, Gate) and len(i.qubits) > 1]
    for gate in gates:
        if len(gate.qubits) > 2:
            raise ValueError(f"gate '{gate.operation.name}' acts on {len(gate.qubits)} qubits: unroll it first")
    if absorb_swaps:
        from ..transforms.optimize import commuting

        circuit = commuting.absorb_swaps(circuit)
        gates = [i for i in circuit.data if isinstance(i.operation, Gate) and len(i.qubits) == 2]
    if not gates:
        return 0.0, 0.0
    matrices = np.array([Operator(gate.operation).data for gate in gates])
    costs = np.asarray(cost(weyl_coordinates(matrices)), dtype=float)
    free = np.zeros(circuit.num_qubits)  # when each qubit has passed all its gates so far
    for gate, step in zip(gates, costs, strict=True):
        qubits = [circuit.find_bit(qubit).index for qubit in gate.qubits]
        free[qubits] = free[qubits].max() + step
    return float(costs.sum()), float(free.max())


def qiskit_to_tket(circuit: QuantumCircuit) -> pytket.Circuit:
    """Convert a Qiskit circuit; qubit ``i`` of ``circuit.qubits`` becomes ``q[i]``.

    Canonical gates become TK2 gates. One- and two-qubit gates unknown to TKET are passed as
    matrices and larger ones are expanded by their definition.
    """
    from pytket import Circuit

    tket_circuit = Circuit(circuit.num_qubits, circuit.num_clbits)
    _append_to_tket(tket_circuit, circuit, range(circuit.num_qubits), range(circuit.num_clbits))
    return tket_circuit


def _append_to_tket(tket_circuit, circuit: QuantumCircuit, qubit_map, clbit_map) -> None:
    """Append ``circuit`` to ``tket_circuit``, on the qubits and bits that the maps give for its own."""
    from pytket.circuit import OpType, Unitary1qBox, Unitary2qBox
    from qiskit.circuit import Barrier, Gate, Measure, Reset

    from ..gates import CanonicalGate

    tket_circuit.add_phase(float(circuit.global_phase) / pi)
    for instruction in circuit.data:
        op = instruction.operation
        qubits = [qubit_map[circuit.find_bit(q).index] for q in instruction.qubits]
        clbits = [clbit_map[circuit.find_bit(c).index] for c in instruction.clbits]
        if isinstance(op, Barrier):
            tket_circuit.add_barrier(qubits)
        elif isinstance(op, Measure):
            tket_circuit.Measure(*qubits, *clbits)
        elif isinstance(op, Reset):
            tket_circuit.Reset(*qubits)
        elif not isinstance(op, Gate):
            raise ValueError(f"cannot convert instruction '{op.name}' to TKET")
        elif op.is_parameterized():
            raise ValueError(f"cannot convert gate '{op.name}' with unbound parameters to TKET")
        elif isinstance(op, CanonicalGate):
            tket_circuit.TK2(*map(float, op.params), *qubits)
        elif op.name in _TO_TKET:
            parameters = [float(p) / pi for p in op.params]
            tket_circuit.add_gate(getattr(OpType, _TO_TKET[op.name]), parameters, qubits)
        elif op.num_qubits == 1:
            tket_circuit.add_unitary1qbox(Unitary1qBox(op.to_matrix()), *qubits)
        elif op.num_qubits == 2:  # TKET: the first tensor factor is the first qubit
            tket_circuit.add_unitary2qbox(Unitary2qBox(op.to_matrix()), *qubits[::-1])
        elif op.definition is not None:
            _append_to_tket(tket_circuit, op.definition, qubits, clbits)
        else:
            raise ValueError(f"cannot convert gate '{op.name}' to TKET")


def tket_to_qiskit(circuit: pytket.Circuit) -> QuantumCircuit:
    """Convert a TKET circuit; qubit ``i`` of ``circuit.qubits`` becomes qubit ``i``.

    TK2 gates become canonical gates and TK1 gates ``u`` gates. Other gates unknown to Qiskit are
    passed as matrices.
    """
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import UnitaryGate

    from ..gates import CanonicalGate, SQiSWGate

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
