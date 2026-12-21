"""Rebase a Qiskit circuit to another two-qubit gate and ``u`` gates.

Every function consolidates the circuit into two-qubit blocks and synthesizes the blocks with
:mod:`cartanq.synthesis`. Gates on three or more qubits are unrolled first. Measurements, barriers
and resets stay where they are. The global phase is preserved.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import CXGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager, Target, TransformationPass, passes
from qiskit.transpiler.exceptions import TranspilerError

from ...basics.gates import BGate, CanonicalGate, SQiSWGate
from ...synthesis import (
    two_qubit_unitary_to_b_circuit,
    two_qubit_unitary_to_canonical_circuit,
    two_qubit_unitary_to_circuit,
    two_qubit_unitary_to_cx_circuit,
    two_qubit_unitary_to_sqisw_circuit,
    two_qubit_unitary_to_zzphase_circuit,
)
from ...synthesis.cost import _target_gates
from ...synthesis.su4syn.generic import _named
from ...utils.linalg import SWAP
from ...utils.weyl import canonical_decompose, canonicalize_coordinates

__all__ = [
    "BSynthesis",
    "CXSynthesis",
    "CanonicalSynthesis",
    "SQiSWSynthesis",
    "TargetSynthesis",
    "TwoQubitSynthesis",
    "ZZPhaseSynthesis",
    "normalize_canonical",
    "rebase_to_b",
    "rebase_to_canonical",
    "rebase_to_custom",
    "rebase_to_cx",
    "rebase_to_sqisw",
    "rebase_to_target",
    "rebase_to_zzphase",
]

#: Gates with a synthesis of their own. Every other set of gates goes through GULPS.
_OWN_SYNTHESIS = (
    (CXGate(), two_qubit_unitary_to_cx_circuit),
    (SQiSWGate(), two_qubit_unitary_to_sqisw_circuit),
    (BGate(), two_qubit_unitary_to_b_circuit),
)


class _SynthesisPass(TransformationPass):
    """Replace every two-qubit gate by the circuit that :meth:`synthesize` returns for its matrix."""

    def synthesize(self, unitary: np.ndarray) -> QuantumCircuit:
        raise NotImplementedError

    def is_native(self, gate: Gate) -> bool:
        """Whether a gate can stay as it is."""
        return False

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        for node in dag.op_nodes(Gate):
            if node.num_qubits != 2 or self.is_native(node.op):
                continue
            if node.op.is_parameterized():
                raise ValueError(f"cannot rebase gate '{node.op.name}' with unbound parameters")
            circuit = circuit_to_dag(self.synthesize(Operator(node.op).data))
            # The first tensor factor is qubit 0 of the synthesized circuit but, in Qiskit's
            # matrices, the second qubit of a gate.
            dag.substitute_node_with_dag(node, circuit, circuit.qubits[::-1])
        return dag


class CanonicalSynthesis(_SynthesisPass):
    """Replace two-qubit gates by canonical gates with coordinates in the Weyl chamber."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_canonical_circuit(unitary)

    def is_native(self, gate):
        if not isinstance(gate, CanonicalGate) or gate.is_parameterized():
            return False
        radians = np.pi / 2 * np.array(gate.params, dtype=float)
        return np.allclose(canonicalize_coordinates(radians), radians, rtol=0, atol=1e-9)


class CXSynthesis(_SynthesisPass):
    """Replace two-qubit gates by CX gates."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_cx_circuit(unitary)


class SQiSWSynthesis(_SynthesisPass):
    """Replace two-qubit gates by √iSWAP gates."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_sqisw_circuit(unitary)


class BSynthesis(_SynthesisPass):
    """Replace two-qubit gates by B gates."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_b_circuit(unitary)


class ZZPhaseSynthesis(_SynthesisPass):
    """Replace two-qubit gates by RZZ(π/6), RZZ(π/4) and RZZ(π/2) gates."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_zzphase_circuit(unitary)


class TwoQubitSynthesis(_SynthesisPass):
    """Replace two-qubit gates by the gates of ``gate_set`` (needs the optional package gulps)."""

    def __init__(self, gate_set: list[Gate], costs: list[float], names: list[str] | None = None):
        super().__init__()
        self.gate_set = gate_set
        self.costs = costs
        self.names = names

    def synthesize(self, unitary):
        return two_qubit_unitary_to_circuit(unitary, self.gate_set, self.costs, self.names)


class TargetSynthesis(TransformationPass):
    """Replace two-qubit gates by the gates that a Qiskit ``Target`` has on their qubits.

    The transformation behind :func:`rebase_to_target`. The single-qubit gates that it adds are
    ``u`` and ``unitary`` gates.
    """

    def __init__(self, target: Target):
        super().__init__()
        self.target = target
        #: Per pair of qubits: the synthesis function, and what renames its two-qubit gates.
        self._pairs: dict[tuple[int, int], tuple[Callable, Callable | None]] = {}
        #: Per pair of qubits in the order of a gate: the names of the operations of the target.
        self._names: dict[tuple[int, int], set[str]] = {}

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        for node in dag.op_nodes(Gate):
            if node.num_qubits != 2:
                continue
            if node.op.is_parameterized():
                raise ValueError(f"cannot rebase gate '{node.op.name}' with unbound parameters")
            # As in _SynthesisPass: qubit 0 of the synthesized circuit is the gate's second qubit.
            qubits = tuple(dag.find_bit(qubit).index for qubit in node.qargs)[::-1]
            synthesize, rename = self._synthesis(qubits)
            circuit = self._as_in_target(synthesize(Operator(node.op).data), qubits, rename)
            block = circuit_to_dag(circuit)
            dag.substitute_node_with_dag(node, block, block.qubits[::-1])
        return dag

    def _synthesis(self, qubits: tuple[int, int]) -> tuple[Callable, Callable | None]:
        """How to synthesize a gate on a pair of qubits, and how to rename its two-qubit gates."""
        pair = (min(qubits), max(qubits))
        if pair in self._pairs:
            return self._pairs[pair]
        gates = _target_gates(self.target, pair)
        if gates:
            natives = [self.target.operation_from_name(name) for name, _ in gates]
            natives = [
                gate if gate.name == name else _named(gate, name)
                for gate, (name, _) in zip(natives, gates, strict=True)
            ]
            costs = [cost for _, cost in gates]
            found = partial(two_qubit_unitary_to_circuit, gate_set=natives, costs=costs), None
            if len(natives) == 1:
                matrix = Operator(natives[0]).data
                for gate, synthesize in _OWN_SYNTHESIS:
                    if np.allclose(matrix, Operator(gate).data, rtol=0, atol=1e-12):
                        found = synthesize, lambda _: natives[0]
        elif (name := _canonical_name(self.target, pair)) is not None:
            found = two_qubit_unitary_to_canonical_circuit, partial(_renamed, name=name)
        else:
            raise TranspilerError(
                f"the target has neither a two-qubit gate without free parameters nor a canonical "
                f"gate on qubits {pair}; a circuit has to be mapped first, see map_to_target"
            )
        self._pairs[pair] = found
        return found

    def _has(self, name: str, qubits: tuple[int, int]) -> bool:
        """Whether the target has an operation on two qubits in this order."""
        if qubits not in self._names:
            target = self.target
            known = target.qargs is None or qubits in target.qargs
            self._names[qubits] = set(target.operation_names_for_qargs(qubits)) if known else set()
        return name in self._names[qubits]

    def _as_in_target(
        self, circuit: QuantumCircuit, qubits: tuple[int, int], rename: Callable | None
    ) -> QuantumCircuit:
        """A synthesized circuit with its two-qubit gates named and directed as in the target.

        ``qubits`` are the qubits of the device that the two qubits of the circuit stand for.
        """
        result = QuantumCircuit(2, global_phase=circuit.global_phase)
        for instruction in circuit.data:
            gate = instruction.operation
            where = [circuit.find_bit(qubit).index for qubit in instruction.qubits]
            if len(where) == 2:
                if rename is not None:
                    gate = rename(gate)
                if not self._has(gate.name, (qubits[where[0]], qubits[where[1]])):
                    _append_exchanged(result, gate, where)
                    continue
            result.append(gate, where)
        return result


def _canonical_name(target: Target, qubits: tuple[int, int]) -> str | None:
    """Name of a canonical gate with three free parameters that the target has on two qubits."""
    for pair in (qubits, qubits[::-1]):
        if target.qargs is not None and pair not in target.qargs:
            continue
        for name in target.operation_names_for_qargs(pair):
            gate = target.operation_from_name(name)
            if isinstance(gate, CanonicalGate) and len(set(gate.params)) == 3:
                if all(isinstance(parameter, Parameter) for parameter in gate.params):
                    return name
    return None


def _renamed(gate: Gate, name: str) -> Gate:
    """A canonical gate under the name that the target has for it; it keeps its parameters."""
    if gate.name != name:
        gate = gate.copy()
        gate.name = name
    return gate


def _append_exchanged(circuit: QuantumCircuit, gate: Gate, qubits: list[int]) -> None:
    """Append what ``gate`` does on ``qubits`` with the gate on these qubits in the other order.

    This changes a gate like CX. With ``gate = (a1 ⊗ a2) Can (b1 ⊗ b2)`` the exchanged one is
    ``(a2 ⊗ a1) Can (b2 ⊗ b1)``, and single-qubit gates on both sides turn it into ``gate`` again.
    """
    matrix = Operator(gate).data  # Qiskit: the first tensor factor is the second qubit
    if np.allclose(SWAP @ matrix @ SWAP, matrix, rtol=0, atol=1e-12):
        circuit.append(gate, qubits[::-1])
        return
    kak = canonical_decompose(matrix)
    second, first = qubits
    circuit.unitary(kak.b2.conj().T @ kak.b1, first)
    circuit.unitary(kak.b1.conj().T @ kak.b2, second)
    circuit.append(gate, qubits[::-1])
    circuit.unitary(kak.a1 @ kak.a2.conj().T, first)
    circuit.unitary(kak.a2 @ kak.a1.conj().T, second)


def _run_passes(qc: QuantumCircuit, *tasks) -> QuantumCircuit:
    """Run passes that leave the qubits in place, and keep the layout of a routed circuit.

    ``PassManager.run`` drops the layout, without which ``Operator.from_circuit`` and the like no
    longer know which physical qubit holds which qubit of the original circuit.
    """
    result = PassManager(list(tasks)).run(qc)
    result._layout = qc._layout
    return result


def _rebase(qc: QuantumCircuit, synthesis: _SynthesisPass) -> QuantumCircuit:
    return _run_passes(
        qc,
        passes.Unroll3qOrMore(),
        passes.Collect2qBlocks(),
        passes.ConsolidateBlocks(force_consolidate=True),
        synthesis,
        passes.Optimize1qGatesDecomposition(basis=["u"]),
    )


def rebase_to_canonical(qc: QuantumCircuit) -> QuantumCircuit:
    """Rebase a circuit to canonical gates in the Weyl chamber and ``u`` gates."""
    return _rebase(qc, CanonicalSynthesis())


def rebase_to_cx(qc: QuantumCircuit) -> QuantumCircuit:
    """Rebase a circuit to CX and ``u`` gates."""
    return _rebase(qc, CXSynthesis())


def rebase_to_sqisw(qc: QuantumCircuit) -> QuantumCircuit:
    """Rebase a circuit to √iSWAP and ``u`` gates."""
    return _rebase(qc, SQiSWSynthesis())


def rebase_to_b(qc: QuantumCircuit) -> QuantumCircuit:
    """Rebase a circuit to B and ``u`` gates."""
    return _rebase(qc, BSynthesis())


def rebase_to_zzphase(qc: QuantumCircuit) -> QuantumCircuit:
    """Rebase a circuit to RZZ(π/6), RZZ(π/4), RZZ(π/2) and ``u`` gates."""
    return _rebase(qc, ZZPhaseSynthesis())


def rebase_to_custom(
    qc: QuantumCircuit,
    gate_set: list[Gate],
    costs: list[float],
    names: list[str] | None = None,
) -> QuantumCircuit:
    """Rebase a circuit to the cheapest sequences over ``gate_set`` and ``u`` gates.

    Needs the optional package gulps.
    """
    return _rebase(qc, TwoQubitSynthesis(gate_set, costs, names))


def rebase_to_target(qc: QuantumCircuit, target: Target) -> QuantumCircuit:
    """Rebase a circuit to the gates that a Qiskit ``Target`` has on each pair of qubits.

    The circuit has to be on the qubits of the device, like the result of
    :func:`~cartanq.transforms.mapping.map_to_target`, unless the target has the same gates on all
    qubits. Every block of gates on a pair of qubits becomes the cheapest sequence over the
    two-qubit gates of that pair, at the cost that :meth:`SynthesisCost.from_target
    <cartanq.synthesis.SynthesisCost.from_target>` gives: gates without free parameters count with
    their durations or, if the target does not give all of them, once each. On a pair without such
    gates, a block becomes one canonical gate if the target has canonical gates with free
    parameters there.

    The two-qubit gates of the result have the names and the directions that the target has for
    them. The single-qubit gates are those of the target on the qubits for which Qiskit's
    ``Optimize1qGatesDecomposition`` finds a universal set among them, and ``u`` gates elsewhere.

    Canonical gates and pairs that have CX, √iSWAP or B alone are synthesized as in the other
    functions of this module. Every other set of gates needs the optional package gulps.
    """
    result = _rebase(qc, TargetSynthesis(target))
    try:  # Qiskit's pass fails on a qubit for which the target lists no operations
        for qubit in range(qc.num_qubits):
            target.operation_names_for_qargs((qubit,))
    except KeyError:
        return result
    return _run_passes(result, passes.Optimize1qGatesDecomposition(target=target))


def normalize_canonical(qc: QuantumCircuit) -> QuantumCircuit:
    """Move the parameters of all canonical gates into the Weyl chamber.

    Unlike :func:`rebase_to_canonical` this does not merge gates: every two-qubit gate becomes one
    canonical gate with ``0.5 >= tx >= ty >= |tz|`` (and ``tz >= 0`` if ``tx = 0.5``).
    """
    return _run_passes(
        qc, CanonicalSynthesis(), passes.Optimize1qGatesDecomposition(basis=["u"])
    )
