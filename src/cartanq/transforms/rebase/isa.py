"""Rebase a Qiskit circuit to another two-qubit gate and ``u`` gates.

Every function consolidates the circuit into two-qubit blocks and synthesizes the blocks with
:mod:`cartanq.synthesis`. Gates on three or more qubits are unrolled first. Measurements, barriers
and resets stay where they are. The global phase is preserved.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import PassManager, TransformationPass, passes

from ...basics.gates import CanonicalGate
from ...synthesis import (
    two_qubit_unitary_to_b_circuit,
    two_qubit_unitary_to_canonical_circuit,
    two_qubit_unitary_to_custom_circuit,
    two_qubit_unitary_to_sqisw_circuit,
    two_qubit_unitary_to_zzphase_circuit,
)
from ...utils.weyl import canonicalize_coordinates

__all__ = [
    "BSynthesis",
    "CanonicalSynthesis",
    "CustomSynthesis",
    "SQiSWSynthesis",
    "ZZPhaseSynthesis",
    "normalize_canonical",
    "rebase_to_b",
    "rebase_to_canonical",
    "rebase_to_custom",
    "rebase_to_sqisw",
    "rebase_to_zzphase",
]


class _TwoQubitSynthesis(TransformationPass):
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


class CanonicalSynthesis(_TwoQubitSynthesis):
    """Replace two-qubit gates by canonical gates with coordinates in the Weyl chamber."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_canonical_circuit(unitary)

    def is_native(self, gate):
        if not isinstance(gate, CanonicalGate) or gate.is_parameterized():
            return False
        radians = np.pi / 2 * np.array(gate.params, dtype=float)
        return np.allclose(canonicalize_coordinates(radians), radians, rtol=0, atol=1e-9)


class SQiSWSynthesis(_TwoQubitSynthesis):
    """Replace two-qubit gates by √iSWAP gates."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_sqisw_circuit(unitary)


class BSynthesis(_TwoQubitSynthesis):
    """Replace two-qubit gates by B gates."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_b_circuit(unitary)


class ZZPhaseSynthesis(_TwoQubitSynthesis):
    """Replace two-qubit gates by RZZ(π/6), RZZ(π/4) and RZZ(π/2) gates."""

    def synthesize(self, unitary):
        return two_qubit_unitary_to_zzphase_circuit(unitary)


class CustomSynthesis(_TwoQubitSynthesis):
    """Replace two-qubit gates by the gates of ``gate_set`` (needs the optional package gulps)."""

    def __init__(self, gate_set: list[Gate], costs: list[float], names: list[str] | None = None):
        super().__init__()
        self.gate_set = gate_set
        self.costs = costs
        self.names = names

    def synthesize(self, unitary):
        return two_qubit_unitary_to_custom_circuit(unitary, self.gate_set, self.costs, self.names)


def _run_passes(qc: QuantumCircuit, *tasks) -> QuantumCircuit:
    """Run passes that leave the qubits in place, and keep the layout of a routed circuit.

    ``PassManager.run`` drops the layout, without which ``Operator.from_circuit`` and the like no
    longer know which physical qubit holds which qubit of the original circuit.
    """
    result = PassManager(list(tasks)).run(qc)
    result._layout = qc._layout
    return result


def _rebase(qc: QuantumCircuit, synthesis: _TwoQubitSynthesis) -> QuantumCircuit:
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
    return _rebase(qc, CustomSynthesis(gate_set, costs, names))


def normalize_canonical(qc: QuantumCircuit) -> QuantumCircuit:
    """Move the parameters of all canonical gates into the Weyl chamber.

    Unlike :func:`rebase_to_canonical` this does not merge gates: every two-qubit gate becomes one
    canonical gate with ``0.5 >= tx >= ty >= |tz|`` (and ``tz >= 0`` if ``tx = 0.5``).
    """
    return _run_passes(
        qc, CanonicalSynthesis(), passes.Optimize1qGatesDecomposition(basis=["u"])
    )
