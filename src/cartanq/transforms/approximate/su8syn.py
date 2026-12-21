"""Resynthesis of the gates on three qubits of a circuit."""

from __future__ import annotations

from itertools import combinations

from qiskit.circuit import Gate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, TransformationPass

from ...synthesis.su8syn import three_qubit_unitary_to_circuit

__all__ = ["ThreeQubitSynthesis"]


class ThreeQubitSynthesis(TransformationPass):
    """Replace every gate on three qubits by a circuit of two-qubit gates and ``u`` gates.

    The circuits are those of :func:`~cartanq.synthesis.three_qubit_unitary_to_circuit`.

    Gates with the same matrix are synthesized once. Blocks of a circuit become such gates with
    Qiskit's ``CollectMultiQBlocks(max_block_size=3)`` and ``ConsolidateBlocks``.

    Parameters
    ----------
    gate_set, costs:
        The two-qubit gates available and their costs, as for the function.
    coupling_map:
        The device, for a circuit on physical qubits: two-qubit gates act on connected qubits
        only. Directions are ignored.
    options:
        ``tol``, ``max_gates``, ``window``, ``starts`` and ``seed`` of the function.
    """

    def __init__(
        self,
        gate_set: list[Gate] | None = None,
        costs: list[float] | None = None,
        *,
        coupling_map: CouplingMap | None = None,
        **options,
    ):
        super().__init__()
        self.gate_set, self.costs = gate_set, costs
        self.coupling_map, self.options = coupling_map, options
        self._synthesized: dict[tuple, DAGCircuit] = {}

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        for node in dag.op_nodes(Gate):
            if node.num_qubits != 3:
                continue
            if node.op.is_parameterized():
                raise ValueError(f"cannot synthesize gate '{node.op.name}' with unbound parameters")
            pairs = None
            if self.coupling_map is not None:
                qubits = [dag.find_bit(qubit).index for qubit in node.qargs]
                pairs = tuple(
                    (a, b)
                    for a, b in combinations(range(3), 2)
                    if self.coupling_map.distance(qubits[a], qubits[b]) == 1
                )
            unitary = Operator(node.op).reverse_qargs().data  # the first tensor factor is qargs[0]
            key = ((unitary.round(12) + 0.0).tobytes(), pairs)
            if key not in self._synthesized:
                circuit = three_qubit_unitary_to_circuit(
                    unitary, self.gate_set, self.costs, coupling_map=pairs, **self.options
                )
                self._synthesized[key] = circuit_to_dag(circuit)
            dag.substitute_node_with_dag(node, self._synthesized[key])
        return dag
