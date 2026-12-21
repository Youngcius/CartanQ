"""Blocks of gates on three qubits, replaced by cheaper circuits that a numerical search finds.

The pairwise rules of :mod:`~cartanq.transforms.optimize.commuting` relate two gates at a time.
What lies beyond them has no closed form: here every block of gates on three qubits is fitted anew
by :func:`~cartanq.synthesis.three_qubit_unitary_to_circuit` and replaced if that is cheaper. The
new circuit has gates only on pairs of qubits on which the block has gates, so that this, too,
keeps the pairs of qubits of a circuit.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, PassManager, TransformationPass, passes
from qiskit.transpiler.exceptions import TranspilerError

from ...synthesis.su8syn import three_qubit_unitary_to_circuit
from ...synthesis.su8syn._fit import CanonicalModel, gate_model
from ...utils.circuit import circuit_cost
from ...utils.weyl import weyl_coordinates
from ...basics.gates import BGate, SQiSWGate
from ..rebase.isa import (
    BSynthesis,
    CanonicalSynthesis,
    CXSynthesis,
    SQiSWSynthesis,
    TwoQubitSynthesis,
    _block_passes,
    _connected,
    _run_passes,
)

__all__ = ["ResynthesizeBlocks", "resynthesize_blocks"]

#: Infidelity up to which a circuit may replace a block: about 1e-12 in the entries of the matrix.
_TOL = 1e-24


def _count(coordinates: np.ndarray) -> np.ndarray:
    """The cost of two-qubit gates when each one that is not local counts as one."""
    return (np.abs(coordinates).max(axis=-1) > 1e-9).astype(float)


def _costs_of(gate_set: list[Gate] | None, costs: list[float] | None) -> tuple[Callable, list]:
    """The cost of a gate of ``gate_set`` from its Weyl coordinates, and the costs of the gates.

    Without a gate set the gates are canonical gates, each at a cost of one.
    """
    if gate_set is None:
        return _count, [1.0]
    costs = [1.0] * len(gate_set) if costs is None else [float(cost) for cost in costs]
    if len(costs) != len(gate_set) or not gate_set or min(costs) <= 0:
        raise ValueError("gate_set and costs must have the same, nonzero length, and costs > 0")
    known = weyl_coordinates(np.array([Operator(gate).data for gate in gate_set]))

    def cost(coordinates: np.ndarray) -> np.ndarray:
        apart = np.abs(np.asarray(coordinates)[..., None, :] - known).max(axis=-1)
        local = np.abs(coordinates).max(axis=-1) <= 1e-9
        return np.where(local, 0.0, np.where(apart <= 1e-9, costs, np.inf).min(axis=-1))

    return cost, costs


def _two_qubit_synthesis(gate_set: list[Gate] | None, costs: list[float]) -> TransformationPass:
    """The pass that rebases two-qubit gates to a gate set: its own synthesis if it has one."""
    if gate_set is None:
        return CanonicalSynthesis()
    if len(gate_set) == 1:
        matrix = Operator(gate_set[0]).data
        own = ((CXGate(), CXSynthesis), (SQiSWGate(), SQiSWSynthesis), (BGate(), BSynthesis))
        for gate, synthesis in own:
            if np.allclose(matrix, Operator(gate).data, rtol=0, atol=1e-12):
                return synthesis()
    return TwoQubitSynthesis(gate_set, costs)


def _consolidation() -> list:
    """Passes that leave one gate per run of gates on the same pair of qubits."""
    return [
        passes.Unroll3qOrMore(),
        passes.Collect2qBlocks(),
        passes.ConsolidateBlocks(force_consolidate=True),
    ]


class ResynthesizeBlocks(TransformationPass):
    """Replace blocks of gates on three qubits by cheaper circuits, where a search finds one.

    The blocks are those that Qiskit's ``CollectMultiQBlocks(max_block_size=3)`` has collected,
    which has to run before this pass. Each block on three qubits is synthesized anew from its
    matrix by :func:`~cartanq.synthesis.three_qubit_unitary_to_circuit`, with the gates of
    ``gate_set``. The circuit found replaces the block only if it costs less than the block, both
    as a two-qubit rebase to these gates leaves them; every other block stays as it is. Blocks
    with the same matrix are synthesized once.

    A new circuit has two-qubit gates only on pairs of qubits on which its block has some. The
    pass therefore adds no interaction between qubits, and a routed circuit stays routed.

    Parameters
    ----------
    gate_set, costs:
        The two-qubit gates of the new circuits and their costs: by default a canonical gate with
        its three parameters free, and a cost of one for every gate. No other gate may have free
        parameters, since nothing rebases the rest of a circuit to it. A block and its new circuit
        are compared by the summed costs of their gates after a two-qubit rebase to the gate set,
        which :attr:`synthesis` does: for one CX, √iSWAP or B gate their own synthesis, for any
        other set that of :func:`~cartanq.transforms.rebase.rebase_to_custom`, which needs the
        optional package gulps.
    cost:
        The cost of a two-qubit gate as a function of an array of Weyl coordinates in radians, by
        which a block and its new circuit are compared instead, e.g.
        :meth:`cartanq.AshN.duration` with canonical gates.
    coupling_map:
        A device whose connected pairs of qubits a new circuit may use, whether or not its block
        does. Directions are ignored.
    options:
        ``tol``, ``max_gates``, ``window``, ``starts`` and ``seed`` of the function. ``tol`` is
        1e-24 by default, at which a new circuit agrees with its block to about 1e-12. With a
        larger one the pass also drops gates that are close to the identity.
    """

    def __init__(
        self,
        gate_set: list[Gate] | None = None,
        costs: list[float] | None = None,
        *,
        cost: Callable | None = None,
        coupling_map: CouplingMap | None = None,
        **options,
    ):
        super().__init__()
        if gate_set is not None and len(gate_set) == 1:
            if isinstance(gate_model(gate_set[0]), CanonicalModel):
                gate_set = None  # a canonical gate with its three parameters free: the default
        if gate_set is not None and any(gate.is_parameterized() for gate in gate_set):
            raise ValueError(
                "of the gates with free parameters, only a canonical gate has a two-qubit rebase"
            )
        self.gate_set = gate_set
        self.coupling_map = coupling_map
        self.options = {"tol": _TOL, **options}
        #: The cost that the search minimizes, as a function of Weyl coordinates.
        self._searched, self.costs = _costs_of(gate_set, costs)
        self.cost = self._searched if cost is None else cost
        #: The pass that rebases two-qubit gates to the gate set.
        self.synthesis = _two_qubit_synthesis(gate_set, self.costs)
        self._synthesized: dict[tuple, tuple[QuantumCircuit, float] | None] = {}

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        blocks = self.property_set["block_list"]
        if blocks is None:
            raise TranspilerError("run CollectMultiQBlocks(max_block_size=3) before this pass")
        for block in blocks:
            qubits = sorted({dag.find_bit(qubit).index for node in block for qubit in node.qargs})
            if len(qubits) != 3:
                continue
            part, pairs = QuantumCircuit(3), set()
            for node in block:
                where = [qubits.index(dag.find_bit(qubit).index) for qubit in node.qargs]
                part.append(node.op, where)
                pairs.update(combinations(sorted(where), 2))
            if self.coupling_map is not None:
                pairs = _connected(self.coupling_map, qubits)
            found = self._cheaper(part, tuple(sorted(pairs)))
            if found is None:
                continue
            wires = {dag.qubits[qubit]: position for position, qubit in enumerate(qubits)}
            node = dag.replace_block_with_op(block, found.to_gate(), wires, cycle_check=False)
            dag.substitute_node_with_dag(node, circuit_to_dag(found))
        return dag

    def _price(self, circuit: QuantumCircuit) -> tuple[float, float]:
        """What a circuit costs after the two-qubit synthesis, and what the search counts for it."""
        cost = searched = 0.0
        for instruction in PassManager(_consolidation()).run(circuit).data:
            if len(instruction.qubits) == 2:
                gates = self.synthesis.synthesize(Operator(instruction.operation).data)
                cost += circuit_cost(gates, self.cost)[0]
                searched += circuit_cost(gates, self._searched)[0]
        return cost, searched

    def _cheaper(self, block: QuantumCircuit, pairs: tuple) -> QuantumCircuit | None:
        """A circuit for a block that costs less than the block, if the search finds one."""
        before, searched = self._price(block)
        # a cheaper circuit has at most this many gates
        most = int(searched / min(self.costs) + 1e-9)
        most = min(most, self.options.get("max_gates", most))
        if most < 1 or len(pairs) < 2:
            return None
        unitary = Operator(block).reverse_qargs().data  # the first tensor factor is qubit 0
        key = ((unitary.round(12) + 0.0).tobytes(), pairs, most)
        if key not in self._synthesized:
            options = {**self.options, "max_gates": most}
            try:
                circuit = three_qubit_unitary_to_circuit(
                    unitary,
                    self.gate_set,
                    None if self.gate_set is None else self.costs,
                    coupling_map=pairs,
                    **options,
                )
            except ValueError:  # no circuit within the limits reaches the block
                self._synthesized[key] = None
            else:
                self._synthesized[key] = (circuit, self._price(circuit)[0])
        found = self._synthesized[key]
        if found is None or found[1] >= before - 1e-9 * max(1.0, before):
            return None
        return found[0]


def resynthesize_blocks(
    qc: QuantumCircuit,
    gate_set: list[Gate] | None = None,
    costs: list[float] | None = None,
    *,
    cost: Callable | None = None,
    coupling_map: CouplingMap | None = None,
    **options,
) -> QuantumCircuit:
    """Rebase a circuit, with its blocks of gates on three qubits synthesized anew where cheaper.

    The result has the gates of ``gate_set`` and ``u`` gates: canonical gates by default, as from
    :func:`~cartanq.transforms.rebase.rebase_to_canonical`. Between the steps of that rebase,
    Qiskit's ``CollectMultiQBlocks`` gathers the gates into blocks on three qubits, and
    :class:`ResynthesizeBlocks` replaces those for which the numerical search of
    :func:`~cartanq.synthesis.three_qubit_unitary_to_circuit` finds a cheaper circuit. The result
    is never costlier than that of the rebase alone, and equal to the circuit up to about 1e-12
    per replaced block.

    No pair of qubits gets a gate that had none: a block is replaced by a circuit on the pairs
    of qubits that the block itself uses. A routed circuit therefore stays routed, and a circuit
    that is not yet routed gets no harder to route.

    Parameters
    ----------
    gate_set, costs:
        The two-qubit gates of the result and their costs: by default a canonical gate with its
        three parameters free, and a cost of one for every gate. No other gate may have free
        parameters. What the blocks leave is rebased as
        by :func:`~cartanq.transforms.rebase.rebase_to_cx` and the like for one CX, √iSWAP or B
        gate, and as by :func:`~cartanq.transforms.rebase.rebase_to_custom` for any other set,
        which needs the optional package gulps.
    cost:
        The cost by which a block and its new circuit are compared, as a function of Weyl
        coordinates in radians, e.g. :meth:`cartanq.AshN.duration`. By default the summed
        ``costs`` of the gates.
    coupling_map:
        A device whose connected pairs of qubits the new circuits may use, whether or not their
        blocks do; ``CouplingMap.from_full`` allows every pair.
    options:
        ``tol``, ``max_gates``, ``window``, ``starts`` and ``seed`` of the search, see
        :class:`ResynthesizeBlocks`.

    Examples
    --------
    >>> from qiskit import QuantumCircuit
    >>> from qiskit.circuit.library import CXGate
    >>> from cartanq.transforms.rebase import rebase_to_canonical
    >>> circuit = QuantumCircuit(3)
    >>> _ = circuit.ccx(0, 1, 2), circuit.ccx(1, 2, 0)
    >>> rebase_to_canonical(circuit).count_ops()["can"]
    10
    >>> resynthesize_blocks(circuit).count_ops()["can"]
    5
    >>> resynthesize_blocks(circuit, [CXGate()]).count_ops()["cx"]
    7
    """
    blocks = ResynthesizeBlocks(gate_set, costs, cost=cost, coupling_map=coupling_map, **options)
    return _run_passes(
        qc,
        *_consolidation(),
        passes.CollectMultiQBlocks(max_block_size=3),
        blocks,
        *_block_passes(blocks.synthesis),
    )
