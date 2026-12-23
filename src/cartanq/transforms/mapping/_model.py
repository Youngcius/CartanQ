"""What routing knows of a device and of a circuit.

:class:`_EdgeCosts` has the cost of two-qubit gates on the edges of the device, :class:`_Circuit`
the order of the operations of a circuit and which of its gates commute, and :class:`_Schedule`
the cost of a circuit while it is being routed, with the SWAPs merged that
:class:`~cartanq.transforms.optimize.AbsorbSwaps` will merge.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from qiskit.circuit import Gate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, Target
from qiskit.transpiler.exceptions import TranspilerError

from ...synthesis.cost import SynthesisCost, _target_gates
from ...utils.linalg import I2
from ...utils.weyl import mirror_coordinates
from ..optimize.commuting import _Block, _rotations_commute


class _Analysis(NamedTuple):
    """A two-qubit gate as routing sees it. The costs are lists with a number per kind of edge."""

    block: _Block
    cost: list[float]
    mirror_cost: list[float]  # of the gate and a SWAP as one gate


class _EdgeCosts:
    """Cost of two-qubit gates on the edges of a device, in units of a third of a SWAP.

    Edges are sorted pairs of physical qubits throughout. Edges with the same gates are of one
    kind and share their costs. ``target`` and ``cost`` are those of :class:`CanopusSwap`.
    """

    def __init__(self, edges: list[tuple[int, int]], target: Target | CouplingMap, cost: Callable | None):
        if cost is not None:
            kinds = dict.fromkeys(edges, "cost")
            functions = {"cost": cost}
        elif isinstance(target, Target):
            kinds = {edge: _target_gates(target, edge) for edge in edges}
            functions = {}
            for edge, kind in kinds.items():
                if kind not in functions:
                    functions[kind] = SynthesisCost.from_target(target, edge)
        else:
            raise ValueError("a CouplingMap has no gates: pass a Target or the cost of the gates")
        self._functions = list(functions.values())
        #: The kind of every edge, as an index into the lists of costs.
        self.kind = {edge: list(functions).index(kind) for edge, kind in kinds.items()}

        swaps = [float(cost([[np.pi / 4] * 3])[0]) for cost in self._functions]
        self._unit = np.mean([swaps[kind] for kind in self.kind.values()]) / 3
        if not self._unit > 0:
            raise ValueError("the cost of a SWAP has to be positive")
        #: Cost of a SWAP per kind of edge.
        self.swap = [swap / self._unit for swap in swaps]
        self._analyzed: dict[bytes, _Analysis] = {}

    @property
    def uniform(self) -> bool:
        """Whether a gate costs the same on all edges."""
        return len(self._functions) == 1

    def analyze(self, nodes: list[DAGOpNode]) -> list[_Analysis | None]:
        """For every node its analysis if it is a two-qubit gate, and None otherwise."""
        keys, new = [], {}
        for node in nodes:
            key = None  # what is known already stands for itself
            if isinstance(node.op, _AnalyzedGate):
                key = node.op.analysis
            elif isinstance(node.op, Gate) and node.op.num_qubits == 2:
                if node.op.is_parameterized():
                    raise ValueError(f"cannot route gate '{node.op.name}' with unbound parameters by its cost")
                matrix = Operator(node.op).data
                key = matrix.tobytes()
                if key not in self._analyzed and key not in new:
                    new[key] = _Block((1, 0), matrix)  # Qiskit: the second qubit is first
            elif len(node.qargs) > 1 and not getattr(node.op, "_directive", False):
                raise TranspilerError(f"cannot route '{node.op.name}' on {len(node.qargs)} qubits; unroll it first")
            keys.append(key)
        if new:
            gates = np.array([block.kak.coordinates for block in new.values()])
            mirrors = np.array([mirror_coordinates(*gate) for gate in gates])
            values = [np.stack([cost(gates), cost(mirrors)]) / self._unit for cost in self._functions]
            for (key, block), costs in zip(new.items(), np.moveaxis(values, 2, 0), strict=True):
                self._analyzed[key] = _Analysis(block, costs[:, 0].tolist(), costs[:, 1].tolist())
        return [self._analyzed[key] if isinstance(key, bytes) else key for key in keys]


class _AnalyzedGate(Gate):
    """Stands for a two-qubit gate in the search for a layout, with all that routing has to know."""

    def __init__(self, analysis: _Analysis, axes: frozenset[int]):
        super().__init__("analyzed", 2, [])
        self.analysis = analysis
        self.axes = axes  # see _Circuit._find_axes

    def __deepcopy__(self, memo=None):
        return self

    def reverse_ops(self):
        return self


class _Circuit:
    """What routing needs to know about the nodes of a DAG, by their position in ``nodes``."""

    def __init__(self, dag: DAGCircuit, nodes: list[DAGOpNode], gates: list):
        index = {node: k for k, node in enumerate(nodes)}
        self.gates = gates  # see _EdgeCosts.analyze; None unless it is a two-qubit gate
        self.qubits = [tuple(dag.find_bit(qubit).index for qubit in node.qargs) for node in nodes]
        self.successors = [[index[n] for n in dag.op_successors(node)] for node in nodes]
        self.num_predecessors = [0] * len(nodes)
        for successor in (k for successors in self.successors for k in successors):
            self.num_predecessors[successor] += 1
        # Single-qubit gates that a two-qubit gate can absorb, unlike those with a free parameter.
        self.is_local = [
            isinstance(node.op, Gate) and len(node.qargs) == 1 and not node.op.is_parameterized() for node in nodes
        ]
        self.axes = self._find_axes(nodes)
        #: For every qubit its operations in order, without the single-qubit gates.
        self.wires: list[list[int]] = [[] for _ in dag.qubits]
        for k, qubits in enumerate(self.qubits):
            if not self.is_local[k]:
                for qubit in qubits:
                    self.wires[qubit].append(k)

    def _find_axes(self, nodes: list[DAGOpNode]) -> list[frozenset[int]]:
        """Numbers for the axes of the gates that are rotations exp(-iθ P⊗Q).

        The axis on a qubit is taken in front of all single-qubit gates since the last operation
        that is not a rotation. In this frame two rotations commute if their axes are parallel,
        however many others are between them: gates that share a qubit commute if they have a
        number in common.
        """
        axes = [frozenset()] * len(nodes)
        frames: dict[int, tuple[np.ndarray, list]] = {}  # gates so far, axes found so far
        count = 0
        for k, (node, qubits) in enumerate(zip(nodes, self.qubits, strict=True)):
            if isinstance(node.op, _AnalyzedGate):
                axes[k] = node.op.axes
                continue
            if self.is_local[k]:
                frame, found = frames.get(qubits[0], (I2, []))
                frames[qubits[0]] = (Operator(node.op).data @ frame, found)
                continue
            if self.gates[k] is None or not self.gates[k].block.is_rotation:
                for qubit in qubits:
                    frames.pop(qubit, None)
                continue
            block, numbers = self.gates[k].block, []
            sine = np.sin(block.kak.coordinates[0])
            for i, qubit in enumerate(qubits):
                frame, found = frames.get(qubit, (I2, []))
                axis, local = block.rotation(i)
                axis = frame.conj().T @ axis @ frame
                for number, other, other_sine in found:  # noqa: B007 (read after the loop)
                    if _rotations_commute(axis, sine, other, other_sine):
                        break
                else:
                    number, count = count, count + 1
                    found.append((number, axis, sine))
                numbers.append(number)
                frames[qubit] = (local @ frame, found)
            axes[k] = frozenset(numbers)
        return axes

    def lookahead(self, front: list[int], waiting: list[int], limit: int) -> list[tuple[int, int]]:
        """Qubits of the two-qubit gates that follow the front layer, layer by layer.

        Layers are added until there are ``limit`` gates.
        """
        pending: dict[int, int] = {}  # changes to ``waiting``
        found, layer = [], front
        while layer and len(found) < limit:
            current, layer = list(layer), []
            for k in current:  # grows on the way: other operations do not count as a layer
                for successor in self.successors[k]:
                    number = pending.get(successor, waiting[successor]) - 1
                    pending[successor] = number
                    if number == 0:
                        (layer if self.gates[successor] else current).append(successor)
            found += [self.qubits[k] for k in layer]
        return found


class _Schedule:
    """Cost of a circuit while it is being routed, with SWAPs merged where gates commute."""

    def __init__(self, costs: _EdgeCosts, circuit: _Circuit, depth_driven: bool = False):
        self.kind = costs.kind
        self.swap_cost = costs.swap
        self.circuit = circuit
        self.depth_driven = depth_driven
        size = len(circuit.wires)
        self.time = [0.0] * size  # when each physical qubit becomes free
        self.total = 0.0
        self.origin = list(range(size))  # the qubit of the circuit on each physical qubit
        self.done = [0] * size  # per qubit of the circuit: how many of ``circuit.wires`` are placed
        # Edges whose last gate commutes with everything after it: the gate and the times at which
        # the two qubits would be free without it. A SWAP on the edge merges with this gate.
        self.open: dict[tuple[int, int], tuple[int, dict[int, float]]] = {}
        # Edges whose last gate is a SWAP that a later gate on the edge can still move back to:
        # the time at which the SWAP ended, or None if it has merged with a gate before it, and
        # for both qubits the axes that all gates on it since have in common, None without one.
        self.swaps: dict[tuple[int, int], tuple[float | None, dict[int, frozenset | None]]] = {}

    def cost(self) -> tuple[float, float]:
        """The first number decides, the second breaks ties."""
        cost = (self.total, max(self.time))
        return cost[::-1] if self.depth_driven else cost

    def place(self, k: int, qubits: tuple[int, ...]) -> None:
        """Count operation ``k`` of the circuit on the physical ``qubits``.

        A two-qubit gate merges with a SWAP that is the last gate on its edge, if it commutes
        with all that has followed the SWAP.
        """
        if self.circuit.is_local[k]:
            return
        for a in self.circuit.qubits[k]:
            self.done[a] += 1
        if self.circuit.gates[k] is None:
            if qubits:
                self.open = {e: v for e, v in self.open.items() if not {*e} & {*qubits}}
                self.swaps = {e: v for e, v in self.swaps.items() if not {*e} & {*qubits}}
                free = max(self.time[p] for p in qubits)
                for p in qubits:
                    self.time[p] = free
            return
        edge = (min(qubits), max(qubits))
        kind = self.kind[edge]
        gate = self.circuit.gates[k]
        axes = self.circuit.axes[k]

        end, between = self.swaps.pop(edge, (None, {}))
        if end is not None and all(common is None or common & axes for common in between.values()):
            # The gate commutes with all that has followed the SWAP: the two become one gate.
            delay = gate.mirror_cost[kind] - self.swap_cost[kind]
            self.total += delay
            if any(between.values()):  # these gates may wait for other qubits and not start earlier
                delay = max(0.0, delay)
            for p in edge:
                self.time[p] += delay
            for other, (_, times) in self.open.items():
                for p in {*edge} & {*other}:
                    times[p] += delay
            return

        cost = gate.cost[kind]
        before = {p: self.time[p] for p in edge}
        for other, (last, times) in list(self.open.items()):
            shared = {*edge} & {*other}
            if len(shared) != 1:
                continue
            if axes.isdisjoint(self.circuit.axes[last]):
                del self.open[other]
            else:
                (p,) = shared
                (q,) = {*edge} - shared
                times[p] = max(times[p], before[q]) + cost
        for other, (end, between) in list(self.swaps.items()):
            for p in {*edge} & {*other}:
                common = axes if between[p] is None else between[p] & axes
                if end is None or not common:
                    del self.swaps[other]
                else:
                    between[p] = common
        self.open[edge] = (k, before)
        self.time[edge[0]] = self.time[edge[1]] = max(before.values()) + cost
        self.total += cost

    def is_swapped(self, edge: tuple[int, int]) -> bool:
        """Whether the last gate on both qubits of an edge is a SWAP, which another would undo."""
        return edge in self.swaps and not any(self.swaps[edge][1].values())

    def merged_swap(self, edge: tuple[int, int]) -> tuple[float, float]:
        """Additional cost of a SWAP, and the time at which it ends."""
        kind = self.kind[edge]
        if edge not in self.open:
            swap = self.swap_cost[kind]
            return swap, max(self.time[edge[0]], self.time[edge[1]]) + swap
        last, times = self.open[edge]
        gate = self.circuit.gates[last]
        mirror = gate.mirror_cost[kind]
        return mirror - gate.cost[kind], max(times.values()) + mirror

    def planned_swap(self, edge: tuple[int, int], front: dict, distance: list) -> tuple:
        """Like :meth:`merged_swap`, for a SWAP that the search considers.

        Without a gate in front of it to merge with, the SWAP may merge with one that follows. It
        is counted on if it is certain: the next gate on the two qubits has nothing in front of
        it but gates of the front layer, it commutes with them, and the SWAP makes them possible.
        ``front`` has the other qubit of each gate of the front layer by its qubits, ``distance``
        the distances on the device.
        """
        cost, end = self.merged_swap(edge)
        p, q = edge
        if (
            edge in self.open
            or (p in front and distance[q][front[p]] != 1)
            or (q in front and distance[p][front[q]] != 1)
        ):
            return cost, end
        circuit = self.circuit
        following, between = [], []
        for here in edge:
            qubit = self.origin[here]
            wire, index = circuit.wires[qubit], self.done[qubit]
            if here in front:  # its gate is the next operation on this qubit
                between.append(wire[index])
                index += 1
            if index == len(wire):
                return cost, end
            following.append(wire[index])
        k = following[0]
        if k != following[1] or not circuit.gates[k]:
            return cost, end
        if any(circuit.axes[k].isdisjoint(circuit.axes[other]) for other in between):
            return cost, end
        gate, kind = circuit.gates[k], self.kind[edge]
        merged = gate.mirror_cost[kind] - gate.cost[kind]
        return merged, end - cost + merged

    def swap(self, p: int, q: int) -> None:
        """Count a SWAP of the physical qubits ``p`` and ``q``, as :meth:`merged_swap` prices it."""
        edge = (min(p, q), max(p, q))
        cost, end = self.merged_swap(edge)
        merged = edge in self.open
        self.total += cost
        self.time[p] = self.time[q] = end
        self.origin[p], self.origin[q] = self.origin[q], self.origin[p]
        self.open = {e: v for e, v in self.open.items() if {*e}.isdisjoint(edge)}
        self.swaps = {e: v for e, v in self.swaps.items() if {*e}.isdisjoint(edge)}
        self.swaps[edge] = (None if merged else end, {p: None, q: None})
