"""Canopus mapping (arXiv:2511.04608) as Qiskit passes.

:class:`CanopusSwap` is a routing pass like Qiskit's ``SabreSwap``, :class:`CanopusMapping` a
layout and routing pass like ``SabreLayout``. The search for a layout, the allocation of ancillas
and the bookkeeping of layouts are Qiskit's.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from copy import copy

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import SwapGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, Layout, PassManager, Target, TransformationPass, passes
from qiskit.transpiler.exceptions import TranspilerError

from ...synthesis.cost import SynthesisCost, _target_gates
from ...utils.linalg import I2
from ...utils.weyl import mirror_coordinates
from ..optimize.commuting import _Block

__all__ = ["CanopusMapping", "CanopusSwap"]

_LOOKAHEAD = 20  # two-qubit gates behind the front layer that a SWAP is judged by
_LOOKAHEAD_WEIGHT = 0.5
_ATOL = 1e-12
#: Options of Qiskit's ``VF2Layout``, which looks for a layout without SWAPs: the size of the
#: search, and that it ends with the first such layout. Otherwise it goes on to compare them by
#: the number of neighbors of their qubits, without end on a device larger than the circuit.
_VF2_OPTIONS = {"call_limit": 5_000_000, "max_trials": 1}


class CanopusSwap(TransformationPass):
    """Insert SWAPs where they cost least after synthesis.

    A SWAP next to a two-qubit gate on the same pair merges with it, so that its cost depends on
    that gate and on the gate set of the device. The gate can be in front of the SWAP or behind
    it, and gates that commute with it can be between them. The SWAPs are explicit in the result;
    :class:`AbsorbSwaps` and a synthesis pass merge them.

    Like ``SabreSwap`` this pass runs on physical circuits, i.e. after ``ApplyLayout``, and sets
    ``final_layout``. Gates on the same pair should be consolidated before, see
    :func:`~cartanq.transforms.rebase.rebase_to_canonical`.

    Parameters
    ----------
    target:
        The device, as a Qiskit ``Target`` or ``CouplingMap``. Directions are ignored.
    cost:
        Cost of two-qubit gates as a function of an array of Weyl coordinates in radians, e.g.
        :meth:`cartanq.AshN.duration`. By default
        :meth:`SynthesisCost.from_target <cartanq.synthesis.SynthesisCost.from_target>` of every
        edge.
    seed:
        Seed for ties.
    trials:
        Number of routes tried. The cheapest is taken; its cost is left in the property
        ``canopus_cost``, in units of a third of a SWAP.
    depth_driven:
        Minimize the longest path through the two-qubit gates rather than their summed cost.
    fake_run:
        Only set the properties and return the circuit as it is, as in ``SabreSwap``.
    """

    def __init__(
        self,
        target: Target | CouplingMap,
        cost: Callable | None = None,
        *,
        seed: int | None = None,
        trials: int = 5,
        depth_driven: bool = False,
        fake_run: bool = False,
    ):
        super().__init__()
        if trials < 1:
            raise ValueError("trials must be positive")
        is_target = isinstance(target, Target)
        coupling_map = target.build_coupling_map() if is_target else target
        if coupling_map is None:
            raise ValueError("the target does not restrict which qubits interact")
        self.coupling_map = CouplingMap(coupling_map.get_edges())
        self.coupling_map.make_symmetric()
        self.target = target
        self.seed = seed
        self.trials = trials
        self.depth_driven = depth_driven
        self.fake_run = fake_run

        edges = sorted({(min(edge), max(edge)) for edge in self.coupling_map.get_edges()})
        if cost is not None:
            kinds = dict.fromkeys(edges, "cost")
            self._costs = {"cost": cost}
        elif is_target:
            kinds = {edge: _target_gates(target, edge) for edge in edges}
            self._costs = {}
            for edge, kind in kinds.items():
                if kind not in self._costs:
                    self._costs[kind] = SynthesisCost.from_target(target, edge)
        else:
            raise ValueError("a CouplingMap has no gates: pass a Target or the cost of the gates")
        #: Which of ``_costs`` an edge has. Edges are sorted pairs throughout.
        self._kind = {edge: list(self._costs).index(kind) for edge, kind in kinds.items()}

        swaps = [float(cost([[np.pi / 4] * 3])[0]) for cost in self._costs.values()]
        self._unit = np.mean([swaps[kind] for kind in self._kind.values()]) / 3
        if not self._unit > 0:
            raise ValueError("the cost of a SWAP has to be positive")
        self._swap_cost = [swap / self._unit for swap in swaps]
        degree = 2 * len(edges) / self.coupling_map.size()
        self._depth_weight = 0.5 * degree / (2 + degree)
        self._analyzed: dict[bytes, tuple[_Block, list[float], list[float]]] = {}

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        if dag.num_qubits() != self.coupling_map.size():
            raise TranspilerError(
                f"the circuit has {dag.num_qubits()} qubits, the device {self.coupling_map.size()}: "
                "run a layout pass, FullAncillaAllocation, EnlargeWithAncilla and ApplyLayout first"
            )
        nodes = list(dag.topological_op_nodes())
        circuit = _Circuit(dag, nodes, self._analyze(nodes))
        rng = np.random.default_rng(self.seed)
        steps, position, cost = min(
            (self._route(circuit, rng) for _ in range(self.trials)), key=lambda route: route[2]
        )

        self.property_set["canopus_cost"] = cost
        final_layout = Layout(dict(zip(dag.qubits, position, strict=True)))
        previous = self.property_set["final_layout"]
        if previous is not None:
            final_layout = previous.compose(final_layout, dag.qubits)
        self.property_set["final_layout"] = final_layout
        if self.fake_run:
            return dag

        result = dag.copy_empty_like()
        for operation, qubits in steps:
            qargs = [dag.qubits[p] for p in qubits]
            if operation is None:
                result.apply_operation_back(SwapGate(), qargs)
            else:
                node = nodes[operation]
                result.apply_operation_back(node.op, qargs, node.cargs)
        return result

    def _analyze(self, nodes: list[DAGOpNode]) -> list:
        """For every two-qubit gate its block, and its cost without and with a SWAP per ``kind``."""
        keys, new = [], {}
        for node in nodes:
            key = None  # what is known already stands for itself
            if isinstance(node.op, _AnalyzedGate):
                key = node.op.costs
            elif isinstance(node.op, Gate) and node.op.num_qubits == 2:
                if node.op.is_parameterized():
                    raise ValueError(
                        f"cannot route gate '{node.op.name}' with unbound parameters by its cost"
                    )
                matrix = Operator(node.op).data
                key = matrix.tobytes()
                if key not in self._analyzed and key not in new:
                    new[key] = _Block((1, 0), matrix)  # Qiskit: the second qubit is first
            elif len(node.qargs) > 1 and not getattr(node.op, "_directive", False):
                raise TranspilerError(
                    f"cannot route '{node.op.name}' on {len(node.qargs)} qubits; unroll it first"
                )
            keys.append(key)
        if new:
            gates = np.array([block.kak.coordinates for block in new.values()])
            mirrors = np.array([mirror_coordinates(*gate) for gate in gates])
            values = [
                np.stack([cost(gates), cost(mirrors)]) / self._unit for cost in self._costs.values()
            ]
            for (key, block), costs in zip(new.items(), np.moveaxis(values, 2, 0), strict=True):
                self._analyzed[key] = (block, costs[:, 0].tolist(), costs[:, 1].tolist())
        return [self._analyzed[key] if isinstance(key, bytes) else key for key in keys]

    def _route(self, circuit: _Circuit, rng: np.random.Generator) -> tuple[list, list[int], tuple]:
        """Steps ``(index of the node or None for a SWAP, physical qubits)``, layout and cost."""
        size, distance = self.coupling_map.size(), self.coupling_map.distance_matrix.tolist()
        position = list(range(size))  # where the qubit that started on each physical qubit is
        schedule = _Schedule(self, circuit)
        steps: list[tuple[int | None, tuple[int, ...]]] = []

        def place(k, qubits):
            steps.append((k, qubits))
            schedule.place(k, qubits)

        def swap(p, q):
            steps.append((None, (p, q)))
            schedule.swap(p, q)
            a, b = position.index(p), position.index(q)
            position[a], position[b] = q, p

        waiting = list(circuit.num_predecessors)
        ready = [k for k, number in enumerate(waiting) if number == 0]
        saved = None  # number of steps before the SWAPs that have not enabled any gate so far
        while True:
            blocked, placed = [], False
            for k in ready:  # grows on the way
                qubits = tuple([position[a] for a in circuit.qubits[k]])
                if circuit.gates[k] and distance[qubits[0]][qubits[1]] > 1:
                    blocked.append(k)
                    continue
                place(k, qubits)
                placed = True
                for successor in circuit.successors[k]:
                    waiting[successor] -= 1
                    if waiting[successor] == 0:
                        ready.append(successor)
            if not blocked:
                return steps, position, schedule.cost()

            if placed or saved is None:
                saved = len(steps)
                front = [circuit.qubits[k] for k in blocked]
                behind = circuit.lookahead(blocked, waiting)
                weighted = [(a, b, 1 / len(front)) for a, b in front]
                weighted += [(a, b, _LOOKAHEAD_WEIGHT / len(behind)) for a, b in behind]
            if len(steps) - saved < 10 * size:
                pairs = [(position[a], position[b], weight) for a, b, weight in weighted]
                swap(*self._best_swap(schedule, pairs, len(front), distance, rng))
            else:  # the search goes round in circles: bring the closest pair together instead
                done, steps = steps[:saved], []
                position[:], schedule = range(size), _Schedule(self, circuit)
                for k, qubits in done:
                    swap(*qubits) if k is None else place(k, qubits)
                a, b = min(front, key=lambda pair: distance[position[pair[0]]][position[pair[1]]])
                for p in self.coupling_map.shortest_undirected_path(position[a], position[b])[1:-1]:
                    swap(position[a], p)
            ready = blocked

    def _best_swap(self, schedule, pairs, num_front, distance, rng) -> tuple[int, int]:
        """The edge next to the front layer on which a SWAP has the lowest heuristic cost.

        ``pairs`` are the physical qubits of the gates in the front layer and behind it, with their
        weights. This is the innermost loop, and NumPy would be slower for so few numbers.
        """
        partners = defaultdict(list)
        for p, q, weight in pairs:
            partners[p].append((q, weight))
            partners[q].append((p, weight))
        front = {}  # for the qubits of the front layer, the other qubit of their gate
        for p, q, _ in pairs[:num_front]:
            front[p], front[q] = q, p
        edges = [edge for edge in self._kind if edge[0] in front or edge[1] in front]
        edges = [edge for edge in edges if not schedule.is_swapped(edge)] or edges
        now, scores = max(schedule.time), []
        for edge in edges:
            change = 0.0  # of the weighted distances
            for p, q in (edge, edge[::-1]):
                here, there = distance[p], distance[q]
                for partner, weight in partners[p]:
                    if partner != q:
                        change += weight * (there[partner] - here[partner])
            cost, end = schedule.planned_swap(edge, front, distance)
            scores.append(3 * change + 0.5 * cost + self._depth_weight * max(0, end - now))
        limit = min(scores) + 1e-8
        best = [edge for edge, score in zip(edges, scores, strict=True) if score < limit]
        return best[rng.integers(len(best))]


class _AnalyzedGate(Gate):
    """Stands for a two-qubit gate in the search for a layout, with all that routing has to know."""

    def __init__(self, costs: tuple, axes: frozenset[int]):
        super().__init__("analyzed", 2, [])
        self.costs = costs  # see CanopusSwap._analyze
        self.axes = axes  # see _Circuit._find_axes

    def __deepcopy__(self, memo=None):
        return self

    def reverse_ops(self):
        return self


class _Circuit:
    """What routing needs to know about the nodes of a DAG, by their position in ``nodes``."""

    def __init__(self, dag: DAGCircuit, nodes: list[DAGOpNode], gates: list):
        index = {node: k for k, node in enumerate(nodes)}
        self.gates = gates  # see CanopusSwap._analyze; None unless it is a two-qubit gate
        self.qubits = [tuple(dag.find_bit(qubit).index for qubit in node.qargs) for node in nodes]
        self.successors = [[index[n] for n in dag.op_successors(node)] for node in nodes]
        self.num_predecessors = [0] * len(nodes)
        for successor in (k for successors in self.successors for k in successors):
            self.num_predecessors[successor] += 1
        # Single-qubit gates that a two-qubit gate can absorb, unlike those with a free parameter.
        self.is_local = [
            isinstance(node.op, Gate) and len(node.qargs) == 1 and not node.op.is_parameterized()
            for node in nodes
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
            if self.gates[k] is None or not self.gates[k][0].is_rotation:
                for qubit in qubits:
                    frames.pop(qubit, None)
                continue
            block, numbers = self.gates[k][0], []
            sine = np.sin(block.kak.coordinates[0])
            for i, qubit in enumerate(qubits):
                frame, found = frames.get(qubit, (I2, []))
                axis, local = block.rotation(i)
                axis = frame.conj().T @ axis @ frame
                for number, other, other_sine in found:
                    if abs(sine * other_sine) * np.abs(axis @ other - other @ axis).max() < _ATOL:
                        break
                else:
                    number, count = count, count + 1
                    found.append((number, axis, sine))
                numbers.append(number)
                frames[qubit] = (local @ frame, found)
            axes[k] = frozenset(numbers)
        return axes

    def lookahead(self, front: list[int], waiting: list[int]) -> list[tuple[int, int]]:
        """Qubits of the two-qubit gates that follow the front layer, layer by layer."""
        pending: dict[int, int] = {}  # changes to ``waiting``
        found, layer = [], front
        while layer and len(found) < _LOOKAHEAD:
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

    def __init__(self, routing: CanopusSwap, circuit: _Circuit):
        self.routing = routing
        self.circuit = circuit
        size = routing.coupling_map.size()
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
        return cost[::-1] if self.routing.depth_driven else cost

    def place(self, k: int, qubits: tuple[int, ...]) -> None:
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
        kind = self.routing._kind[edge]
        _, gate, mirror = self.circuit.gates[k]
        axes = self.circuit.axes[k]

        end, between = self.swaps.pop(edge, (None, {}))
        if end is not None and all(common is None or common & axes for common in between.values()):
            # The gate commutes with all that has followed the SWAP: the two become one gate.
            delay = mirror[kind] - self.routing._swap_cost[kind]
            self.total += delay
            if any(between.values()):  # these gates may wait for other qubits and not start earlier
                delay = max(0.0, delay)
            for p in edge:
                self.time[p] += delay
            for other, (_, times) in self.open.items():
                for p in {*edge} & {*other}:
                    times[p] += delay
            return

        cost = gate[kind]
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
        kind = self.routing._kind[edge]
        if edge not in self.open:
            swap = self.routing._swap_cost[kind]
            return swap, max(self.time[edge[0]], self.time[edge[1]]) + swap
        last, times = self.open[edge]
        _, gate, mirror = self.circuit.gates[last]
        return mirror[kind] - gate[kind], max(times.values()) + mirror[kind]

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
        _, gate, mirror = circuit.gates[k]
        kind = self.routing._kind[edge]
        merged = mirror[kind] - gate[kind]
        return merged, end - cost + merged

    def swap(self, p: int, q: int) -> None:
        edge = (min(p, q), max(p, q))
        cost, end = self.merged_swap(edge)
        merged = edge in self.open
        self.total += cost
        self.time[p] = self.time[q] = end
        self.origin[p], self.origin[q] = self.origin[q], self.origin[p]
        self.open = {e: v for e, v in self.open.items() if {*e}.isdisjoint(edge)}
        self.swaps = {e: v for e, v in self.swaps.items() if {*e}.isdisjoint(edge)}
        self.swaps[edge] = (None if merged else end, {p: None, q: None})


class CanopusMapping(TransformationPass):
    """Choose an initial layout and insert SWAPs with :class:`CanopusSwap`.

    Like ``SabreLayout``, this pass turns a circuit on virtual qubits into one on the physical
    qubits and sets ``layout`` and ``final_layout``. Every random layout is improved by routing the
    circuit forward and backward (``SabreLayout`` with :class:`CanopusSwap` as ``routing_pass``).

    Parameters
    ----------
    target, cost, depth_driven:
        See :class:`CanopusSwap`.
    seed:
        Seed of the random layouts and ties; the result depends on nothing else.
    layout_trials, iterations, trials:
        Number of random initial layouts, how often each is improved, and the number of routes
        tried for the improved layout. An improvement is one route forward and one backward, so
        that the running time is proportional to ``layout_trials * (2 * iterations + trials)``.
    """

    def __init__(
        self,
        target: Target | CouplingMap,
        cost: Callable | None = None,
        *,
        seed: int | None = None,
        layout_trials: int = 60,
        trials: int = 5,
        iterations: int = 2,
        depth_driven: bool = False,
    ):
        super().__init__()
        if min(layout_trials, iterations) < 1:
            raise ValueError("layout_trials and iterations must be positive")
        self.routing = CanopusSwap(
            target, cost, seed=seed, trials=trials, depth_driven=depth_driven
        )
        self.seed = seed
        self.layout_trials = layout_trials
        self.iterations = iterations

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        coupling_map = self.routing.coupling_map
        if dag.num_qubits() > coupling_map.size():
            raise TranspilerError(
                f"the circuit has {dag.num_qubits()} qubits, the device {coupling_map.size()}"
            )
        outline = self._outline(dag)
        layouts = []
        perfect = passes.VF2Layout(coupling_map, seed=self.seed, **_VF2_OPTIONS)
        perfect.run(dag)
        if perfect.property_set["layout"] is not None:  # no SWAPs needed
            layouts.append(perfect.property_set["layout"])
        if not layouts or len(self.routing._costs) > 1:  # edges may differ in cost
            step = copy(self.routing)
            step.trials = 1
            for seed in np.random.SeedSequence(self.seed).generate_state(self.layout_trials):
                search = passes.SabreLayout(
                    coupling_map, routing_pass=step, seed=int(seed), max_iterations=self.iterations
                )
                search.run(outline)
                layouts.append(search.property_set["layout"])

        circuit = dag_to_circuit(outline)
        costs = [self._route(circuit, layout)[1]["canopus_cost"] for layout in layouts]
        result, properties = self._route(dag_to_circuit(dag), layouts[costs.index(min(costs))])
        for name in ("layout", "final_layout", "original_qubit_indices", "canopus_cost"):
            self.property_set[name] = properties[name]
        return circuit_to_dag(result)

    def _route(self, circuit: QuantumCircuit, layout: Layout) -> tuple[QuantumCircuit, dict]:
        """The circuit on the physical qubits, and the properties of the passes."""
        manager = PassManager(
            [
                passes.SetLayout(layout.copy()),  # FullAncillaAllocation adds ancillas to it
                passes.FullAncillaAllocation(self.routing.coupling_map),
                passes.EnlargeWithAncilla(),
                passes.ApplyLayout(),
                self.routing,
            ]
        )
        return manager.run(circuit), manager.property_set

    def _outline(self, dag: DAGCircuit) -> DAGCircuit:
        """The circuit without its single-qubit gates, and its two-qubit gates analyzed.

        Routing makes the same decisions for it. Passes of Qiskit can handle it like any circuit,
        so that the gates are analyzed once and not for every step of the search.
        """
        nodes = list(dag.topological_op_nodes())
        circuit = _Circuit(dag, nodes, self.routing._analyze(nodes))
        outline = dag.copy_empty_like()
        for k, node in enumerate(nodes):
            if circuit.gates[k]:
                gate = _AnalyzedGate(circuit.gates[k], circuit.axes[k])
                outline.apply_operation_back(gate, node.qargs)
            elif not circuit.is_local[k]:
                outline.apply_operation_back(node.op, node.qargs, node.cargs)
        return outline
