"""Canopus mapping (arXiv:2511.04608) as Qiskit passes.

:class:`CanopusSwap` is a routing pass like Qiskit's ``SabreSwap``, :class:`CanopusMapping` a
layout and routing pass like ``SabreLayout``. The search for a layout, the allocation of ancillas
and the bookkeeping of layouts are Qiskit's. :func:`map_to_target` is the whole way from a circuit
to a mapped one, with these passes or with SABRE.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from copy import copy

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import SwapGate
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.passmanager import ConditionalController
from qiskit.transpiler import CouplingMap, Layout, PassManager, Target, TransformationPass, passes
from qiskit.transpiler.exceptions import TranspilerError

from ..optimize.commuting import AbsorbSwaps, _merging_passes
from ..rebase.isa import CanonicalSynthesis, _block_passes
from ._model import _AnalyzedGate, _Circuit, _EdgeCosts, _Schedule

__all__ = ["CanopusMapping", "CanopusSwap", "map_to_target"]

# The search scores a SWAP by the distances between the qubits of the gates that wait, by what the
# SWAP costs and by how much later the circuit ends.
_LOOKAHEAD = 20  # two-qubit gates behind the front layer that a SWAP is judged by
_LOOKAHEAD_WEIGHT = 0.5  # of these gates, relative to those of the front layer
_DISTANCE_WEIGHT = 3  # of the distances
_COST_WEIGHT = 0.5  # of the cost of the SWAP
_TIE = 1e-8  # scores that differ by less are equal
#: SWAPs per qubit of the device that may follow each other without a gate becoming possible.
_STALL = 10
#: Options of Qiskit's ``VF2Layout``, which looks for a layout without SWAPs: the size of the
#: search, and that it ends with the first such layout. Otherwise it goes on to compare them by
#: the number of neighbors of their qubits, without end on a device larger than the circuit.
_VF2_OPTIONS = {"call_limit": 5_000_000, "max_trials": 1}
_PROTECTION = "cartanq.mapping.final_measurements"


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
        coupling_map = target.build_coupling_map() if isinstance(target, Target) else target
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
        self._costs = _EdgeCosts(edges, target, cost)
        degree = 2 * len(edges) / self.coupling_map.size()
        self._depth_weight = 0.5 * degree / (2 + degree)

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        if dag.num_qubits() != self.coupling_map.size():
            raise TranspilerError(
                f"the circuit has {dag.num_qubits()} qubits, the device {self.coupling_map.size()}: "
                "run a layout pass, FullAncillaAllocation, EnlargeWithAncilla and ApplyLayout first"
            )
        nodes = list(dag.topological_op_nodes())
        circuit = _Circuit(dag, nodes, self._costs.analyze(nodes))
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

    def _route(self, circuit: _Circuit, rng: np.random.Generator) -> tuple[list, list[int], tuple]:
        """Steps ``(index of the node or None for a SWAP, physical qubits)``, layout and cost."""
        size, distance = self.coupling_map.size(), self.coupling_map.distance_matrix.tolist()
        position = list(range(size))  # where the qubit that started on each physical qubit is
        schedule = _Schedule(self._costs, circuit, self.depth_driven)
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
                behind = circuit.lookahead(blocked, waiting, _LOOKAHEAD)
                weighted = [(a, b, 1 / len(front)) for a, b in front]
                weighted += [(a, b, _LOOKAHEAD_WEIGHT / len(behind)) for a, b in behind]
            if len(steps) - saved < _STALL * size:
                pairs = [(position[a], position[b], weight) for a, b, weight in weighted]
                swap(*self._best_swap(schedule, pairs, len(front), distance, rng))
            else:  # the search goes round in circles: bring the closest pair together instead
                done, steps = steps[:saved], []
                position[:] = range(size)
                schedule = _Schedule(self._costs, circuit, self.depth_driven)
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
        edges = [edge for edge in self._costs.kind if edge[0] in front or edge[1] in front]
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
            score = _DISTANCE_WEIGHT * change + _COST_WEIGHT * cost
            scores.append(score + self._depth_weight * max(0, end - now))
        limit = min(scores) + _TIE
        best = [edge for edge, score in zip(edges, scores, strict=True) if score < limit]
        return best[rng.integers(len(best))]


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
        if not layouts or not self.routing._costs.uniform:  # edges may differ in cost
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
        circuit = _Circuit(dag, nodes, self.routing._costs.analyze(nodes))
        outline = dag.copy_empty_like()
        for k, node in enumerate(nodes):
            if circuit.gates[k]:
                gate = _AnalyzedGate(circuit.gates[k], circuit.axes[k])
                outline.apply_operation_back(gate, node.qargs)
            elif not circuit.is_local[k]:
                outline.apply_operation_back(node.op, node.qargs, node.cargs)
        return outline


def map_to_target(
    qc: QuantumCircuit,
    target: Target | CouplingMap,
    *,
    method: str = "canopus",
    absorb: bool | None = None,
    cost: Callable | None = None,
    seed: int | None = None,
    layout_trials: int = 60,
    trials: int = 5,
    iterations: int = 2,
    depth_driven: bool = False,
) -> QuantumCircuit:
    """Map a circuit onto a device.

    The circuit is first rebased to canonical and ``u`` gates, one two-qubit gate per block. The
    result has these gates on neighboring qubits, and the SWAPs that the mapping inserts: merged
    into the gates, or explicit, see ``absorb``. A function of :mod:`~cartanq.transforms.rebase`
    then turns them into another gate set. ``result.layout`` tells where the qubits are, and
    ``Operator.from_circuit(result)`` takes it into account.

    Parameters
    ----------
    target:
        The device, as a Qiskit ``Target`` or ``CouplingMap``. Directions are ignored.
    method:
        ``"canopus"`` for :class:`CanopusMapping`, ``"sabre"`` for Qiskit's ``SabreLayout``, which
        minimizes the number of SWAPs.
    absorb:
        Whether to merge the SWAPs into the other gates, as :func:`absorb_swaps` does. By default
        with Canopus, which chooses its SWAPs for that, and not with SABRE. The SWAPs are explicit
        in the result otherwise.
    cost, depth_driven:
        See :class:`CanopusSwap`; without effect on SABRE.
    seed, layout_trials, trials, iterations:
        Seed and extent of the search, see :class:`CanopusMapping`. The arguments of
        ``SabreLayout`` are called ``seed``, ``layout_trials``, ``swap_trials`` and
        ``max_iterations``.
    """
    tasks = [
        *_block_passes(CanonicalSynthesis()),
        # lest a SWAP acts on a qubit that has been measured
        passes.BarrierBeforeFinalMeasurements(label=_PROTECTION),
    ]
    if method == "canopus":
        tasks.append(
            CanopusMapping(
                target,
                cost,
                seed=seed,
                layout_trials=layout_trials,
                trials=trials,
                iterations=iterations,
                depth_driven=depth_driven,
            )
        )
    elif method == "sabre":
        coupling_map = target.build_coupling_map() if isinstance(target, Target) else target
        embedding = [
            passes.FullAncillaAllocation(coupling_map),
            passes.EnlargeWithAncilla(),
            passes.ApplyLayout(),
        ]
        sabre = passes.SabreLayout(
            coupling_map,
            seed=seed,
            max_iterations=iterations,
            swap_trials=trials,
            layout_trials=layout_trials,
        )
        tasks += [  # as in Qiskit's preset pass managers: a layout without SWAPs, or else SABRE
            passes.VF2Layout(coupling_map, seed=seed, **_VF2_OPTIONS),
            ConditionalController(embedding, condition=lambda p: p["layout"] is not None),
            ConditionalController(sabre, condition=lambda p: p["layout"] is None),
        ]
    else:
        raise ValueError(f"unknown method {method!r}; expected 'canopus' or 'sabre'")
    tasks.append(passes.FilterOpNodes(lambda node: getattr(node.op, "label", None) != _PROTECTION))
    if absorb is None:
        absorb = method == "canopus"
    if absorb:
        tasks += _merging_passes(AbsorbSwaps())
    return PassManager(tasks).run(qc)
