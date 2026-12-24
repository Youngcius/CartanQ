"""Merge two-qubit gates on the same pair of qubits, also past gates that commute.

Two gates on the same pair of qubits are together one two-qubit gate, hence one canonical gate.
They need not be neighbors: one of them can first move past the gates between them that commute
with it. Two gates that share one qubit commute only if both are, up to single-qubit gates,
rotations ``exp(-iθ P⊗Q)`` with the same axis on the shared qubit (arXiv:2511.04608).
Single-qubit gates do not stand in the way, they only turn these axes.

:class:`AbsorbSwaps` merges only where one of the two gates is a SWAP. These are the merges that
routing counts on, see :mod:`cartanq.transforms.mapping`: what routing costs is then apart from
what merging other gates saves.

A merged gate stands behind the gates that one of the two passed and in front of those that the
other one passed, so that gates which did not wait for each other may then have to; and over a gate
set such as {CX} it can take as many gates as the two together, which then follow each other.
:class:`ConsolidateCommuting` hence merges two gates that are not neighbors only where that delays
no qubit, unless it is told to merge all it can.

No gate leaves its pair of qubits, so that a routed circuit stays routed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.quantum_info import Operator
from qiskit.transpiler import TransformationPass, passes

from ...linalg import I2, SWAP, KAKDecomposition, X, canonical_decompose, weyl_coordinates
from ..rebase.isa import CanonicalSynthesis, _run_passes, _single_qubit_passes

__all__ = ["AbsorbSwaps", "ConsolidateCommuting", "absorb_swaps", "consolidate_commuting"]

_ATOL = 1e-12
_SLACK = 1e-9  # relative, on times: sums of the same costs in another order differ by round-off


@dataclass(eq=False)
class _Block:
    """A two-qubit unitary; the first tensor factor is ``qargs[0]``.

    ``cost`` is the time that the block takes. :class:`_Times` fills it in where it is needed, and
    single-qubit gates do not change it.
    """

    qargs: tuple
    matrix: np.ndarray
    cost: float | None = None

    @cached_property
    def kak(self) -> KAKDecomposition:
        return canonical_decompose(self.matrix)

    @property
    def is_swap(self) -> bool:
        """Whether this is a SWAP up to single-qubit gates."""
        return np.abs(np.abs(self.kak.coordinates) - np.pi / 4).max() <= _ATOL

    @property
    def is_rotation(self) -> bool:
        """Whether this is ``exp(-iθ P⊗Q)`` up to single-qubit gates."""
        return np.abs(self.kak.coordinates[1:]).max() <= _ATOL

    def rotation(self, qubit) -> tuple[np.ndarray, np.ndarray]:
        """Axis on ``qubit`` of a block that is a rotation, and the single-qubit gate after it."""
        kak = self.kak
        a, b = (kak.a1, kak.b1) if qubit == self.qargs[0] else (kak.a2, kak.b2)
        return b.conj().T @ X @ b, a @ b

    def dressed(self, qubit, after: np.ndarray, before: np.ndarray = I2) -> _Block:
        """The block between two single-qubit gates on ``qubit``."""
        if qubit == self.qargs[0]:
            return _Block(self.qargs, np.kron(after, I2) @ self.matrix @ np.kron(before, I2), self.cost)
        return _Block(self.qargs, np.kron(I2, after) @ self.matrix @ np.kron(I2, before), self.cost)

    def then(self, other: _Block) -> _Block:
        """One block for this one followed by another one on the same pair."""
        matrix = other.matrix if other.qargs == self.qargs else SWAP @ other.matrix @ SWAP
        return _Block(self.qargs, matrix @ self.matrix)


def _rotations_commute(axis: np.ndarray, sine: float, other_axis: np.ndarray, other_sine: float) -> bool:
    """Whether two rotations ``exp(-iθ P⊗Q)`` that share one qubit commute.

    ``axis`` and ``other_axis`` are their axes on that qubit, ``sine`` and ``other_sine`` the sines
    of their angles: the commutator of the gates is that of the axes times the two sines. Routing
    tells by the same rule which SWAPs will merge.
    """
    commutator = np.abs(axis @ other_axis - other_axis @ axis).max()
    return abs(sine * other_sine) * commutator <= _ATOL


def _exchange(first: _Block, second: _Block) -> tuple[_Block, _Block] | None:
    """Blocks on the same qubits as ``second`` and ``first``, in this order, with the same product.

    The blocks must share one qubit. None if they cannot be exchanged.
    """
    if not (first.is_rotation and second.is_rotation):
        return None
    (shared,) = set(first.qargs) & set(second.qargs)
    axis, local = first.rotation(shared)
    other_axis, other_local = second.rotation(shared)
    # The axis of the second rotation in front of the first block's single-qubit gates
    other_axis = local.conj().T @ other_axis @ local
    sine, other_sine = np.sin(first.kak.coordinates[0]), np.sin(second.kak.coordinates[0])
    if not _rotations_commute(axis, sine, other_axis, other_sine):
        return None
    undo = (other_local @ local).conj().T
    return second.dressed(shared, undo, local), first.dressed(shared, other_local)


def _count(coordinates: np.ndarray) -> float:
    """One for a gate with these Weyl coordinates, zero if it is a product of single-qubit gates."""
    return float(np.abs(coordinates).max() > _ATOL)


def _wires(item) -> tuple:
    """The qubits and classical bits of a block or node."""
    return item.qargs if isinstance(item, _Block) else (*item.qargs, *item.cargs)


class _Times:
    """When each wire is free behind the items of a list: a block takes its cost, all else no time.

    ``ready[i]`` are the times at which the wires of item ``i`` are free in front of it, ``free``
    those at which the wires are free behind the last item. ``cost`` is a function of the Weyl
    coordinates of a block.
    """

    def __init__(self, cost: Callable):
        self.cost, self.free, self.ready = cost, {}, []

    def _follow(self, items: list, free: dict) -> list[tuple]:
        """Let ``items`` follow each other from the times ``free``, which become those behind them.

        Returns for each item the times at which its wires are free in front of it.
        """
        ready = []
        for item in items:
            wires = _wires(item)
            ready.append(tuple(free.get(wire, 0.0) for wire in wires))
            end = max(ready[-1], default=0.0)
            if isinstance(item, _Block):
                if item.cost is None:
                    item.cost = float(self.cost(weyl_coordinates(item.matrix)))
                end += item.cost
            free.update(dict.fromkeys(wires, end))
        return ready

    def append(self, item) -> None:
        """Count an item that was appended to the list."""
        self.ready += self._follow([item], self.free)

    def replace(self, items: list, position: int, window: list, block: _Block | None = None) -> bool:
        """Count ``window`` in place of the items from ``position`` on, and tell whether this was done.

        ``block`` is a block that ``window`` holds merged into another one. It is then counted only
        if no wire is free later than behind the items with ``block`` appended as it is.
        """
        free = {}  # when the wires of these items are free in front of them
        for item, ready in zip(items[position:], self.ready[position:], strict=True):
            for wire, time in zip(_wires(item), ready, strict=True):
                free.setdefault(wire, time)
        latest = {wire: self.free[wire] for wire in free}
        ready = self._follow(window, free)
        if block is not None:
            self._follow([block], latest)
            if any(time > latest[wire] * (1 + _SLACK) for wire, time in free.items()):
                return False
        self.ready[position:] = ready
        self.free.update(free)
        return True


def _meet(window: list, between: list[int], block: _Block) -> list | None:
    """``window`` with ``block``, which follows it, merged into its first block on the same pair.

    ``between`` are the positions of the blocks that share one qubit with the pair, latest first.
    The new block passes the later ones of them and the first block the others; None if one of
    them lets neither pass. ``window`` is changed in either case.
    """
    earlier, moved = window[0], block  # the two blocks, as what they become in passing the others
    passed = 0
    for i in between:
        result = _exchange(window[i], moved)
        if result is None:
            break
        moved, window[i] = result
        passed += 1
    for i in reversed(between[passed:]):
        result = _exchange(earlier, window[i])
        if result is None:
            return None
        window[i], earlier = result

    merged = earlier.then(moved)
    if passed == len(between):
        window[0] = merged
        return window
    del window[0]  # the positions behind it are one lower now
    if passed:
        window.insert(between[passed], merged)  # behind the last block that the earlier one passed
    else:
        window.append(merged)
    return window


def _append_block(items: list, block: _Block, reach: str = "all", times: _Times | None = None) -> None:
    """Append a block, or merge it with the last block on the same pair if the two can meet.

    They can if the blocks between them, which share one qubit with the pair, let them pass, see
    :func:`_meet`. Neighbors always merge. Of the others, ``reach`` tells which do: ``"all"``,
    ``"swaps"`` for only a SWAP and another block, or ``"neighbors"`` for none. With ``times``,
    which has to hold the times of ``items``, they merge only if that delays no wire.
    """
    pair = set(block.qargs)
    between = []  # positions of the blocks that share one qubit with the pair, latest first
    window = None  # the items from the earlier block on, with the new block merged into it
    for position in range(len(items) - 1, -1, -1):
        item = items[position]
        if pair.isdisjoint(item.qargs):
            continue
        if not isinstance(item, _Block):
            break
        if set(item.qargs) != pair:
            between.append(position)
            continue
        if not between or reach == "all" or (reach == "swaps" and (item.is_swap or block.is_swap)):
            window = _meet(items[position:], [i - position for i in between], block)
        break
    held = block if between else None  # neighbors merge in any case
    if window is None or (times is not None and not times.replace(items, position, window, held)):
        items.append(block)
    else:
        items[position:] = window


def _append_local(items: list, node: DAGOpNode) -> None:
    """Append a single-qubit gate, or multiply it into the last block on its qubit."""
    (qubit,) = node.qargs
    for i in range(len(items) - 1, -1, -1):
        if qubit in items[i].qargs:
            if isinstance(items[i], _Block):
                items[i] = items[i].dressed(qubit, Operator(node.op).data)
                return
            break
    items.append(node)


def _sweep(previous: list, reach: str, cost: Callable | None = None) -> list:
    """The items of a list with its blocks merged as far as ``reach`` tells, in one pass.

    With ``cost``, two blocks that are not neighbors merge only if that delays no wire.
    """
    items: list[_Block | DAGOpNode] = []
    times = None if cost is None else _Times(cost)
    for item in previous:
        if isinstance(item, _Block):
            _append_block(items, item, reach, times)
        elif isinstance(item.op, Gate) and not item.op.is_parameterized() and len(item.qargs) == 1:
            _append_local(items, item)
        else:
            items.append(item)
        if times is not None and len(times.ready) < len(items):
            times.append(items[-1])
    return items


def _merge(dag: DAGCircuit, swaps_only: bool, cost: Callable | None = None) -> DAGCircuit:
    """``dag`` with its two-qubit gates merged; they become ``UnitaryGate`` s.

    With ``cost``, the time of a gate as a function of its Weyl coordinates, no qubit is free
    later than in ``dag`` with its neighbors merged.
    """
    items: list[_Block | DAGOpNode] = []
    for node in dag.topological_op_nodes():
        if isinstance(node.op, Gate) and not node.op.is_parameterized() and len(node.qargs) == 2:
            # Qiskit: the first tensor factor is the second qubit
            items.append(_Block(node.qargs[::-1], Operator(node.op).data))
        else:
            items.append(node)

    if cost is not None:  # the neighbors first: this is what the other merges are held against
        items = _sweep(items, "neighbors")
    size = None
    while size != len(items):  # merging two blocks can make others neighbors
        size, items = len(items), _sweep(items, "swaps" if swaps_only else "all", cost)

    result = dag.copy_empty_like()
    for item in items:
        if isinstance(item, _Block):
            result.apply_operation_back(UnitaryGate(item.matrix), item.qargs[::-1])
        else:
            result.apply_operation_back(item.op, item.qargs, item.cargs)
    return result


class ConsolidateCommuting(TransformationPass):
    """Merge two-qubit gates on the same pair of qubits, neighbors or not.

    Two gates merge if all gates between them commute with one of the two, or the earlier ones
    with the first gate and the later ones with the second. All two-qubit gates become
    ``UnitaryGate`` s that contain the single-qubit gates behind them; a synthesis pass such as
    :class:`~cartanq.transforms.rebase.CanonicalSynthesis` has to follow. Nothing moves past other
    operations, e.g. barriers, measurements and larger gates, and no gate leaves its qubits.

    Parameters
    ----------
    cost:
        Time of a two-qubit gate as a function of its Weyl coordinates in radians, as for
        :func:`~cartanq.utils.circuit_cost`: a :class:`~cartanq.synthesis.SynthesisCost` for the
        gate set that the result will be synthesized over, or :meth:`cartanq.AshN.duration`. By
        default every two-qubit gate takes one unit, as it does over canonical gates.
    allow_deeper:
        Whether two gates that are not neighbors merge also where that delays a qubit. By default
        they merge only if no qubit is then free later than before, so that no path through the
        circuit takes longer than with only the neighbors merged; ``cost`` is not used otherwise.
    """

    def __init__(self, cost: Callable | None = None, allow_deeper: bool = False):
        super().__init__()
        self.cost = None if allow_deeper else cost or _count

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        return _merge(dag, swaps_only=False, cost=self.cost)


class AbsorbSwaps(TransformationPass):
    """Merge neighboring two-qubit gates on the same pair, and SWAPs also past commuting gates.

    This is :class:`ConsolidateCommuting` with ``allow_deeper`` and without the merges of two gates
    that are not neighbors and of which neither is a SWAP; the result has the same form.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        return _merge(dag, swaps_only=True)


def _merging_passes(merge: TransformationPass) -> list:
    """A merging pass and the passes that turn its result into canonical and ``u`` gates."""
    return [merge, CanonicalSynthesis(), *_single_qubit_passes()]


def consolidate_commuting(
    circuit: QuantumCircuit, cost: Callable | None = None, allow_deeper: bool = False
) -> QuantumCircuit:
    """Merge the two-qubit gates of a circuit that are, or can become, neighbors on the same pair.

    The result has canonical gates in the Weyl chamber and ``u`` gates, acts on the same pairs of
    qubits and is the same unitary, global phase included. Besides what
    :func:`~cartanq.transforms.rebase.rebase_to_canonical` merges, two gates on the same pair are
    merged if the gates between them commute with them, see :class:`ConsolidateCommuting`.

    Compared with the result of ``rebase_to_canonical``, no qubit is free later, so that the
    circuit has neither more two-qubit gates nor more depth in them. This holds in the time that
    ``cost`` gives every gate if the cost of a product is at most that of its factors, as for the
    numbers of gates of a gate set and the durations of time-optimal pulses.

    Parameters
    ----------
    cost:
        Time of a two-qubit gate as a function of its Weyl coordinates in radians; one unit for
        every gate by default. Pass the cost of the gates that the result will be synthesized
        over, e.g. ``SynthesisCost([CXGate()], [1.0])`` in front of
        :func:`~cartanq.transforms.rebase.rebase_to_cx`: a merged gate can take as many CX gates
        as its two parts together.
    allow_deeper:
        Whether to merge also where that delays a qubit: fewer gates, on paths that may be much
        longer. This then includes what :func:`absorb_swaps` does with the SWAPs of a routed
        circuit.

    Examples
    --------
    The last gate passes the CZ gate and merges with the first one. Over CX gates the merged gate
    takes two of them, for which the CZ gate and with it qubit 2 would have to wait:

    >>> from qiskit import QuantumCircuit
    >>> from qiskit.circuit.library import CXGate
    >>> from cartanq.synthesis import SynthesisCost
    >>> circuit = QuantumCircuit(3)
    >>> _ = circuit.cx(0, 1), circuit.cz(1, 2), circuit.cx(1, 0)
    >>> consolidate_commuting(circuit).num_nonlocal_gates()
    2
    >>> cost = SynthesisCost([CXGate()], [1.0])
    >>> consolidate_commuting(circuit, cost).num_nonlocal_gates()
    3
    >>> consolidate_commuting(circuit, cost, allow_deeper=True).num_nonlocal_gates()
    2
    """
    merge = ConsolidateCommuting(cost, allow_deeper)
    return _run_passes(circuit, passes.Unroll3qOrMore(), *_merging_passes(merge))


def absorb_swaps(circuit: QuantumCircuit) -> QuantumCircuit:
    """Merge the SWAPs of a circuit, e.g. a routed one, into its other two-qubit gates.

    The result has canonical gates in the Weyl chamber and ``u`` gates, acts on the same pairs of
    qubits and is the same unitary, global phase included. Besides what
    :func:`~cartanq.transforms.rebase.rebase_to_canonical` merges, a SWAP and another gate on the
    same pair are merged if all gates between them commute with the latter.
    """
    return _run_passes(circuit, passes.Unroll3qOrMore(), *_merging_passes(AbsorbSwaps()))
