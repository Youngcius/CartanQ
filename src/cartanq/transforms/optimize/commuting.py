"""Merge two-qubit gates on the same pair of qubits, also past gates that commute.

Two gates on the same pair of qubits are together one two-qubit gate, hence one canonical gate.
They need not be neighbors: one of them can first move past the gates between them that commute
with it. Two gates that share one qubit commute only if both are, up to single-qubit gates,
rotations ``exp(-iθ P⊗Q)`` with the same axis on the shared qubit (arXiv:2511.04608).
Single-qubit gates do not stand in the way, they only turn these axes.

:class:`AbsorbSwaps` merges only where one of the two gates is a SWAP. These are the merges that
routing counts on, see :mod:`cartanq.transforms.mapping`: what routing costs is then apart from
what merging other gates saves.

No gate leaves its pair of qubits, so that a routed circuit stays routed. The reasons are in
``docs/canonical_optimization.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.quantum_info import Operator
from qiskit.transpiler import TransformationPass, passes

from ...utils.linalg import I2, SWAP, X
from ...utils.weyl import KAKDecomposition, canonical_decompose
from ..rebase.isa import CanonicalSynthesis, _run_passes, _single_qubit_passes

__all__ = ["AbsorbSwaps", "MergeCommuting", "absorb_swaps", "merge_commuting"]

_ATOL = 1e-12


@dataclass(frozen=True, eq=False)
class _Block:
    """A two-qubit unitary; the first tensor factor is ``qargs[0]``."""

    qargs: tuple
    matrix: np.ndarray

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
            return _Block(self.qargs, np.kron(after, I2) @ self.matrix @ np.kron(before, I2))
        return _Block(self.qargs, np.kron(I2, after) @ self.matrix @ np.kron(I2, before))

    def then(self, other: _Block) -> _Block:
        """One block for this one followed by another one on the same pair."""
        matrix = other.matrix if other.qargs == self.qargs else SWAP @ other.matrix @ SWAP
        return _Block(self.qargs, matrix @ self.matrix)


def _rotations_commute(
    axis: np.ndarray, sine: float, other_axis: np.ndarray, other_sine: float
) -> bool:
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


def _append_block(items: list, block: _Block, swaps_only: bool = False) -> None:
    """Append a block, or merge it with the last block on the same pair if the two can meet.

    They can if the blocks between them, which share one qubit with the pair, let them pass: the
    new block passes the later ones, and the earlier block the others. With ``swaps_only`` only a
    SWAP and another block meet in this way. Neighbors always merge.
    """
    pair = set(block.qargs)
    between = []  # positions of the blocks that share one qubit with the pair, latest first
    earlier = None
    for position in range(len(items) - 1, -1, -1):
        item = items[position]
        if pair.isdisjoint(item.qargs):
            continue
        if not isinstance(item, _Block):
            break
        if set(item.qargs) == pair:
            earlier = item
            break
        between.append(position)
    if earlier is None or between and swaps_only and not (earlier.is_swap or block.is_swap):
        items.append(block)
        return

    moved, exchanged = block, {}  # the new block in front of those it passes, and what they become
    passed = 0
    for i in between:
        result = _exchange(items[i], moved)
        if result is None:
            break
        moved, exchanged[i] = result
        passed += 1
    for i in reversed(between[passed:]):  # the earlier block passes the others
        result = _exchange(earlier, items[i])
        if result is None:
            items.append(block)
            return
        exchanged[i], earlier = result

    for i, other in exchanged.items():
        items[i] = other
    merged = earlier.then(moved)
    if passed == len(between):
        items[position] = merged
        return
    del items[position]  # the positions behind it are one lower now
    if passed:
        items.insert(between[passed], merged)  # behind the last block that the earlier one passed
    else:
        items.append(merged)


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


def _merge(dag: DAGCircuit, swaps_only: bool) -> DAGCircuit:
    """``dag`` with its two-qubit gates merged; they become ``UnitaryGate`` s."""
    items: list[_Block | DAGOpNode] = []
    for node in dag.topological_op_nodes():
        if isinstance(node.op, Gate) and not node.op.is_parameterized():
            if len(node.qargs) == 1:
                _append_local(items, node)
                continue
            if len(node.qargs) == 2:  # Qiskit: the first tensor factor is the second qubit
                block = _Block(node.qargs[::-1], Operator(node.op).data)
                _append_block(items, block, swaps_only)
                continue
        items.append(node)

    size = None
    while size != len(items):  # merging two blocks can make others neighbors
        size, previous, items = len(items), items, []
        for item in previous:
            if isinstance(item, _Block):
                _append_block(items, item, swaps_only)
            else:
                items.append(item)

    result = dag.copy_empty_like()
    for item in items:
        if isinstance(item, _Block):
            result.apply_operation_back(UnitaryGate(item.matrix), item.qargs[::-1])
        else:
            result.apply_operation_back(item.op, item.qargs, item.cargs)
    return result


class MergeCommuting(TransformationPass):
    """Merge two-qubit gates on the same pair of qubits, neighbors or not.

    Two gates merge if all gates between them commute with one of the two, or the earlier ones
    with the first gate and the later ones with the second. All two-qubit gates become
    ``UnitaryGate`` s that contain the single-qubit gates behind them; a synthesis pass such as
    :class:`~cartanq.transforms.rebase.CanonicalSynthesis` has to follow. Nothing moves past other
    operations, e.g. barriers, measurements and larger gates, and no gate leaves its qubits.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        return _merge(dag, swaps_only=False)


class AbsorbSwaps(TransformationPass):
    """Merge neighboring two-qubit gates on the same pair, and SWAPs also past commuting gates.

    This is :class:`MergeCommuting` without the merges of two gates that are not neighbors and of
    which neither is a SWAP. All two-qubit gates become ``UnitaryGate`` s that contain the
    single-qubit gates behind them; a synthesis pass such as
    :class:`~cartanq.transforms.rebase.CanonicalSynthesis` has to follow. Nothing moves past other
    operations, e.g. barriers, measurements and larger gates.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        return _merge(dag, swaps_only=True)


def _merging_passes(merge: TransformationPass) -> list:
    """A merging pass and the passes that turn its result into canonical and ``u`` gates."""
    return [merge, CanonicalSynthesis(), *_single_qubit_passes()]


def merge_commuting(qc: QuantumCircuit) -> QuantumCircuit:
    """Merge the two-qubit gates of a circuit that are, or can become, neighbors on the same pair.

    The result has canonical gates in the Weyl chamber and ``u`` gates, acts on the same pairs of
    qubits and is the same unitary, global phase included. Besides what
    :func:`~cartanq.transforms.rebase.rebase_to_canonical` merges, two gates on the same pair are
    merged if the gates between them commute with them, see :class:`MergeCommuting`. This includes
    what :func:`absorb_swaps` does with the SWAPs of a routed circuit.
    The summed cost of the gates does not grow if the cost of a product is at most that of its
    factors, as for the duration of time-optimal pulses; the longest path may grow a little.
    """
    return _run_passes(qc, passes.Unroll3qOrMore(), *_merging_passes(MergeCommuting()))


def absorb_swaps(qc: QuantumCircuit) -> QuantumCircuit:
    """Merge the SWAPs of a circuit, e.g. a routed one, into its other two-qubit gates.

    The result has canonical gates in the Weyl chamber and ``u`` gates, acts on the same pairs of
    qubits and is the same unitary, global phase included. Besides what
    :func:`~cartanq.transforms.rebase.rebase_to_canonical` merges, a SWAP and another gate on the
    same pair are merged if all gates between them commute with the latter.
    """
    return _run_passes(qc, passes.Unroll3qOrMore(), *_merging_passes(AbsorbSwaps()))
