"""Absorb SWAP gates into the two-qubit gates next to them.

A SWAP and a canonical gate on the same pair of qubits are together one canonical gate, the mirror
gate of the latter. They need not be neighbors: a gate can first move past gates that commute with
it. Two gates that share one qubit commute only if both are, up to single-qubit gates, rotations
``exp(-iθ P⊗Q)`` with the same axis on the shared qubit (arXiv:2511.04608).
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
from ..rebase.isa import CanonicalSynthesis, _run_passes

__all__ = ["AbsorbSwaps", "absorb_swaps"]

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
    commutator = np.abs(axis @ other_axis - other_axis @ axis).max()
    sines = np.sin(first.kak.coordinates[0]) * np.sin(second.kak.coordinates[0])
    if abs(sines) * commutator > _ATOL:
        return None
    undo = (other_local @ local).conj().T
    return second.dressed(shared, undo, local), first.dressed(shared, other_local)


def _append_block(items: list, block: _Block) -> None:
    """Append a block, or merge it into the last block on the same pair if that is possible."""
    pair = set(block.qargs)
    between = []  # positions of the blocks that share one qubit with the pair, latest first
    moved, exchanged = block, {}  # the block in front of them, and what they become then
    for i in range(len(items) - 1, -1, -1):
        item = items[i]
        if pair.isdisjoint(item.qargs):
            continue
        if not isinstance(item, _Block):
            break
        if set(item.qargs) != pair:
            between.append(i)
            if block.is_swap:  # the earlier block will have to pass
                if not item.is_rotation:
                    break
            else:
                result = _exchange(item, moved)
                if result is None:
                    break
                moved, exchanged[i] = result
            continue

        if not between or item.is_swap and not block.is_swap:
            for j, other in exchanged.items():
                items[j] = other
            items[i] = item.then(moved)
            return
        if not block.is_swap:
            break
        for j in reversed(between):
            result = _exchange(item, items[j])
            if result is None:
                break
            exchanged[j], item = result
        else:
            for j, other in exchanged.items():
                items[j] = other
            del items[i]
            items.append(item.then(block))
            return
        break
    items.append(block)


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


class AbsorbSwaps(TransformationPass):
    """Merge neighboring two-qubit gates on the same pair, and SWAPs also past commuting gates.

    All two-qubit gates become ``UnitaryGate`` s that contain the single-qubit gates behind them; a
    synthesis pass such as :class:`~cartanq.transforms.rebase.CanonicalSynthesis` has to follow.
    Nothing moves past other operations, e.g. barriers, measurements and larger gates.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        items: list[_Block | DAGOpNode] = []
        for node in dag.topological_op_nodes():
            if isinstance(node.op, Gate) and not node.op.is_parameterized():
                if len(node.qargs) == 1:
                    _append_local(items, node)
                    continue
                if len(node.qargs) == 2:  # Qiskit: the first tensor factor is the second qubit
                    _append_block(items, _Block(node.qargs[::-1], Operator(node.op).data))
                    continue
            items.append(node)

        size = None
        while size != len(items):  # merging two blocks can make others neighbors
            size, previous, items = len(items), items, []
            for item in previous:
                _append_block(items, item) if isinstance(item, _Block) else items.append(item)

        result = dag.copy_empty_like()
        for item in items:
            if isinstance(item, _Block):
                result.apply_operation_back(UnitaryGate(item.matrix), item.qargs[::-1])
            else:
                result.apply_operation_back(item.op, item.qargs, item.cargs)
        return result


def absorb_swaps(qc: QuantumCircuit) -> QuantumCircuit:
    """Merge the SWAPs of a circuit, e.g. a routed one, into its other two-qubit gates.

    The result has canonical gates in the Weyl chamber and ``u`` gates, acts on the same pairs of
    qubits and is the same unitary, global phase included. Besides what
    :func:`~cartanq.transforms.rebase.rebase_to_canonical` merges, a SWAP and another gate on the
    same pair are merged if all gates between them commute with the latter.
    """
    return _run_passes(
        qc,
        passes.Unroll3qOrMore(),
        AbsorbSwaps(),
        CanonicalSynthesis(),
        passes.Optimize1qGatesDecomposition(basis=["u"]),
    )
