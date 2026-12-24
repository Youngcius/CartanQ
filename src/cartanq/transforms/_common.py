"""What the transforms of this subpackage share.

* Two-qubit gates as blocks, the rule by which two of them that share a qubit commute, and the
  cost of a gate when every gate counts as one. The merging passes of
  :mod:`cartanq.transforms.optimize.commuting` go by them, and so does the cost model of routing
  in :mod:`cartanq.transforms.mapping`, which has to tell beforehand what those passes will merge.
* Passes and lists of passes that several transforms run, and :func:`run_passes`, which keeps the
  layout of a routed circuit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import UGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import CouplingMap, PassManager, TransformationPass, passes

from ..linalg import I2, SWAP, KAKDecomposition, X, canonical_decompose, u_angles

ATOL = 1e-12


@dataclass(eq=False)
class Block:
    """A two-qubit unitary; the first tensor factor is ``qargs[0]``.

    ``cost`` is the time that the block takes. The merging passes fill it in where it is needed,
    and single-qubit gates do not change it.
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
        return np.abs(np.abs(self.kak.coordinates) - np.pi / 4).max() <= ATOL

    @property
    def is_rotation(self) -> bool:
        """Whether this is ``exp(-iθ P⊗Q)`` up to single-qubit gates."""
        return np.abs(self.kak.coordinates[1:]).max() <= ATOL

    def rotation(self, qubit) -> tuple[np.ndarray, np.ndarray]:
        """Axis on ``qubit`` of a block that is a rotation, and the single-qubit gate after it."""
        kak = self.kak
        a, b = (kak.a1, kak.b1) if qubit == self.qargs[0] else (kak.a2, kak.b2)
        return b.conj().T @ X @ b, a @ b

    def dressed(self, qubit, after: np.ndarray, before: np.ndarray = I2) -> Block:
        """The block between two single-qubit gates on ``qubit``."""
        if qubit == self.qargs[0]:
            return Block(self.qargs, np.kron(after, I2) @ self.matrix @ np.kron(before, I2), self.cost)
        return Block(self.qargs, np.kron(I2, after) @ self.matrix @ np.kron(I2, before), self.cost)

    def then(self, other: Block) -> Block:
        """One block for this one followed by another one on the same pair."""
        matrix = other.matrix if other.qargs == self.qargs else SWAP @ other.matrix @ SWAP
        return Block(self.qargs, matrix @ self.matrix)


def rotations_commute(axis: np.ndarray, sine: float, other_axis: np.ndarray, other_sine: float) -> bool:
    """Whether two rotations ``exp(-iθ P⊗Q)`` that share one qubit commute.

    ``axis`` and ``other_axis`` are their axes on that qubit, ``sine`` and ``other_sine`` the sines
    of their angles: the commutator of the gates is that of the axes times the two sines. Routing
    tells by the same rule which SWAPs will merge.
    """
    commutator = np.abs(axis @ other_axis - other_axis @ axis).max()
    return abs(sine * other_sine) * commutator <= ATOL


def unit_cost(coordinates: np.ndarray) -> np.ndarray:
    """The cost of two-qubit gates when each one that is not local counts as one.

    ``coordinates`` are Weyl coordinates of shape ``(..., 3)`` in radians.
    """
    return (np.abs(coordinates).max(axis=-1) > ATOL).astype(float)


def run_passes(circuit: QuantumCircuit, *tasks) -> QuantumCircuit:
    """Run passes that leave the qubits in place, and keep the layout of a routed circuit.

    ``PassManager.run`` drops the layout, without which ``Operator.from_circuit`` and the like no
    longer know which physical qubit holds which qubit of the original circuit.
    """
    result = PassManager(list(tasks)).run(circuit)
    result._layout = circuit._layout
    return result


class StableAngles(TransformationPass):
    """Give every ``u`` gate the angles of :func:`~cartanq.linalg.u_angles`.

    Qiskit's ``Optimize1qGatesDecomposition`` leaves to round-off what a gate does not determine
    and keeps gates that are the identity up to round-off, so that circuits that differ by
    round-off would not come out equal.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        for node in dag.named_nodes("u"):
            if node.op.is_parameterized():
                continue
            theta, phi, lam, phase = u_angles(node.op.to_matrix())
            if theta == 0.0 and lam == 0.0:
                dag.remove_op_node(node)
            elif (theta, phi, lam) != tuple(node.op.params):
                dag.substitute_node(node, UGate(theta, phi, lam), inplace=True)
            dag.global_phase += phase
        return dag


def single_qubit_passes() -> list:
    """Passes that merge single-qubit gates into ``u`` gates with stable angles."""
    return [passes.Optimize1qGatesDecomposition(basis=["u"]), StableAngles()]


def consolidation_passes() -> list:
    """Passes that leave one gate per run of gates on the same pair of qubits."""
    return [
        passes.Unroll3qOrMore(),
        passes.Collect2qBlocks(),
        passes.ConsolidateBlocks(force_consolidate=True),
    ]


def block_passes(synthesis: TransformationPass) -> list:
    """The passes of a rebase: one gate per block of gates on two qubits, then its synthesis."""
    return [*consolidation_passes(), synthesis, *single_qubit_passes()]


def connected(coupling_map: CouplingMap, qubits: list[int]) -> tuple:
    """The pairs of three qubits, by their position, that a device connects."""
    return tuple((a, b) for a, b in combinations(range(3), 2) if coupling_map.distance(qubits[a], qubits[b]) == 1)
