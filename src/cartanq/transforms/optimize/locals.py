"""Move single-qubit gates through the two-qubit gates that let them pass.

Single-qubit gates ``s⊗t`` in front of a two-qubit gate ``G`` are the same as ``s'⊗t'`` behind
it if ``G (s⊗t) G† = s'⊗t'``. Which gates pass depends on ``G`` alone: the Pauli pairs XX, YY and
ZZ pass every canonical gate, an X rotation on either qubit passes ``Can(a, 0, 0)``, a Z rotation
passes an iSWAP to the other qubit, and everything passes a SWAP. This is the freedom that is left
in ``G = (a1⊗a2) Can (b1⊗b2)`` once the canonical gate is fixed, and what synthesis makes of it
is arbitrary. Here it is used to make single-qubit gates meet and vanish.

The two-qubit gates stay as they are, so that a routed circuit stays routed.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import TransformationPass

from ...linalg import I2
from ..rebase.isa import _run_passes, _single_qubit_passes

__all__ = ["OptimizeLocals", "optimize_locals"]

_ATOL = 1e-12


def _trivial(gate: np.ndarray) -> bool:
    """Whether a single-qubit gate is the identity up to a phase."""
    return np.abs(gate - gate[0, 0] * I2).max() <= _ATOL


def _factors(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """``(s, t)`` with ``s⊗t`` the given unitary, or None if it is not such a product."""
    parts = matrix.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)  # vec(s) vec(t)ᵀ
    u, values, vh = np.linalg.svd(parts)
    if values[1] > _ATOL * values[0]:
        return None
    scale = np.sqrt(values[0])
    return scale * u[:, 0].reshape(2, 2), scale * vh[0].reshape(2, 2)


class _Sites:
    """The single-qubit gates of a circuit, gathered between its other operations.

    ``gates[i]`` is the product of the single-qubit gates at one such place. ``around`` has for
    every two-qubit gate its matrix and the places in front of it and behind it, for both qubits
    in the order of the tensor factors.
    """

    def __init__(self, gates: list[np.ndarray], around: list[tuple]):
        self.gates = list(gates)
        self.around = around

    def count(self) -> int:
        """Number of places that hold a gate other than the identity."""
        return sum(not _trivial(gate) for gate in self.gates)

    def sweep(self, forward: bool) -> None:
        """Move single-qubit gates through each two-qubit gate in turn, in or against time.

        They move if no more of the four places around the gate are then taken, forward, and only
        if fewer are, backward: gates first travel as far as they can, then return to where they
        vanish.
        """
        for matrix, front, back in self.around if forward else reversed(self.around):
            source = front if forward else back
            through = matrix if forward else matrix.conj().T
            taken = sum(not _trivial(self.gates[i]) for i in front + back)
            best = None
            for both in ((True, True), (True, False), (False, True)):
                part = [self.gates[i] if use else I2 for i, use in zip(source, both)]
                if any(use and _trivial(gate) for use, gate in zip(both, part)):
                    continue
                passed = _factors(through @ np.kron(*part) @ through.conj().T)
                if passed is None:
                    continue
                values = {}
                for i, j, gone, come in zip(front, back, part, passed):
                    if forward:
                        values[i] = gone.conj().T @ self.gates[i]
                        values[j] = self.gates[j] @ come
                    else:
                        values[i] = come @ self.gates[i]
                        values[j] = self.gates[j] @ gone.conj().T
                left = sum(not _trivial(gate) for gate in values.values())
                if best is None or left < best[0]:
                    best = left, values
            if best is not None and (best[0] <= taken if forward else best[0] < taken):
                for i, gate in best[1].items():
                    self.gates[i] = gate


class OptimizeLocals(TransformationPass):
    """Move single-qubit gates through two-qubit gates to where they merge or vanish.

    The single-qubit gates on both qubits in front of a two-qubit gate ``G``, or those on one of
    them, move behind it if ``G (s⊗t) G†`` is again a pair of single-qubit gates, and likewise
    from behind it to the front. A gate moves only if this does not leave more single-qubit gates
    around ``G``, so that their number never grows. The two-qubit gates and their order on every
    qubit stay; the single-qubit gates become ``UnitaryGate`` s. Nothing moves past other
    operations, e.g. barriers, measurements, larger gates and gates with unbound parameters.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        gates: list[np.ndarray] = []
        open_site: dict = {}  # the place on each qubit that still takes single-qubit gates
        entries = []  # every other operation and the places in front of it
        around = []

        def site(qubit) -> int:
            if qubit not in open_site:
                open_site[qubit] = len(gates)
                gates.append(I2)
            return open_site[qubit]

        for node in dag.topological_op_nodes():
            fixed = isinstance(node.op, Gate) and not node.op.is_parameterized()
            if fixed and len(node.qargs) == 1:
                i = site(node.qargs[0])
                gates[i] = Operator(node.op).data @ gates[i]
                continue
            front = [site(qubit) for qubit in node.qargs]
            for qubit in node.qargs:
                del open_site[qubit]
            entries.append((node, front))
            if fixed and len(node.qargs) == 2:  # Qiskit: the first factor is the second qubit
                back = [site(qubit) for qubit in node.qargs]
                around.append((Operator(node.op).data, front[::-1], back[::-1]))

        candidates = []
        for order in ((True, False), (False, True)):
            sites = _Sites(gates, around)
            for forward in order:
                sites.sweep(forward)
            candidates.append(sites)
        gates = min(candidates, key=_Sites.count).gates

        result = dag.copy_empty_like()

        def place(i: int, qubit) -> None:
            if _trivial(gates[i]):
                result.global_phase += float(np.angle(gates[i][0, 0]))
            else:
                result.apply_operation_back(UnitaryGate(gates[i]), [qubit])

        for node, front in entries:
            for i, qubit in zip(front, node.qargs):
                place(i, qubit)
            result.apply_operation_back(node.op, node.qargs, node.cargs)
        for qubit, i in open_site.items():
            place(i, qubit)
        return result


def optimize_locals(circuit: QuantumCircuit) -> QuantumCircuit:
    """Reduce the single-qubit gates of a circuit by moving them through its two-qubit gates.

    The result has the same two-qubit gates on the same qubits, ``u`` gates for the single-qubit
    gates, and is the same unitary, global phase included; see :class:`OptimizeLocals`. The gain is
    largest behind :func:`consolidate_commuting` or
    :func:`~cartanq.transforms.rebase.rebase_to_canonical`, whose single-qubit gates around a
    canonical gate are one choice out of many.
    """
    return _run_passes(circuit, OptimizeLocals(), *_single_qubit_passes())
