"""Absorb SWAP gates into the two-qubit gates next to them.

A SWAP and a canonical gate on the same pair of qubits are together one canonical gate, the mirror
gate of the latter. They need not be neighbors: a gate can first move past gates that commute with
it. This is the merging of :mod:`~cartanq.transforms.optimize.commuting`, of which only the cases
with a SWAP are used: what routing costs is then apart from what merging other gates saves.
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import TransformationPass, passes

from ..optimize.commuting import _merge
from ..rebase.isa import CanonicalSynthesis, _run_passes

__all__ = ["AbsorbSwaps", "absorb_swaps"]


class AbsorbSwaps(TransformationPass):
    """Merge neighboring two-qubit gates on the same pair, and SWAPs also past commuting gates.

    All two-qubit gates become ``UnitaryGate`` s that contain the single-qubit gates behind them; a
    synthesis pass such as :class:`~cartanq.transforms.rebase.CanonicalSynthesis` has to follow.
    Nothing moves past other operations, e.g. barriers, measurements and larger gates.
    """

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        return _merge(dag, swaps_only=True)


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
