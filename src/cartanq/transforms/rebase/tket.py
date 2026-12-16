"""Rebase and optimization through TKET.

The functions need the optional package pytket: ``pip install 'cartanq[tket]'``. It is imported when
they are called, so that the rest of :mod:`cartanq.transforms.rebase` works without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from qiskit import QuantumCircuit

from ...utils.circuit import qiskit_to_tket, tket_to_qiskit

if TYPE_CHECKING:
    import pytket

__all__ = ["logical_optimize", "rebase_to_tk2"]

Circuit = TypeVar("Circuit", "pytket.Circuit", QuantumCircuit)


def _apply_passes(circuit: Circuit, *passes) -> Circuit:
    """Apply TKET passes to a copy of a circuit of either package."""
    import pytket

    if isinstance(circuit, QuantumCircuit):
        result = tket_to_qiskit(_apply_passes(qiskit_to_tket(circuit), *passes))
        result._layout = circuit._layout  # the passes leave the qubits in place
        return result
    if not isinstance(circuit, pytket.Circuit):
        raise TypeError(f"expected a Qiskit or TKET circuit, got {type(circuit).__name__}")
    circuit = circuit.copy()
    for tket_pass in passes:
        tket_pass.apply(circuit)
    return circuit


def logical_optimize(circuit: Circuit) -> Circuit:
    """Optimize a circuit with TKET; the result has CX and ``u`` (TK1) gates.

    Takes and returns a circuit of either Qiskit or TKET.
    """
    from pytket.passes import DecomposeBoxes, FullPeepholeOptimise

    return _apply_passes(circuit, DecomposeBoxes(), FullPeepholeOptimise(allow_swaps=False))


def rebase_to_tk2(circuit: Circuit, optimize: bool = True) -> Circuit:
    """Rebase a circuit to canonical (TK2) and ``u`` (TK1) gates with TKET.

    Takes and returns a circuit of either Qiskit or TKET. Without ``optimize`` successive TK2 gates
    on the same pair of qubits may remain. Clifford circuits keep Clifford single-qubit gates,
    which :func:`~cartanq.transforms.rebase.synthesize_clifford_circuit` relies on.
    """
    from pytket import OpType
    from pytket.passes import DecomposeBoxes, FullPeepholeOptimise, SynthesiseTK

    passes = [DecomposeBoxes(), SynthesiseTK()]
    if optimize:
        passes.insert(1, FullPeepholeOptimise(allow_swaps=False, target_2qb_gate=OpType.TK2))
    return _apply_passes(circuit, *passes)
