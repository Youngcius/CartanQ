"""Optimization of a whole circuit through TKET, for circuits before routing.

:func:`logical_optimize` needs the optional package pytket: ``pip install 'cartanq[tket]'``. It is
imported when the function is called, so that the rest of :mod:`cartanq.transforms.optimize` works
without it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from qiskit import QuantumCircuit

from ...utils.circuits import qiskit_to_tket, tket_to_qiskit

if TYPE_CHECKING:
    import pytket

__all__ = ["logical_optimize"]

Circuit = TypeVar("Circuit", "pytket.Circuit", QuantumCircuit)


def _apply_passes(circuit: Circuit, *passes) -> Circuit:
    """Apply TKET passes to a copy of a circuit of either package."""
    import pytket

    if isinstance(circuit, QuantumCircuit):
        result = tket_to_qiskit(_apply_passes(qiskit_to_tket(circuit), *passes))
        result._layout = circuit._layout  # the result is the same unitary on the same qubits
        return result
    if not isinstance(circuit, pytket.Circuit):
        raise TypeError(f"expected a Qiskit or TKET circuit, got {type(circuit).__name__}")
    circuit = circuit.copy()
    for tket_pass in passes:
        tket_pass.apply(circuit)
    return circuit


def logical_optimize(circuit: Circuit, synthesize_tk2: bool = False, allow_swaps: bool = True) -> Circuit:
    """Optimize a circuit with TKET's ``FullPeepholeOptimise``.

    Takes and returns a circuit of either Qiskit or TKET. The optimization also resynthesizes
    sequences of gates on three qubits and may put a gate on a pair of qubits that had none, so it
    is for circuits before routing.

    Parameters
    ----------
    circuit:
        The circuit, which is not modified.
    synthesize_tk2:
        The two-qubit gates of the result: CX by default, canonical gates (TKET's TK2) if true.
        The single-qubit gates are ``u`` (TK1) gates in both cases. With canonical gates, Clifford
        circuits keep Clifford single-qubit gates.
    allow_swaps:
        Whether TKET may exchange two qubits instead of applying gates, as it does by default.
    """
    from pytket import OpType
    from pytket.passes import DecomposeBoxes, FullPeepholeOptimise, SynthesiseTK

    if synthesize_tk2:
        optimization = [
            FullPeepholeOptimise(allow_swaps=allow_swaps, target_2qb_gate=OpType.TK2),
            SynthesiseTK(),
        ]
    else:
        optimization = [FullPeepholeOptimise(allow_swaps=allow_swaps)]
    return _apply_passes(circuit, DecomposeBoxes(), *optimization)
