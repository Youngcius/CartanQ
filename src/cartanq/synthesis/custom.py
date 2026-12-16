"""Synthesis of two-qubit unitaries with an arbitrary set of two-qubit gates, through GULPS."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate

from ..utils.weyl import _check_unitary
from ._layers import layered_circuit, refine, split_circuit

__all__ = ["two_qubit_unitary_to_custom_circuit"]


def two_qubit_unitary_to_custom_circuit(
    unitary: np.ndarray,
    gate_set: list[Gate],
    costs: list[float],
    names: list[str] | None = None,
) -> QuantumCircuit:
    """Synthesize a two-qubit unitary into the cheapest sequence over ``gate_set`` and ``u`` gates.

    Needs version 0.3 of the optional package `gulps <https://github.com/evmckinney9/gulps>`_. The
    single-qubit gates it finds are refined afterwards, because its own tolerance is about 1e-5 for
    targets on the boundary of the region that the sequence can reach.

    Parameters
    ----------
    unitary:
        A 4x4 unitary matrix whose first tensor factor is qubit 0 of the circuit, so that
        ``Operator(circuit.reverse_bits())`` is ``unitary``, global phase included.
    gate_set, costs, names:
        The two-qubit gates available, their costs and, optionally, their names.
    """
    try:
        from gulps import GulpsDecomposer
    except ImportError as error:
        raise ImportError(
            "synthesis over a custom gate set needs GULPS 0.3: pip install 'cartanq[gulps]'"
        ) from error

    unitary = _check_unitary(unitary)
    decomposer = GulpsDecomposer(gate_set=gate_set, costs=costs, names=names)
    layers, gates = split_circuit(decomposer(unitary).reverse_bits())
    return layered_circuit(unitary, refine(unitary, layers, gates), gates)
