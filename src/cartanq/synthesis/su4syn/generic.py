"""Synthesis of two-qubit unitaries with an arbitrary set of two-qubit gates, through GULPS."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate

from ...linalg import check_unitary
from .._gate_set import gate_costs, gulps_decomposer, named
from ._layers import layered_circuit, split_circuit

__all__ = ["synthesize_2q"]


def synthesize_2q(
    unitary: np.ndarray,
    gate_set: list[Gate],
    costs: list[float] | None = None,
    names: list[str] | None = None,
) -> QuantumCircuit:
    """Synthesize a two-qubit unitary into the cheapest sequence over ``gate_set`` and ``u`` gates.

    Needs version 0.4 of the optional package `gulps <https://github.com/evmckinney9/gulps>`_. The
    synthesis is exact: a target that misses the reach of a sequence by more than about 1e-14, for
    example because its angles were rounded to ten digits, gets a costlier sequence.

    Parameters
    ----------
    unitary:
        A 4x4 unitary matrix whose first tensor factor is qubit 0 of the circuit, so that
        ``Operator(circuit.reverse_bits())`` is ``unitary``, global phase included.
    gate_set, costs:
        The two-qubit gates available and their costs. By default 1 each, i.e. the sequence has
        the fewest gates.
    names:
        Names for the gates in the circuit, for example to tell RZZ gates with different angles
        apart. A named gate has no parameters and is defined by the gate it stands for.
    """
    unitary = check_unitary(unitary, 4)
    decomposer = gulps_decomposer(gate_set, gate_costs(gate_set, costs))
    chosen = [int(gate.label) for gate in decomposer.select(unitary)[1]]
    layers, placed = split_circuit(decomposer(unitary).reverse_bits())
    if names is not None:
        gate_set = [named(gate, name) for gate, name in zip(gate_set, names, strict=True)]
    gates = [(gate_set[i], qubits) for i, (_, qubits) in zip(chosen, placed, strict=True)]
    return layered_circuit(unitary, layers, gates)
