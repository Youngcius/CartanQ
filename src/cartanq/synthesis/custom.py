"""Synthesis of two-qubit unitaries with an arbitrary set of two-qubit gates, through GULPS."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator

from ..utils.weyl import _check_unitary
from ._layers import layered_circuit, split_circuit

__all__ = ["two_qubit_unitary_to_custom_circuit"]


def two_qubit_unitary_to_custom_circuit(
    unitary: np.ndarray,
    gate_set: list[Gate],
    costs: list[float],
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
        The two-qubit gates available and their costs.
    names:
        Names for the gates in the circuit, for example to tell RZZ gates with different angles
        apart. A named gate has no parameters and is defined by the gate it stands for.
    """
    unitary = _check_unitary(unitary)
    decomposer = _gulps_decomposer(gate_set, costs)
    chosen = [int(gate.label) for gate in decomposer.select(unitary)[1]]
    layers, placed = split_circuit(decomposer(unitary).reverse_bits())
    if names is not None:
        gate_set = [_named(gate, name) for gate, name in zip(gate_set, names, strict=True)]
    gates = [(gate_set[i], qubits) for i, (_, qubits) in zip(chosen, placed, strict=True)]
    return layered_circuit(unitary, layers, gates)


def _gulps_decomposer(gate_set: list[Gate], costs: list[float]):
    """GULPS decomposer whose gates carry their position in ``gate_set`` as label."""
    try:
        from gulps.decomposition import GulpsDecomposer
    except ImportError as error:
        raise ImportError("this gate set needs GULPS 0.4: pip install 'cartanq[gulps]'") from error

    # GULPS accepts Qiskit's standard gates and matrices only.
    matrices = [UnitaryGate(Operator(gate), label=str(i)) for i, gate in enumerate(gate_set)]
    return GulpsDecomposer(matrices, costs)


def _named(gate: Gate, name: str) -> Gate:
    """A gate called ``name`` that does the same as ``gate``.

    Setting ``gate.name`` is not enough: Qiskit goes on counting a standard gate by its own name.
    """
    circuit = QuantumCircuit(2, name=name)
    circuit.append(gate, [0, 1])
    return circuit.to_gate()
