"""What the synthesis functions and the passes share about a set of two-qubit gates.

The costs of its gates, names for them, its GULPS decomposer, and the gates that a Qiskit
``Target`` has on a pair of qubits.
"""

from __future__ import annotations

from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target


def gate_costs(gate_set: list[Gate], costs: list[float] | None) -> list[float]:
    """The costs of the gates of ``gate_set`` as floats: 1 each unless ``costs`` gives them."""
    costs = [1.0] * len(gate_set) if costs is None else [float(cost) for cost in costs]
    if len(costs) != len(gate_set) or not gate_set:
        raise ValueError("gate_set and costs must have the same, nonzero length")
    return costs


def gulps_decomposer(gate_set: list[Gate], costs: list[float]):
    """GULPS decomposer whose gates carry their position in ``gate_set`` as label."""
    try:
        from gulps.decomposition import GulpsDecomposer
    except ImportError as error:
        raise ImportError("this gate set needs GULPS 0.4: pip install 'cartanq[gulps]'") from error

    # GULPS accepts Qiskit's standard gates and matrices only.
    matrices = [UnitaryGate(Operator(gate), label=str(i)) for i, gate in enumerate(gate_set)]
    return GulpsDecomposer(matrices, costs)


def named(gate: Gate, name: str) -> Gate:
    """A gate called ``name`` that does the same as ``gate``.

    Setting ``gate.name`` is not enough: Qiskit goes on counting a standard gate by its own name.
    """
    circuit = QuantumCircuit(2, name=name)
    circuit.append(gate, [0, 1])
    return circuit.to_gate()


def target_gates(target: Target, qubits: tuple[int, int]) -> tuple[tuple[str, float], ...]:
    """Names and costs of the gates that :meth:`SynthesisCost.from_target` uses."""
    durations: dict[str, float | None] = {}
    for edge in (tuple(qubits), tuple(qubits)[::-1]):
        if target.qargs is not None and edge not in target.qargs:
            continue
        for name in target.operation_names_for_qargs(edge):
            gate = target.operation_from_name(name)
            if isinstance(gate, Gate) and gate.num_qubits == 2 and not gate.is_parameterized():
                properties = target[name].get(edge)
                known = [durations.get(name), properties and properties.duration]
                durations[name] = min((d for d in known if d is not None), default=None)
    if None in durations.values():
        durations = dict.fromkeys(durations, 1.0)
    return tuple(sorted(durations.items()))
