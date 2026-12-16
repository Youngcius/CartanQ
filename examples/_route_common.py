"""Shared by ``route_*.py`` and ``qft_scaling.py``: devices, gate sets, and SABRE against Canopus.

Costs are in units of one CX gate. For discrete gate sets they follow arXiv:2511.04608; for
``can`` every gate is a time-optimal AshN pulse under the given coupling. Needs prettytable:
``pip install -e ".[examples]"``.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from _rebase_common import MAX_QUBITS_TO_VERIFY, rule, two_qubit_gates
from prettytable import PrettyTable
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, RZZGate, UGate, iSwapGate
from qiskit.quantum_info import Operator
from qiskit.transpiler import CouplingMap, InstructionProperties, Target

import cartanq
from cartanq.basics import BGate, CanonicalGate, SQiSWGate
from cartanq.synthesis import SynthesisCost
from cartanq.transforms.mapping import absorb_swaps, map_to_target
from cartanq.transforms.rebase import rebase_to_canonical

RZZ = [RZZGate(math.pi / 6), RZZGate(math.pi / 4), RZZGate(math.pi / 2)]
#: Two-qubit gates and their costs; ``zzphase`` and ``het`` need GULPS.
GATE_SETS = {
    "cx": ([CXGate()], [1.0]),
    "sqisw": ([SQiSWGate()], [0.75]),
    "b": ([BGate()], [1.0]),
    "stab": ([CXGate(), iSwapGate()], [1.0, 1.0]),
    "zzphase": (RZZ, [1 / 3, 1 / 2, 1.0]),
    "het": ([*RZZ, SQiSWGate(), iSwapGate()], [1 / 3, 1 / 2, 1.0, 0.75, 1.5]),
}
COUPLINGS = {"xx": cartanq.xx_coupling(1.0), "xy": cartanq.xy_coupling(1.0)}


def pulse_cost(coupling: str) -> Callable:
    """Duration of AshN pulses by Weyl coordinates, for the canonical gates of ``can``."""
    scheme = cartanq.AshN(COUPLINGS[coupling])
    cx = scheme.duration((math.pi / 4, 0, 0))
    return lambda coordinates: scheme.duration(coordinates) / cx


def device(topology: str, num_qubits: int, isa: str) -> Target:
    """A chain, or the first ``num_qubits`` qubits of the squarest grid that has so many.

    The durations of the two-qubit gates are their costs. Those of ``can`` depend on the
    parameters, which a ``Target`` cannot express: use :func:`pulse_cost`.
    """
    if topology == "chain":
        coupling_map = CouplingMap.from_line(num_qubits, bidirectional=False)
    else:
        rows = math.isqrt(num_qubits)
        grid = CouplingMap.from_grid(rows, math.ceil(num_qubits / rows), bidirectional=False)
        coupling_map = grid.reduce(range(num_qubits))
    a, b, c = (Parameter(name) for name in "abc")
    gates, costs = GATE_SETS.get(isa, ([CanonicalGate(a, b, c)], [None]))
    target = Target(num_qubits=num_qubits)
    target.add_instruction(UGate(a, b, c), {(q,): None for q in range(num_qubits)})
    for k, (gate, cost) in enumerate(zip(gates, costs, strict=True)):
        properties = InstructionProperties(duration=cost)
        edges = dict.fromkeys(coupling_map.get_edges(), properties)
        target.add_instruction(gate, edges, name=f"{gate.name}_{k}")
    return target


def gate_counts(circuit: QuantumCircuit) -> tuple[int, int]:
    """Number of two-qubit gates, and the depth counting only them."""
    depth = circuit.depth(lambda instruction: len(instruction.qubits) == 2)
    return len(two_qubit_gates(circuit)), depth


def circuit_cost(circuit: QuantumCircuit, cost: Callable) -> tuple[float, float]:
    """Summed cost of the two-qubit gates, and the longest path through them."""
    free = np.zeros(circuit.num_qubits)
    total = 0.0
    for gate, qubits in two_qubit_gates(circuit):
        step = float(cost(cartanq.weyl_coordinates(gate.to_matrix())))
        free[qubits] = free[qubits].max() + step
        total += step
    return total, free.max()


def compare_mappings(
    circuit: QuantumCircuit, target: Target, cost: Callable | None = None, seed: int = 123
) -> None:
    """Map ``circuit`` with SABRE and Canopus, then print the circuits and a summary table.

    Each route is given twice: with its SWAPs merged into gates directly next to them, as any
    compiler does, and with :func:`absorb_swaps`, which also moves SWAPs past commuting gates.
    Canopus takes such moves into account when it chooses SWAPs, SABRE gains them afterwards.
    The circuits are printed as routed, with explicit SWAPs.
    """
    edge = target.build_coupling_map().get_edges()[0]  # all edges are alike
    edge_cost = cost or SynthesisCost.from_target(target, edge)
    original = rebase_to_canonical(circuit)
    rule("Original circuit")
    print(original)
    rows = [("Original", *gate_counts(original), *circuit_cost(original, edge_cost), "", "")]
    for name, options in (("SABRE", {"method": "sabre"}), ("Canopus", {"cost": cost})):
        start = time.perf_counter()
        routed = map_to_target(circuit, target, seed=seed, **options)
        seconds = f"{time.perf_counter() - start:.2f} s"
        absorbed = rebase_to_canonical(absorb_swaps(routed))
        for label, mapped in (
            (name, rebase_to_canonical(routed)),
            (f"{name} + absorb_swaps", absorbed),
        ):
            same = "-"
            if target.num_qubits <= MAX_QUBITS_TO_VERIFY:
                same = "yes" if Operator.from_circuit(mapped).equiv(Operator(circuit)) else "NO"
            total = circuit_cost(mapped, edge_cost)
            rows.append((label, *gate_counts(mapped), *total, same, seconds))
        rule(f"{name} mapping")
        print(routed)

    table = PrettyTable(
        ["mapping", "2q gates", "2q depth", "total", "critical path", "same unitary", "time"]
    )
    table.title = "Cost in units of one CX gate"
    table.align = "r"
    table.align["mapping"] = "l"
    table.float_format = ".3"
    table.add_rows(rows)
    print()
    print(table)
