"""SABRE against Canopus on 12 medium-scale circuits, 3 topologies and 6 instruction sets.

The setting is that of arXiv:2511.04608: circuits of QASMBench, optimized by TKET before mapping;
devices with as many qubits as the circuit; costs in units of one CX gate. The *routing overhead*
is the cost after mapping over the cost of the unmapped circuit with CX gates.

    python experiments/bench_mapping.py                        # everything, writes the CSV file
    python experiments/bench_mapping.py -t square -i cx het -c qft_n18 --seeds 1
    python experiments/bench_mapping.py --show                 # tables of an existing CSV file

Needs pytket, prettytable and GULPS: ``pip install -e ".[examples,gulps]"``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from prettytable import PrettyTable
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, RZZGate, UGate, iSwapGate
from qiskit.transpiler import CouplingMap, InstructionProperties, Target

import cartanq
from cartanq.basics import CanonicalGate, SQiSWGate
from cartanq.synthesis import SynthesisCost
from cartanq.transforms.mapping import absorb_swaps, map_to_target
from cartanq.transforms.rebase import rebase_to_canonical, rebase_to_tk2

HERE = Path(__file__).parent
CIRCUITS = {path.stem: path for path in sorted((HERE / "circuits").glob("*.qasm"))}
TOPOLOGIES = ("chain", "hhex", "square")
METHODS = ("sabre", "canopus")
RZZ = [(RZZGate(math.pi / k), cost) for k, cost in ((6, 1 / 3), (4, 1 / 2), (2, 1.0))]
#: Two-qubit gates and their costs. A trailing underscore: with the mirror gates.
ISAS = {
    "cx": [(CXGate(), 1.0)],
    "zzphase": RZZ,
    "sqisw": [(SQiSWGate(), 0.75)],
    "zzphase_": [
        *RZZ,
        (CanonicalGate(0.5, 0.5, 1 / 3), 11 / 6),
        (CanonicalGate(0.5, 0.5, 1 / 4), 7 / 4),
        (CanonicalGate(0.5, 0.5, 0), 3 / 2),
    ],
    "sqisw_": [
        (SQiSWGate(), 0.75),
        (iSwapGate(), 1.5),
        (CanonicalGate(0.5, 0.25, 0.25), 1.25),
        (CXGate(), 1.0),
    ],
    "het": [*RZZ, (SQiSWGate(), 0.75), (iSwapGate(), 1.5)],
}
#: How the SWAPs are merged: with gates directly next to them, or also past commuting gates.
MERGING = {"adjacent": rebase_to_canonical, "absorb": absorb_swaps}
COSTS = [f"{quantity}_{merging}" for merging in MERGING for quantity in ("count", "depth")]
FIELDS = ["circuit", "topology", "isa", "method", "seed", "swaps", *COSTS]
FIELDS += ["logical_count", "logical_depth", "seconds"]


def coupling_map(topology: str, size: int) -> CouplingMap:
    """A connected device with ``size`` qubits."""
    if topology == "chain":
        return CouplingMap.from_line(size)
    if topology == "square":  # the first qubits of the squarest grid that has so many
        rows = math.isqrt(size)
        return CouplingMap.from_grid(rows, math.ceil(size / rows)).reduce(range(size))
    distance = 3  # heavy hexagon: the qubits closest to a corner
    while (device := CouplingMap.from_heavy_hex(distance)).size() < size:
        distance += 2
    nodes = [0]
    for node in nodes:  # grows on the way
        nodes += [q for q in dict.fromkeys(device.neighbors(node)) if q not in nodes]
    return device.reduce(nodes[:size])


def make_target(topology: str, isa: str, size: int) -> Target:
    """The device with the gates of ``isa``; their costs are given as durations."""
    target = Target(num_qubits=size)
    parameters = [Parameter(name) for name in "abc"]
    target.add_instruction(UGate(*parameters), {(q,): None for q in range(size)})
    edges = coupling_map(topology, size).get_edges()
    for k, (gate, cost) in enumerate(ISAS[isa]):
        properties = InstructionProperties(duration=cost)
        target.add_instruction(gate, dict.fromkeys(edges, properties), name=f"{gate.name}_{k}")
    return target


def circuit_cost(circuit: QuantumCircuit, isa: str) -> tuple[float, float]:
    """Summed cost of the two-qubit gates, and the longest path through them."""
    gates = [instruction for instruction in circuit.data if len(instruction.qubits) == 2]
    matrices = np.array([gate.operation.to_matrix() for gate in gates])
    costs = SynthesisCost(*zip(*ISAS[isa], strict=True))(cartanq.weyl_coordinates(matrices))
    free = np.zeros(circuit.num_qubits)
    for gate, cost in zip(gates, costs, strict=True):
        qubits = [circuit.find_bit(qubit).index for qubit in gate.qubits]
        free[qubits] = free[qubits].max() + cost
    return float(costs.sum()), float(free.max())


def run(name: str, topology: str, method: str, isas: list[str], seed: int) -> list[dict]:
    """Map one circuit once and evaluate the result for ``isas``."""
    circuit = rebase_to_tk2(QuantumCircuit.from_qasm_file(CIRCUITS[name]))
    logical = circuit_cost(circuit, "cx")
    target = make_target(topology, isas[0], circuit.num_qubits)
    start = time.perf_counter()
    mapped = map_to_target(circuit, target, method=method, seed=seed)
    seconds = time.perf_counter() - start

    edges = {frozenset(edge) for edge in target.build_coupling_map().get_edges()}
    for instruction in mapped.data:
        qubits = frozenset(mapped.find_bit(qubit).index for qubit in instruction.qubits)
        assert len(qubits) == 1 or qubits in edges, "a gate on qubits that are not connected"

    merged = [merge(mapped) for merge in MERGING.values()]
    rows = []
    for isa in isas:
        costs = [cost for result in merged for cost in circuit_cost(result, isa)]
        values = [name, topology, isa, method, seed, mapped.count_ops().get("swap", 0), *costs]
        rows.append(dict(zip(FIELDS, [*values, *logical, seconds], strict=True)))
    return rows


def overheads(rows: list[dict], merging: str, quantity: str) -> dict[tuple, float]:
    """Routing overhead by circuit, topology, instruction set and method; mean over the seeds."""
    values: dict[tuple, list[float]] = {}
    for row in rows:
        key = row["circuit"], row["topology"], row["isa"], row["method"]
        overhead = float(row[f"{quantity}_{merging}"]) / float(row[f"logical_{quantity}"])
        values.setdefault(key, []).append(overhead)
    return {key: float(np.mean(value)) for key, value in values.items()}


def show(rows: list[dict]) -> None:
    """Geometric means over the circuits, and the gain of Canopus for every circuit."""

    def mean(table, method, circuit=None, topology=None, isa=None):
        wanted = (circuit, topology, isa, method)
        chosen = [v for k, v in table.items() if all(w in (None, x) for w, x in zip(wanted, k))]
        return math.exp(np.mean(np.log(chosen)))

    def columns(**selection):
        cells = []
        for quantity in ("count", "depth"):
            sabre, canopus = (mean(tables[quantity], method, **selection) for method in METHODS)
            cells += [f"{sabre:.2f}", f"{canopus:.2f}", f"{100 * (canopus / sabre - 1):+.1f}%"]
        return cells

    titles = {"adjacent": "SWAPs merged with adjacent gates", "absorb": "absorb_swaps"}
    head = [f"{q} {m}" for q in ("count", "depth") for m in ("SABRE", "Canopus", "change")]
    present = [list(dict.fromkeys(row[k] for row in rows)) for k in ("circuit", "topology", "isa")]
    circuits, topologies, isas = sorted(present[0]), present[1], present[2]
    topologies = [topology for topology in TOPOLOGIES if topology in topologies]
    isas = [isa for isa in ISAS if isa in isas]
    for merging, title in titles.items():
        tables = {q: overheads(rows, merging, q) for q in ("count", "depth")}
        by_device = PrettyTable(["topology", "ISA", *head], title=f"Routing overhead, {title}")
        for topology in topologies:
            for isa in isas:
                by_device.add_row([topology, isa, *columns(topology=topology, isa=isa)])
            by_device.add_divider()
        by_device.add_row(["all", "all", *columns()])
        by_circuit = PrettyTable(["circuit", *head], title=f"The same by circuit, {title}")
        by_circuit.add_rows([[circuit, *columns(circuit=circuit)] for circuit in circuits])
        for table in (by_device, by_circuit):
            table.align = "r"
            table.align[table.field_names[0]] = "l"
            print(table, end="\n\n")

    seconds = [
        np.mean([float(row["seconds"]) for row in rows if row["method"] == method])
        for method in METHODS
    ]
    print(f"Mean time per mapping: SABRE {seconds[0]:.2f} s, Canopus {seconds[1]:.2f} s")


def main() -> None:
    parser = argparse.ArgumentParser(description="SABRE against Canopus on many circuits.")
    parser.add_argument("-c", "--circuits", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    parser.add_argument("-t", "--topologies", nargs="+", choices=TOPOLOGIES, default=TOPOLOGIES)
    parser.add_argument("-i", "--isas", nargs="+", choices=ISAS, default=list(ISAS))
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds (default: 3)")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("-o", "--output", type=Path, default=HERE / "results" / "mapping.csv")
    parser.add_argument("--show", action="store_true", help="only print the tables of --output")
    args = parser.parse_args()

    if not args.show:
        tasks = []
        for seed in range(args.seeds):
            for topology in args.topologies:
                for circuit in args.circuits:  # SABRE does not depend on the instruction set
                    tasks.append((circuit, topology, "sabre", args.isas, seed))
                    tasks += [(circuit, topology, "canopus", [isa], seed) for isa in args.isas]
        rows = []
        with ProcessPoolExecutor(args.jobs) as executor:
            futures = [executor.submit(run, *task) for task in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                rows += future.result()
                print(f"\r{done}/{len(tasks)} mappings", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        rows.sort(key=lambda row: [str(row[field]) for field in FIELDS[:5]])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as file:
            writer = csv.DictWriter(file, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    with open(args.output, newline="") as file:
        show(list(csv.DictReader(file)))


if __name__ == "__main__":
    main()
