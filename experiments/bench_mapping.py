"""SABRE against Canopus on 14 circuits, 3 topologies and 6 instruction sets.

The setting is that of arXiv:2511.04608, on the circuits of ``benchmarks/circuits`` (MQT Bench, 6 to 20 qubits):
circuits optimized by TKET before mapping; devices with as many qubits as the circuit; costs in units of one CX
gate. The *routing overhead* is the cost after mapping over the cost of the unmapped circuit with CX gates.

    python experiments/bench_mapping.py                        # everything, writes the CSV file
    python experiments/bench_mapping.py -t square -i cx het -c qft --seeds 1
    python experiments/bench_mapping.py --show                 # tables of an existing CSV file

``plot_mapping.py`` draws the figure of the CSV file. Needs pytket, prettytable and GULPS, and tqdm for the
progress bar: ``pip install -e ".[examples,gulps]" tqdm``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from prettytable import PrettyTable
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, RZZGate, UGate, iSwapGate
from qiskit.transpiler import InstructionProperties, Target
from tqdm import tqdm

from cartanq.basics import CanonicalGate, SQiSWGate
from cartanq.synthesis import SynthesisCost
from cartanq.transforms.mapping import absorb_swaps, map_to_target
from cartanq.transforms.optimize import logical_optimize
from cartanq.transforms.rebase import rebase_to_canonical
from cartanq.utils import (
    circuit_cost,
    gene_chain_coupling_map,
    gene_hhex_coupling_map,
    gene_square_coupling_map,
)

HERE = Path(__file__).parent
CIRCUITS = {path.stem: path for path in sorted((HERE.parent / "benchmarks" / "circuits").glob("*.qasm"))}
TOPOLOGIES = {
    "chain": gene_chain_coupling_map,
    "hhex": gene_hhex_coupling_map,
    "square": gene_square_coupling_map,
}
#: The methods and their names in the tables, the baseline first.
METHODS = {"sabre": "SABRE", "canopus": "Canopus"}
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


def make_target(topology: str, isa: str, size: int) -> Target:
    """The device with the gates of ``isa``; their costs are given as durations."""
    target = Target(num_qubits=size)
    parameters = [Parameter(name) for name in "abc"]
    target.add_instruction(UGate(*parameters), {(q,): None for q in range(size)})
    edges = TOPOLOGIES[topology](size).get_edges()
    for k, (gate, cost) in enumerate(ISAS[isa]):
        properties = InstructionProperties(duration=cost)
        target.add_instruction(gate, dict.fromkeys(edges, properties), name=f"{gate.name}_{k}")
    return target


def isa_cost(isa: str) -> SynthesisCost:
    """Cost of a two-qubit gate with the gates of ``isa``."""
    return SynthesisCost(*zip(*ISAS[isa], strict=True))


def logical_circuit(name: str) -> QuantumCircuit:
    """A circuit of the benchmark, optimized by TKET: canonical and ``u`` gates.

    Without TKET's implicit swaps: they would leave SWAP gates at the end of the circuit, a permutation of its
    qubits that costs nothing before mapping and that the mapping would route like any other gate.
    """
    circuit = QuantumCircuit.from_qasm_file(CIRCUITS[name])
    return logical_optimize(circuit, synthesize_tk2=True, allow_swaps=False)


def run(name: str, topology: str, method: str, isas: list[str], seed: int) -> list[dict]:
    """Map one circuit once and evaluate the result for ``isas``."""
    circuit = logical_circuit(name)
    target = make_target(topology, isas[0], circuit.num_qubits)
    start = time.perf_counter()
    mapped = map_to_target(circuit, target, method=method, absorb=False, seed=seed)
    seconds = time.perf_counter() - start
    return evaluate(mapped, circuit, (name, topology, method, seed), isas, seconds)


def evaluate(
    mapped: QuantumCircuit, circuit: QuantumCircuit, labels: tuple, isas: list[str], seconds: float
) -> list[dict]:
    """Rows of the CSV file: the costs of ``circuit`` as ``mapped`` in ``seconds``, for ``isas``.

    ``labels`` are the circuit, the topology, the method and the seed.
    """
    name, topology, method, seed = labels
    edges = {frozenset(edge) for edge in TOPOLOGIES[topology](circuit.num_qubits).get_edges()}
    for instruction in mapped.data:
        qubits = frozenset(mapped.find_bit(qubit).index for qubit in instruction.qubits)
        assert len(qubits) == 1 or qubits in edges, "a gate on qubits that are not connected"

    logical = circuit_cost(circuit, isa_cost("cx"))
    merged = [merge(mapped) for merge in MERGING.values()]
    rows = []
    for isa in isas:
        gate_cost = isa_cost(isa)
        costs = [cost for result in merged for cost in circuit_cost(result, gate_cost)]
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


def show(rows: list[dict], methods: dict[str, str] = METHODS, mergings=tuple(MERGING)) -> None:
    """Geometric means over the circuits, and the gain of the second method for every circuit."""

    def mean(table, method, circuit=None, topology=None, isa=None):
        wanted = (circuit, topology, isa, method)
        chosen = [v for k, v in table.items() if all(w in (None, x) for w, x in zip(wanted, k))]
        return math.exp(np.mean(np.log(chosen)))

    def columns(**selection):
        cells = []
        for quantity in ("count", "depth"):
            first, second = (mean(tables[quantity], method, **selection) for method in methods)
            cells += [f"{first:.2f}", f"{second:.2f}", f"{100 * (second / first - 1):+.1f}%"]
        return cells

    titles = {"adjacent": "SWAPs merged with adjacent gates", "absorb": "absorb_swaps"}
    head = [f"{q} {m}" for q in ("count", "depth") for m in (*methods.values(), "change")]
    present = [list(dict.fromkeys(row[k] for row in rows)) for k in ("circuit", "topology", "isa")]
    circuits, topologies, isas = sorted(present[0]), present[1], present[2]
    topologies = [topology for topology in TOPOLOGIES if topology in topologies]
    isas = [isa for isa in ISAS if isa in isas]
    for merging in mergings:
        title = titles[merging]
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

    seconds = [np.mean([float(row["seconds"]) for row in rows if row["method"] == method]) for method in methods]
    times = [f"{name} {value:.2f} s" for name, value in zip(methods.values(), seconds, strict=True)]
    print("Mean time per mapping:", ", ".join(times))


def main() -> None:
    parser = argparse.ArgumentParser(description="SABRE against Canopus on many circuits.")
    parser.add_argument("-c", "--circuits", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    parser.add_argument("-t", "--topologies", nargs="+", choices=TOPOLOGIES, default=list(TOPOLOGIES))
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
            futures = {executor.submit(run, *task): task for task in tasks}
            with tqdm(as_completed(futures), total=len(futures), unit="mapping") as progress:
                for future in progress:
                    rows += future.result()
                    circuit, topology, method = futures[future][:3]
                    progress.set_postfix_str(f"done: {circuit}, {topology}, {method}")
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
