"""CartanQ's Canopus mapping against canopus-quantum, the implementation of arXiv:2511.04608.

The circuits, devices and instruction sets are those of ``bench_mapping.py``. This script maps
them with canopus-quantum; the tables compare that with the results of CartanQ from
``bench_mapping.py``. Both start from the same optimized circuits, and their results are
evaluated by the same functions, with the SWAPs merged by ``absorb_swaps``.

    python experiments/bench_canopus_quantum.py               # everything, writes the CSV file
    python experiments/bench_canopus_quantum.py -t square -i cx -c qft_n18 --seeds 1 -o try.csv
    python experiments/bench_canopus_quantum.py --show        # tables of the existing CSV files

Needs the package canopus-quantum besides those of ``bench_mapping.py``. Its search is set as in
its own experiments: 10 layouts, 8 iterations and 10 routes each time. Here it runs in one process
per mapping, which takes about a minute.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from bench_mapping import CIRCUITS, FIELDS, HERE, ISAS, TOPOLOGIES, evaluate, show
from qiskit import QuantumCircuit
from qiskit.transpiler import PassManager

from cartanq.basics import CanonicalGate
from cartanq.transforms.rebase import rebase_to_tk2

#: The methods and their names in the tables; ``canopus`` are the rows of ``bench_mapping.py``.
METHODS = {"canopus-quantum": "canopus-quantum", "canopus": "CartanQ"}
#: The costs that canopus-quantum itself estimates for its circuit.
OWN = ["count_own", "depth_own"]
#: canopus-quantum counts up from the seed for its trials, so nearby seeds share most layouts.
SEED_STEP = 100
TRIALS = 10  # layouts, and routes each time: the defaults of canopus-quantum on ten or more cores


def with_gates(circuit: QuantumCircuit, gate_class: type) -> QuantumCircuit:
    """The same circuit with its canonical gates as instances of ``gate_class``."""
    result = QuantumCircuit(circuit.num_qubits)
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name == "can":
            operation = gate_class(*map(float, operation.params))
        result.append(operation, [circuit.find_bit(qubit).index for qubit in instruction.qubits])
    return result


def run(name: str, topology: str, isa: str, seed: int, iterations: int) -> dict:
    """Map one circuit with canopus-quantum and evaluate the result like ``bench_mapping.py``."""
    import canopus

    circuit = rebase_to_tk2(QuantumCircuit.from_qasm_file(CIRCUITS[name]))
    # The devices of CartanQ: those of canopus-quantum are the same chains and grids, but its
    # heavy hexagons differ from run to run.
    backend = canopus.CanopusBackend(TOPOLOGIES[topology](circuit.num_qubits), isa)
    mapping = canopus.CanopusMapping(
        backend,
        seed=SEED_STEP * seed,
        max_iterations=iterations,
        trials=TRIALS,
        layout_trials=TRIALS,
        parallel=False,
    )
    logical = with_gates(circuit, canopus.CanonicalGate)  # what its own experiments map
    start = time.perf_counter()
    mapped = PassManager(mapping).run(logical)
    seconds = time.perf_counter() - start

    own = backend.cost_estimator.eval_circuit_cost(mapped)
    labels = (name, topology, next(iter(METHODS)), seed)
    (row,) = evaluate(with_gates(mapped, CanonicalGate), circuit, labels, [isa], seconds)
    return row | dict(zip(OWN, own, strict=True))


def compare(reference: list[dict], cartanq: list[dict]) -> None:
    """Tables for the circuits, topologies and instruction sets that both files have."""

    def setting(row):
        return row["circuit"], row["topology"], row["isa"]

    cartanq = [row for row in cartanq if row["method"] == "canopus"]
    common = {setting(row) for row in reference} & {setting(row) for row in cartanq}
    if not common:
        sys.exit("the two files have no circuit, topology and instruction set in common")
    reference = [row for row in reference if setting(row) in common]
    show(reference + [row for row in cartanq if setting(row) in common], METHODS, ["absorb"])

    ratios = [
        [float(row[f"{quantity}_own"]) / float(row[f"{quantity}_absorb"]) for row in reference]
        for quantity in ("count", "depth")
    ]
    count, depth = (100 * (math.exp(np.mean(np.log(ratio))) - 1) for ratio in ratios)
    print(
        "canopus-quantum's own estimate of its circuits, relative to the costs above: "
        f"{count:+.1f}% (count), {depth:+.1f}% (depth)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="CartanQ's Canopus mapping against canopus-quantum.")
    parser.add_argument("-c", "--circuits", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    parser.add_argument("-t", "--topologies", nargs="+", choices=TOPOLOGIES, default=list(TOPOLOGIES))
    parser.add_argument("-i", "--isas", nargs="+", choices=ISAS, default=list(ISAS))
    parser.add_argument("--seeds", type=int, default=3, help="number of seeds (default: 3)")
    parser.add_argument(
        "--iterations", type=int, default=8, help="max_iterations of canopus-quantum (default: 8)"
    )
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("-o", "--output", type=Path, default=HERE / "results" / "canopus_quantum.csv")
    parser.add_argument(
        "--cartanq",
        type=Path,
        default=HERE / "results" / "mapping.csv",
        help="results of bench_mapping.py to compare with",
    )
    parser.add_argument("--show", action="store_true", help="only print the tables of the files")
    args = parser.parse_args()

    if not args.show:
        if importlib.util.find_spec("canopus") is None:
            parser.error("the package canopus-quantum is not installed")
        tasks = [
            (circuit, topology, isa, seed, args.iterations)
            for seed in range(args.seeds)
            for topology in args.topologies
            for circuit in args.circuits
            for isa in args.isas
        ]
        rows = []
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as file, ProcessPoolExecutor(args.jobs) as executor:
            writer = csv.DictWriter(file, [*FIELDS, *OWN])
            writer.writeheader()
            futures = [executor.submit(run, *task) for task in tasks]
            for done, future in enumerate(as_completed(futures), 1):
                rows.append(future.result())
                writer.writerow(rows[-1])  # kept if the run is interrupted
                file.flush()
                print(f"\r{done}/{len(tasks)} mappings", end="", file=sys.stderr, flush=True)
        print(file=sys.stderr)
        rows.sort(key=lambda row: [str(row[field]) for field in FIELDS[:5]])
        with open(args.output, "w", newline="") as file:
            writer = csv.DictWriter(file, [*FIELDS, *OWN])
            writer.writeheader()
            writer.writerows(rows)
    with open(args.output, newline="") as reference, open(args.cartanq, newline="") as cartanq:
        compare(list(csv.DictReader(reference)), list(csv.DictReader(cartanq)))


if __name__ == "__main__":
    main()
