"""CartanQ's resynthesis of blocks against BQSKit, on the circuits of ``bench_optimization.py``.

``bench_optimization.py`` compares optimizations by exact rules. Here a numerical search comes in, on blocks of
gates on three qubits: ``resynthesize_blocks`` of CartanQ synthesizes a block anew, and BQSKit takes gates out of a
block one at a time and fits the others to it again. Every method gives its result over two instruction sets,
canonical gates and CX gates, each with ``u`` gates:

=================  =====================================================  ================================
method             {Can, U}                                               {CX, U}
=================  =====================================================  ================================
input              ``rebase_to_canonical`` alone                          the circuit as it is read
resynth            ``resynthesize_blocks`` of the circuit as it is read   the same with ``[CXGate()]``
commute + resynth  ``resynthesize_blocks`` of the merged circuit          the same with ``[CXGate()]``
BQSKit             ``bqskit.compile`` with a canonical gate and U3 gates  ``bqskit.compile``
=================  =====================================================  ================================

"commute + resynth" takes ``rebase_to_canonical`` and ``consolidate_commuting`` first, as the row of CartanQ in
``bench_optimization.py`` does, and then resynthesizes the merged circuit. As there, ``consolidate_commuting`` is given
the number of CX gates that a gate takes for {CX, U}. The merged circuit that ``resynthesize_blocks`` gets has canonical
gates for both instruction sets: for {CX, U} it is the one in front of ``rebase_to_cx``.

BQSKit runs with ``optimization_level=2`` and ``max_synthesis_size=3`` on a device with every pair of qubits
connected; the benchmarks of ReQISC (``artifact/scripts/bench_utils.py`` there) use level 1, its default. For
{Can, U} its machine model has the gate ``CanonicalGate`` of ``bench_utils.py`` and U3 gates. Its result goes
through the rebase of the instruction set, ``rebase_to_canonical`` or ``rebase_to_cx``, which merges what is left on
the same pair of qubits and can only remove gates: BQSKit leaves such gates for {Can, U}.

At this level BQSKit cuts the circuit into blocks of three qubits, turns the two-qubit gates of a block into those
of its gate set, one gate at a time, and then removes gates (``ScanningGateRemovalPass``): a gate goes if the
parameters of the others can be fitted so that the block stays the same. Level 1 tries this for the two-qubit gates;
level 2 adds a round over all gates at the end, and fits from two starting points instead of one. Its search for a
new circuit of a block (QSearch) is part of ``optimization_level=3`` and above only.

Three things differ between the two and are not made equal here:

* The search. ``resynthesize_blocks`` looks for a cheaper circuit of a block, with its gates in any order on the
  pairs of qubits on which the block has gates. BQSKit at this level keeps some of the gates of a block where they
  are.
* Accuracy. ``resynthesize_blocks`` replaces a block only by a circuit that agrees with it to about 1e-12. BQSKit
  takes a circuit ``V`` for a block ``U`` on ``n`` qubits if ``1 - |tr(U^dagger V)| / 2**n < 1e-8``
  (``synthesis_epsilon``), which allows about 1e-4 in a final state. ``error`` in the CSV file is the distance of
  the final states of the result and of the input circuit for a random start state, as in
  ``bench_optimization.py``; the largest one of every method is below the tables.
* Time. ``seconds`` is the time of the optimization alone. BQSKit takes one circuit at a time and all cores of the
  machine; the methods of CartanQ run in one process each, ``--jobs`` circuits at a time.

    python experiments/bench_resynthesis.py                  # everything, writes the CSV file
    python experiments/bench_resynthesis.py -c adder rand    # some circuits
    python experiments/bench_resynthesis.py --show           # tables of an existing CSV file

Needs bqskit besides the packages of ``bench_optimization.py``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from bench_optimization import CIRCUITS, CX_COST, HERE, ISAS, depth_2q, state_distance
from prettytable import PrettyTable
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Statevector, random_statevector
from tqdm import tqdm

from cartanq.transforms.optimize import consolidate_commuting, resynthesize_blocks
from cartanq.transforms.rebase import rebase_to_canonical, rebase_to_cx

#: The methods and their names in the tables. ``input`` is the baseline of each instruction set.
METHODS = {
    "input": "input",
    "resynth": "resynth",
    "commute+resynth": "commute + resynth",
    "bqskit": "BQSKit",
}
FIELDS = ["circuit", "qubits", "method", "isa", "count", "depth", "error", "seconds"]
#: The gate set of ``resynthesize_blocks`` for each instruction set; canonical gates are its default.
GATE_SETS = {"can": None, "cx": [CXGate()]}
#: The time of a gate for ``consolidate_commuting``: one unit by default, the number of its CX gates for {CX, U}.
MERGE_COSTS = {"can": None, "cx": CX_COST}
REBASE = {"can": rebase_to_canonical, "cx": rebase_to_cx}


def optimize(circuit: QuantumCircuit, method: str, isa: str) -> QuantumCircuit:
    """The circuit as a method of CartanQ gives it for an instruction set."""
    if method == "input":
        return rebase_to_canonical(circuit) if isa == "can" else circuit
    if method == "resynth":
        return resynthesize_blocks(circuit, GATE_SETS[isa])
    merged = consolidate_commuting(rebase_to_canonical(circuit), MERGE_COSTS[isa])
    if method == "commute+resynth":
        return resynthesize_blocks(merged, GATE_SETS[isa])
    raise ValueError(f"unknown method '{method}'")


def compile_with_bqskit(path: Path, isa: str, compiler) -> tuple[QuantumCircuit, float]:
    """A circuit as BQSKit compiles it for an instruction set, and the seconds that BQSKit takes."""
    import bqskit
    from bqskit.ir.gates import U3Gate
    from bench_utils import CanonicalGate

    circuit = bqskit.Circuit.from_file(str(path))
    model = None  # CX and U3 gates, every pair of qubits connected
    if isa == "can":
        model = bqskit.MachineModel(circuit.num_qudits, gate_set={CanonicalGate(), U3Gate()})
    start = time.perf_counter()
    compiled = bqskit.compile(
        circuit, model=model, optimization_level=2, max_synthesis_size=3, compiler=compiler, seed=0
    )
    seconds = time.perf_counter() - start

    result = QuantumCircuit(circuit.num_qudits)
    for operation in compiled:
        # BQSKit: the first qubit of a gate is the first tensor factor of its matrix; Qiskit: the last.
        result.unitary(operation.get_unitary().numpy, list(operation.location)[::-1])
    return REBASE[isa](result), seconds


def run(name: str, methods: list[str], compiler=None) -> list[dict]:
    """Rows of the CSV file for one circuit and some methods; BQSKit needs its ``compiler``."""
    circuit = QuantumCircuit.from_qasm_file(CIRCUITS[name])
    start = random_statevector(2**circuit.num_qubits, seed=0)
    expected = start.evolve(circuit).data

    rows = []
    for method in methods:
        for isa in ISAS:
            if method == "bqskit":
                result, seconds = compile_with_bqskit(CIRCUITS[name], isa, compiler)
            else:
                begin = time.perf_counter()
                result = optimize(circuit, method, isa)
                seconds = time.perf_counter() - begin
            if (method, isa) != ("input", "cx"):  # the circuit as it is read has any single-qubit gates
                others = set(result.count_ops()) - {"u", isa}
                assert not others, f"{name}, {method}, {isa}: gates {sorted(others)} outside of the instruction set"
            error = state_distance(expected, Statevector(start).evolve(result).data)
            values = [name, circuit.num_qubits, method, isa, result.num_nonlocal_gates(), depth_2q(result)]
            rows.append(dict(zip(FIELDS, [*values, error, seconds], strict=True)))
    return rows


def show(rows: list[dict]) -> None:
    """One table per instruction set with the geometric mean of the ratios to the input; times and errors."""
    circuits = sorted({row["circuit"] for row in rows})
    values = {(row["circuit"], row["method"], row["isa"]): row for row in rows}
    methods = [method for method in METHODS if method != "input"]

    def mean_ratio(isa: str, method: str, quantity: str) -> str:
        ratios = [
            float(values[circuit, method, isa][quantity]) / float(values[circuit, "input", isa][quantity])
            for circuit in circuits
        ]
        return f"{math.exp(np.mean(np.log(ratios))):.3f}" if min(ratios) > 0 else "0"

    for isa, title in ISAS.items():
        head = [f"{quantity} {METHODS[method]}" for quantity in ("#2Q", "Depth2Q") for method in METHODS]
        table = PrettyTable(["circuit", "qubits", *head], title=f"Resynthesis for {title}")
        for circuit in circuits:
            cells = [values[circuit, method, isa][quantity] for quantity in ("count", "depth") for method in METHODS]
            table.add_row([circuit, values[circuit, "input", "cx"]["qubits"], *cells])
        table.add_divider()
        means = [
            "1.000" if method == "input" else mean_ratio(isa, method, quantity)
            for quantity in ("count", "depth")
            for method in METHODS
        ]
        table.add_row(["mean / input", "", *means])
        table.align = "r"
        table.align["circuit"] = "l"
        print(table, end="\n\n")

    head = [f"{quantity}, {title}" for quantity in ("seconds", "largest error") for title in ISAS.values()]
    table = PrettyTable(["method", *head], title=f"Time for all {len(circuits)} circuits, and accuracy")
    for method in methods:
        chosen = {isa: [values[circuit, method, isa] for circuit in circuits] for isa in ISAS}
        seconds = [f"{sum(float(row['seconds']) for row in chosen[isa]):.1f}" for isa in ISAS]
        errors = [f"{max(float(row['error']) for row in chosen[isa]):.1e}" for isa in ISAS]
        table.add_row([METHODS[method], *seconds, *errors])
    table.align = "r"
    table.align["method"] = "l"
    print(table, end="\n\n")

    for isa, title in ISAS.items():
        wins = dict.fromkeys(methods, 0)
        for circuit in circuits:
            counts = {method: int(values[circuit, method, isa]["count"]) for method in methods}
            for method in methods:
                wins[method] += counts[method] == min(counts.values())
        best = ", ".join(f"{METHODS[method]} {wins[method]}" for method in methods)
        print(f"Circuits with the fewest two-qubit gates for {title}, ties included: {best}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartanQ's resynthesis of blocks against BQSKit.")
    parser.add_argument("-c", "--circuits", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("-o", "--output", type=Path, default=HERE / "results" / "resynthesis.csv")
    parser.add_argument("--show", action="store_true", help="only print the tables of --output")
    args = parser.parse_args()

    if not args.show:
        if importlib.util.find_spec("bqskit") is None:
            parser.error("the package bqskit is not installed")
        from bqskit.compiler import Compiler

        rows = []
        own = [method for method in METHODS if method != "bqskit"]
        with ProcessPoolExecutor(args.jobs) as executor:
            futures = {executor.submit(run, name, own): name for name in args.circuits}
            with tqdm(as_completed(futures), total=len(futures), unit="circuit", desc="CartanQ") as progress:
                for future in progress:
                    rows += future.result()
                    progress.set_postfix_str(f"done: {futures[future]}")
        # BQSKit after CartanQ, so that neither takes cores from the other. The processes of its runtime import
        # the canonical gate by the name of its module.
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE), os.environ.get("PYTHONPATH")]))
        with Compiler() as compiler, tqdm(args.circuits, unit="circuit", desc="BQSKit") as progress:
            for name in progress:
                progress.set_postfix_str(name)
                rows += run(name, ["bqskit"], compiler)
        rows.sort(key=lambda row: (row["circuit"], list(METHODS).index(row["method"]), row["isa"]))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", newline="") as file:
            writer = csv.DictWriter(file, FIELDS)
            writer.writeheader()
            writer.writerows(rows)
    with open(args.output, newline="") as file:
        show(list(csv.DictReader(file)))


if __name__ == "__main__":
    main()
