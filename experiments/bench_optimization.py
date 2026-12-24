"""CartanQ against Qiskit and TKET on the optimization of circuits before mapping.

The circuits are those of ``benchmarks/circuits``: CX and single-qubit gates, not optimized. Every method
gives its result over two instruction sets, canonical gates and CX gates, each with ``u`` gates:

=========  =======================================================  ===========================
method     {Can, U}                                                 {CX, U}
=========  =======================================================  ===========================
input      ``rebase_to_canonical`` alone                            the circuit as it is read
CartanQ    ``rebase_to_canonical``, then ``consolidate_commuting``  the same, then ``rebase_to_cx``
Qiskit     ``rebase_to_canonical`` of the result for {CX, U}        ``transpile`` at level 3
TKET       ``logical_optimize(synthesize_tk2=True)``                ``logical_optimize``
=========  =======================================================  ===========================

``consolidate_commuting`` merges two gates that are not neighbors only if no qubit has to wait longer for it, in the
gates of the instruction set: for {CX, U} it is given the number of CX gates that a gate takes.

"TKET + CartanQ" is the row of CartanQ applied to the result of TKET for the same instruction set, instead of the
circuit as it is read: CartanQ as a pass behind another compiler. Behind Qiskit it gives the numbers of CartanQ by
itself on all of these circuits, so that this combination is left out.

``rebase_to_cx`` is applied to the result of Qiskit as well; it finds nothing left to merge there. What is
compared is the number of two-qubit gates (#2Q) and the depth that counts only these gates (Depth2Q), each against
the input of the same instruction set: for {Can, U} this is what the change of the instruction set gives by itself.
TKET runs with its implicit swaps and may leave the qubits permuted at the end of a circuit; this permutation costs
nothing before mapping and is not counted. CartanQ behind TKET gets the circuit without the permutation, which is
put back at the end of its result.

Every result is checked against the input circuit: both are applied to the same random state, and ``error`` in the
CSV file is the distance of the two final states up to a global phase. This takes a vector of ``2**n`` amplitudes
and not a matrix, so that it works up to some 28 qubits.

    python experiments/bench_optimization.py                 # everything, writes the CSV file
    python experiments/bench_optimization.py -c qft qaoa     # some circuits
    python experiments/bench_optimization.py --show          # tables of an existing CSV file

Needs pytket and prettytable, and tqdm for the progress bar: ``pip install -e ".[examples]" tqdm``.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from prettytable import PrettyTable
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CXGate
from qiskit.quantum_info import Statevector, random_statevector
from tqdm import tqdm

from cartanq.synthesis import SynthesisCost
from cartanq.transforms.optimize import consolidate_commuting, logical_optimize
from cartanq.transforms.rebase import rebase_to_canonical, rebase_to_cx

HERE = Path(__file__).parent
CIRCUITS = {path.stem: path for path in sorted((HERE.parent / "benchmarks" / "circuits").glob("*.qasm"))}
#: The methods and their names in the tables. ``input`` is the baseline of each instruction set.
METHODS = {
    "input": "input",
    "cartanq": "CartanQ",
    "qiskit": "Qiskit",
    "tket": "TKET",
    "tket+cartanq": "TKET + CartanQ",
}
#: The instruction sets by their two-qubit gate, with their names in the tables.
ISAS = {"can": "{Can, U}", "cx": "{CX, U}"}
FIELDS = ["circuit", "qubits", "method", "isa", "count", "depth", "error"]
#: A result whose final state is farther than this from that of the input is listed below the tables.
CX_COST = SynthesisCost([CXGate()], [1.0])  # the number of CX gates that a two-qubit gate takes
TOLERANCE = 1e-9


def depth_2q(circuit: QuantumCircuit) -> int:
    """The depth of a circuit that counts only its gates on two or more qubits."""
    return circuit.depth(lambda instr: instr.operation.num_qubits > 1)


def state_distance(expected: np.ndarray, state: np.ndarray) -> float:
    """The norm of the difference of two states, for the global phase that makes it smallest.

    Unlike ``1 - |<a|b>|``, which is the square of this distance over 2, it resolves deviations below 1e-8.
    """
    overlap = np.vdot(state, expected)
    phase = overlap / abs(overlap) if overlap else 1.0
    return float(np.linalg.norm(expected - phase * state))


def split_final_swaps(circuit: QuantumCircuit) -> tuple[QuantumCircuit, QuantumCircuit]:
    """A circuit without the SWAP gates at its end, and these gates: a permutation of its qubits."""
    body, swaps = circuit.copy_empty_like(), circuit.copy_empty_like()
    swaps.global_phase = 0
    swapped = set()
    for instruction in circuit.data:
        if instruction.operation.name == "swap":
            swapped.update(instruction.qubits)
            swaps.append(instruction)
        else:
            assert swapped.isdisjoint(instruction.qubits), "a SWAP gate that is not at the end of the circuit"
            body.append(instruction)
    return body, swaps


def cartanq(circuit: QuantumCircuit) -> dict[str, QuantumCircuit]:
    """The optimization of CartanQ, for each instruction set."""
    rebased = rebase_to_canonical(circuit)
    return {"can": consolidate_commuting(rebased), "cx": rebase_to_cx(consolidate_commuting(rebased, cost=CX_COST))}


def optimize(circuit: QuantumCircuit, method: str) -> dict[str, QuantumCircuit]:
    """The circuit as ``method`` optimizes it, for each instruction set."""
    if method == "input":
        return {"can": rebase_to_canonical(circuit), "cx": circuit}
    if method == "cartanq":
        return cartanq(circuit)
    if method == "qiskit":
        optimized = transpile(circuit, basis_gates=["cx", "u"], optimization_level=3, seed_transpiler=0)
        return {"can": rebase_to_canonical(optimized), "cx": rebase_to_cx(optimized)}
    if method in ("tket", "tket+cartanq"):
        results = {isa: logical_optimize(circuit, synthesize_tk2=isa == "can") for isa in ISAS}
        if method == "tket":
            return results
        for isa, result in results.items():
            body, swaps = split_final_swaps(result)
            results[isa] = cartanq(body)[isa].compose(swaps)
        return results
    raise ValueError(f"unknown method '{method}'")


def run(name: str) -> list[dict]:
    """Rows of the CSV file for one circuit: the input and the results of all methods."""
    circuit = QuantumCircuit.from_qasm_file(CIRCUITS[name])
    start = random_statevector(2**circuit.num_qubits, seed=0)
    expected = start.evolve(circuit).data

    def row(method: str, isa: str, result: QuantumCircuit) -> dict:
        # The state is that of the whole result; counted are its gates without a permutation at the end.
        error = state_distance(expected, Statevector(start).evolve(result).data)
        counted = split_final_swaps(result)[0] if "tket" in method else result
        if (method, isa) != ("input", "cx"):  # the circuit as it is read has any single-qubit gates
            others = set(counted.count_ops()) - {"u", "can" if isa == "can" else "cx"}
            assert not others, f"{name}, {method}, {isa}: gates {sorted(others)} outside of the instruction set"
        values = [name, circuit.num_qubits, method, isa, counted.num_nonlocal_gates(), depth_2q(counted), error]
        return dict(zip(FIELDS, values, strict=True))

    return [row(method, isa, result) for method in METHODS for isa, result in optimize(circuit, method).items()]


def show(rows: list[dict]) -> None:
    """One table per instruction set, with the geometric mean of the ratios to the input at its end."""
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
        table = PrettyTable(["circuit", "qubits", *head], title=f"Optimization for {title}")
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

    wins = {isa: dict.fromkeys(methods, 0) for isa in ISAS}
    for isa in ISAS:
        for circuit in circuits:
            counts = {method: int(values[circuit, method, isa]["count"]) for method in methods}
            for method in methods:
                wins[isa][method] += counts[method] == min(counts.values())
    for isa, title in ISAS.items():
        best = ", ".join(f"{METHODS[method]} {wins[isa][method]}" for method in methods)
        print(f"Circuits with the fewest two-qubit gates for {title}, ties included: {best}")

    off = [row for row in rows if float(row["error"]) > TOLERANCE]
    if off:
        print(f"\nResults that deviate from the input circuit by more than {TOLERANCE:g} on a random state:")
        for row in off:
            print(f"  {row['circuit']}, {METHODS[row['method']]}, {ISAS[row['isa']]}: {float(row['error']):.1e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartanQ against Qiskit and TKET on many circuits.")
    parser.add_argument("-c", "--circuits", nargs="+", choices=CIRCUITS, default=list(CIRCUITS))
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    parser.add_argument("-o", "--output", type=Path, default=HERE / "results" / "optimization.csv")
    parser.add_argument("--show", action="store_true", help="only print the tables of --output")
    args = parser.parse_args()

    if not args.show:
        rows = []
        with ProcessPoolExecutor(args.jobs) as executor:
            futures = {executor.submit(run, name): name for name in args.circuits}
            with tqdm(as_completed(futures), total=len(futures), unit="circuit") as progress:
                for future in progress:
                    rows += future.result()
                    progress.set_postfix_str(f"done: {futures[future]}")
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
