"""Generate the benchmark circuits of ``circuit_names.yaml`` as ``circuits/<name>.qasm``.

The circuits are those of MQT Bench, selected in ``examples/mqt_bench_circuits.ipynb``; the QFT is
Qiskit's ``synth_qft_full`` without the SWAPs at its end. Final measurements and barriers are
removed, and all gates are decomposed into CX and the single-qubit gates of ``BASIS_GATES``,
without optimization.

    python benchmarks/gene_circuits.py        # needs mqt.bench and pyyaml
"""

from pathlib import Path

import yaml
from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.synthesis import synth_qft_full
from qiskit.transpiler.passes import RemoveBarriers

CIRCUIT_SIZE = 12  # default; multiplier needs a multiple of 4, adder and copula an even number
# Other sizes than the default, by the name in MQT Bench. grover and qwalk have thousands of gates at 8 qubits already.
SPECIAL_SIZES = {"graphstate": 20, "wstate": 20, "vqe_su2": 20, "grover": 6, "qwalk": 6}
SEED = 10  # of the random circuits, graphs and angles; 10 is the default of MQT Bench, but graphstate has none
BASIS_GATES = ["cx", "h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "rz"]

HERE = Path(__file__).resolve().parent


def build_circuit(benchmark: str) -> QuantumCircuit:
    """The circuit of MQT Bench with this name, over ``BASIS_GATES`` and without measurements."""
    size = SPECIAL_SIZES.get(benchmark, CIRCUIT_SIZE)
    if benchmark == "qft":
        qc = synth_qft_full(size, do_swaps=False)
    else:
        # For INDEP, MQT Bench lets Qiskit assume that all qubits start in |0>. The multiplier then borrows
        # qubits of its inputs as ancillas and gives wrong products, so that its gate is decomposed below.
        level = BenchmarkLevel.ALG if benchmark == "multiplier" else BenchmarkLevel.INDEP
        # opt_level=0: the default 2 merges single-qubit gates into u gates, which become more gates here
        qc = get_benchmark(benchmark, level=level, circuit_size=size, opt_level=0, seed=SEED)
    qc.remove_final_measurements()
    qc = RemoveBarriers()(qc)
    qc = transpile(qc, basis_gates=BASIS_GATES, optimization_level=0, qubits_initially_zero=False)
    if others := set(qc.count_ops()) - set(BASIS_GATES):  # e.g. measurements within the circuit
        raise ValueError(f"{benchmark} has operations outside of the basis: {sorted(others)}")

    # One register q: TKET sorts the qubits by the names of their registers.
    flat = QuantumCircuit(qc.num_qubits)
    return flat.compose(qc)


def main() -> None:
    names = yaml.safe_load((HERE / "circuit_names.yaml").read_text())
    folder = HERE / "circuits"
    folder.mkdir(exist_ok=True)
    print(f"{'name':<12}{'qubits':>9}{'cx':>9}{'depth2q':>9}")
    for name, benchmark in names.items():
        qc = build_circuit(benchmark)
        qasm2.dump(qc, folder / f"{name}.qasm")
        cx = qc.count_ops().get("cx", 0)
        print(f"{name:<12}{qc.num_qubits:>9}{cx:>9}{qc.depth(lambda instr: instr.operation.num_qubits > 1):>9}")


if __name__ == "__main__":
    main()
