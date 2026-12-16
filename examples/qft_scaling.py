"""Two-qubit gates of a QFT that Canopus maps onto a chain, by the number of qubits.

A QFT on n qubits has n(n-1)/2 controlled phases. On a chain each can be merged with the SWAP that
the next ones need, so that the mapping does not have to add a single two-qubit gate.

    python examples/qft_scaling.py [largest number of qubits]
"""

import sys
import time

from _rebase_common import two_qubit_gates
from _route_common import device
from qiskit.synthesis import synth_qft_full

from cartanq.transforms.mapping import map_to_target

if __name__ == "__main__":
    largest = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    print(f"{'qubits':>6}{'n(n-1)/2':>10}{'Canopus':>9}{'time':>9}")
    for n in range(4, largest + 1):
        start = time.perf_counter()
        circuit = synth_qft_full(n, do_swaps=False)
        mapped = map_to_target(circuit, device("chain", n, "cx"), absorb=True, seed=123)
        seconds = time.perf_counter() - start
        print(f"{n:>6}{n * (n - 1) // 2:>10}{len(two_qubit_gates(mapped)):>9}{seconds:>7.1f} s")
