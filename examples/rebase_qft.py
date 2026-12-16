"""Rebase a quantum Fourier transform (without the final SWAPs) to every gate set, under XX coupling."""

from _rebase_common import compare_gate_sets
from qiskit.synthesis import synth_qft_full

import cartanq

NUM_QUBITS = 4

if __name__ == "__main__":
    compare_gate_sets(synth_qft_full(NUM_QUBITS, do_swaps=False), cartanq.AshN(cartanq.xx_coupling(1.0)))
