"""Map a quantum Fourier transform (without the final SWAPs) onto a device: SABRE against Canopus.

    python examples/route_qft.py 6
    python examples/route_qft.py 9 --topology square --isa can --coupling xy
"""

import argparse

from _route_common import COUPLINGS, GATE_SETS, TOPOLOGIES, compare_mappings, device, pulse_cost
from qiskit.synthesis import synth_qft_full

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Map a QFT circuit with SABRE and Canopus.")
    parser.add_argument("num_qubits", type=int, nargs="?", default=6)
    parser.add_argument("-t", "--topology", choices=TOPOLOGIES, default="chain")
    parser.add_argument("-i", "--isa", choices=[*GATE_SETS, "can"], default="cx", help="gate set")
    parser.add_argument(
        "-c", "--coupling", choices=list(COUPLINGS), default="xx", help="only for --isa can"
    )
    args = parser.parse_args()
    compare_mappings(
        synth_qft_full(args.num_qubits, do_swaps=False),
        device(args.topology, args.num_qubits, args.isa),
        pulse_cost(args.coupling) if args.isa == "can" else None,
    )
