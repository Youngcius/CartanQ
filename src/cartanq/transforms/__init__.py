"""Circuit transformations.

* :mod:`~cartanq.transforms.rebase`: changing the gate set;
* :mod:`~cartanq.transforms.mapping`: qubit mapping (Canopus, SABRE) and the merging of SWAPs;
* :mod:`~cartanq.transforms.optimize`: merging of gates past gates that let them pass, cheaper
  circuits for blocks of gates on three qubits, and the optimization of TKET;
* :mod:`~cartanq.transforms.lowering`: from gates to pulses, AshN pulses for the two-qubit gates
  and microwave pulses for the single-qubit gates.

This subpackage imports Qiskit, so ``import cartanq`` loads it only on first use.
"""

from . import lowering, mapping, optimize, rebase

__all__ = ["lowering", "mapping", "optimize", "rebase"]
