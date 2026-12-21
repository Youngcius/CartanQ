"""Circuit transformations.

* :mod:`~cartanq.transforms.rebase`: changing the gate set;
* :mod:`~cartanq.transforms.mapping`: qubit mapping (Canopus, SABRE) and the merging of SWAPs;
* :mod:`~cartanq.transforms.optimize`: merging of gates past gates that let them pass;
* :mod:`~cartanq.transforms.approximate`: numerical resynthesis of gates on three qubits.

This subpackage imports Qiskit, so ``import cartanq`` loads it only on first use.
"""

from . import approximate, mapping, optimize, rebase

__all__ = ["approximate", "mapping", "optimize", "rebase"]
