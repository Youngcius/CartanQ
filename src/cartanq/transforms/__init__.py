"""Circuit transformations.

* :mod:`~cartanq.transforms.rebase`: changing the gate set;
* :mod:`~cartanq.transforms.mapping`: qubit mapping (Canopus, SABRE) and the merging of SWAPs.

This subpackage imports Qiskit, so ``import cartanq`` loads it only on first use.
"""

from . import mapping, rebase

__all__ = ["mapping", "rebase"]
