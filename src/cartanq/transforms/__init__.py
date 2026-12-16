"""Circuit transformations. So far: :mod:`~cartanq.transforms.rebase`, changing the gate set.

This subpackage imports Qiskit, so ``import cartanq`` loads it only on first use.
"""

from . import rebase

__all__ = ["rebase"]
