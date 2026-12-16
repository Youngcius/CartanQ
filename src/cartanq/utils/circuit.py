"""Helpers for Qiskit circuits.

Qiskit is imported inside the functions, because ``import cartanq`` loads this module but not Qiskit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

__all__ = ["qc2mat"]


def qc2mat(qc: QuantumCircuit) -> np.ndarray:
    """Return the matrix of a circuit in the convention of this package, global phase included.

    The first tensor factor is qubit 0 (big-endian), while ``Operator(qc)`` of Qiskit has it last.
    The circuit must not contain measurements or resets.
    """
    from qiskit.quantum_info import Operator

    return Operator(qc).reverse_qargs().to_matrix()
