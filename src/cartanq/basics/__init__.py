"""Basic objects. So far: two-qubit gates as Qiskit gates.

This subpackage imports Qiskit, so ``import cartanq`` does not load it.
"""

from .gates import BGate, CanonicalGate, SQiSWGate

__all__ = ["BGate", "CanonicalGate", "SQiSWGate"]
