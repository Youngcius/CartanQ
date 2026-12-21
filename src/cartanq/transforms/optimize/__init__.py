"""Optimization that keeps every gate on its qubits: for circuits before or after routing.

* :func:`merge_commuting`, :class:`MergeCommuting`: one canonical gate for the gates on the same
  pair of qubits, also if gates that commute with them are in between;
* :func:`merge_locals`, :class:`MergeLocals`: fewer single-qubit gates, by moving them through the
  two-qubit gates that let them pass.
"""

from .commuting import MergeCommuting, merge_commuting
from .gauge import MergeLocals, merge_locals

__all__ = ["MergeCommuting", "MergeLocals", "merge_commuting", "merge_locals"]
