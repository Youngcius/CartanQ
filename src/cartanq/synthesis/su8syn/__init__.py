"""Synthesis of three-qubit unitaries, i.e. of SU(8), into circuits over given two-qubit gates.

* :func:`three_qubit_unitary_to_circuit`: any set of two-qubit gates, with their arrangement
  searched for or given as a template, and everything free in it fitted numerically.
"""

from .generic import three_qubit_unitary_to_circuit

__all__ = ["three_qubit_unitary_to_circuit"]
