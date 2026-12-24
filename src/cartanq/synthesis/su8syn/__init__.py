"""Synthesis of three-qubit unitaries, i.e. of SU(8), into circuits over given two-qubit gates.

* :func:`synthesize_3q`: any set of two-qubit gates, with their arrangement searched for or given
  as a template, and everything free in it fitted numerically.
"""

from .generic import synthesize_3q

__all__ = ["synthesize_3q"]
