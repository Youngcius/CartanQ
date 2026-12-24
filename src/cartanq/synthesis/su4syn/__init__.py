"""Synthesis of two-qubit unitaries, i.e. of SU(4), into circuits over given two-qubit gates.

* :func:`synthesize_2q`: any set of two-qubit gates, the cheapest sequence with GULPS;
* :func:`synthesize_2q_to_canonical`, :func:`synthesize_2q_to_cx`, :func:`synthesize_2q_to_cz`,
  :func:`synthesize_2q_to_sqisw`, :func:`synthesize_2q_to_b` and :func:`synthesize_2q_to_zzphase`:
  one family of gates each.
"""

from .berkeley import synthesize_2q_to_b
from .canonical import synthesize_2q_to_canonical
from .cx import synthesize_2q_to_cx, synthesize_2q_to_cz
from .generic import synthesize_2q
from .sqisw import synthesize_2q_to_sqisw
from .zzphase import synthesize_2q_to_zzphase

__all__ = [
    "synthesize_2q",
    "synthesize_2q_to_b",
    "synthesize_2q_to_canonical",
    "synthesize_2q_to_cx",
    "synthesize_2q_to_cz",
    "synthesize_2q_to_sqisw",
    "synthesize_2q_to_zzphase",
]
