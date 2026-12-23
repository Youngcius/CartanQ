"""Optimization of circuits.

These keep every gate on its qubits, for circuits before or after routing:

* :func:`merge_commuting`, :class:`MergeCommuting`: one canonical gate for the gates on the same
  pair of qubits, also if gates that commute with them are in between, by default only where
  that delays no qubit;
* :func:`absorb_swaps`, :class:`AbsorbSwaps`: the same where one of the two gates is a SWAP, for
  the SWAPs of a routed circuit;
* :func:`merge_locals`, :class:`MergeLocals`: fewer single-qubit gates, by moving them through the
  two-qubit gates that let them pass;
* :func:`resynthesize_blocks`, :class:`ResynthesizeBlocks`: blocks of gates on three qubits
  replaced by cheaper circuits on the same pairs of qubits, found by a numerical search.

:func:`logical_optimize` is the optimization of a whole circuit by TKET (optional), to CX or to
canonical gates. It may put gates on other pairs of qubits and is for circuits before routing.
"""

from .commuting import AbsorbSwaps, MergeCommuting, absorb_swaps, merge_commuting
from .gauge import MergeLocals, merge_locals
from .logical import logical_optimize
from .resynthesis import ResynthesizeBlocks, resynthesize_blocks

__all__ = [
    "AbsorbSwaps",
    "MergeCommuting",
    "MergeLocals",
    "ResynthesizeBlocks",
    "absorb_swaps",
    "logical_optimize",
    "merge_commuting",
    "merge_locals",
    "resynthesize_blocks",
]
