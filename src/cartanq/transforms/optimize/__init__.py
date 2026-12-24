"""Optimization of circuits.

These keep every gate on its qubits, for circuits before or after routing:

* :func:`consolidate_commuting`, :class:`ConsolidateCommuting`: one canonical gate for the gates
  on the same pair of qubits, also if gates that commute with them are in between, by default
  only where that delays no qubit;
* :func:`absorb_swaps`, :class:`AbsorbSwaps`: the same where one of the two gates is a SWAP, for
  the SWAPs of a routed circuit;
* :func:`optimize_locals`, :class:`OptimizeLocals`: fewer single-qubit gates, by moving them
  through the two-qubit gates that let them pass;
* :func:`resynthesize_blocks`, :class:`ResynthesizeBlocks`: blocks of gates on three qubits
  replaced by cheaper circuits on the same pairs of qubits, found by a numerical search.

:func:`logical_optimize` is the optimization of a whole circuit by TKET (optional), to CX or to
canonical gates. It may put gates on other pairs of qubits and is for circuits before routing.
"""

from .commuting import AbsorbSwaps, ConsolidateCommuting, absorb_swaps, consolidate_commuting
from .locals import OptimizeLocals, optimize_locals
from .logical import logical_optimize
from .resynthesis import ResynthesizeBlocks, resynthesize_blocks

__all__ = [
    "AbsorbSwaps",
    "ConsolidateCommuting",
    "OptimizeLocals",
    "ResynthesizeBlocks",
    "absorb_swaps",
    "consolidate_commuting",
    "logical_optimize",
    "optimize_locals",
    "resynthesize_blocks",
]
