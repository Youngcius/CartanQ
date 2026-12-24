"""Changing the gate set of a circuit.

* :mod:`~cartanq.transforms.rebase.isa`: canonical, CX, CZ, √iSWAP, B, discrete ZZ-phase and custom
  gates, the gates of a Qiskit ``Target``, and gates on three qubits fitted numerically;
* :mod:`~cartanq.transforms.rebase.clifford`: CX, iSWAP and named gates for Clifford circuits.

For canonical (TK2) gates after TKET's optimization, see
:func:`~cartanq.transforms.optimize.logical_optimize`.
"""

from .clifford import CliffordSynthesis, rebase_to_clifford
from .isa import (
    BSynthesis,
    CanonicalSynthesis,
    CXSynthesis,
    CZSynthesis,
    GenericThreeQubitSynthesis,
    GenericTwoQubitSynthesis,
    SQiSWSynthesis,
    TargetSynthesis,
    ZZPhaseSynthesis,
    rebase,
    rebase_to_b,
    rebase_to_canonical,
    rebase_to_cx,
    rebase_to_cz,
    rebase_to_sqisw,
    rebase_to_target,
    rebase_to_zzphase,
)

__all__ = [
    "BSynthesis",
    "CXSynthesis",
    "CZSynthesis",
    "CanonicalSynthesis",
    "CliffordSynthesis",
    "GenericThreeQubitSynthesis",
    "GenericTwoQubitSynthesis",
    "SQiSWSynthesis",
    "TargetSynthesis",
    "ZZPhaseSynthesis",
    "rebase",
    "rebase_to_b",
    "rebase_to_canonical",
    "rebase_to_clifford",
    "rebase_to_cx",
    "rebase_to_cz",
    "rebase_to_sqisw",
    "rebase_to_target",
    "rebase_to_zzphase",
]
