"""Changing the gate set of a circuit.

* :mod:`~cartanq.transforms.rebase.isa`: canonical, CX, √iSWAP, B, discrete ZZ-phase and custom
  gates, and the gates of a Qiskit ``Target``;
* :mod:`~cartanq.transforms.rebase.clifford`: CX, iSWAP and named gates for Clifford circuits;
* :mod:`~cartanq.transforms.rebase.tket`: rebase to TK2 and optimization with TKET (optional).
"""

from .clifford import CliffordSynthesis, synthesize_clifford_circuit
from .isa import (
    BSynthesis,
    CanonicalSynthesis,
    CXSynthesis,
    SQiSWSynthesis,
    TargetSynthesis,
    TwoQubitSynthesis,
    ZZPhaseSynthesis,
    normalize_canonical,
    rebase_to_b,
    rebase_to_canonical,
    rebase_to_custom,
    rebase_to_cx,
    rebase_to_sqisw,
    rebase_to_target,
    rebase_to_zzphase,
)
from .tket import logical_optimize, rebase_to_tk2

__all__ = [
    "BSynthesis",
    "CXSynthesis",
    "CanonicalSynthesis",
    "CliffordSynthesis",
    "SQiSWSynthesis",
    "TargetSynthesis",
    "TwoQubitSynthesis",
    "ZZPhaseSynthesis",
    "logical_optimize",
    "normalize_canonical",
    "rebase_to_b",
    "rebase_to_canonical",
    "rebase_to_custom",
    "rebase_to_cx",
    "rebase_to_sqisw",
    "rebase_to_target",
    "rebase_to_tk2",
    "rebase_to_zzphase",
    "synthesize_clifford_circuit",
]
