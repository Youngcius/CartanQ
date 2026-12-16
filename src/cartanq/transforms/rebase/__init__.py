"""Changing the gate set of a circuit.

* :mod:`~cartanq.transforms.rebase.isa`: canonical, √iSWAP, B, discrete ZZ-phase and custom gates;
* :mod:`~cartanq.transforms.rebase.clifford`: CX, iSWAP and named gates for Clifford circuits;
* :mod:`~cartanq.transforms.rebase.tket`: rebase to TK2 and optimization with TKET (optional).
"""

from .clifford import CliffordSynthesis, synthesize_clifford_circuit
from .isa import (
    BSynthesis,
    CanonicalSynthesis,
    CustomSynthesis,
    SQiSWSynthesis,
    ZZPhaseSynthesis,
    normalize_canonical,
    rebase_to_b,
    rebase_to_canonical,
    rebase_to_custom,
    rebase_to_sqisw,
    rebase_to_zzphase,
)
from .tket import logical_optimize, qiskit_to_tket, rebase_to_tk2, tket_to_qiskit

__all__ = [
    "BSynthesis",
    "CanonicalSynthesis",
    "CliffordSynthesis",
    "CustomSynthesis",
    "SQiSWSynthesis",
    "ZZPhaseSynthesis",
    "logical_optimize",
    "normalize_canonical",
    "qiskit_to_tket",
    "rebase_to_b",
    "rebase_to_canonical",
    "rebase_to_custom",
    "rebase_to_sqisw",
    "rebase_to_tk2",
    "rebase_to_zzphase",
    "synthesize_clifford_circuit",
    "tket_to_qiskit",
]
