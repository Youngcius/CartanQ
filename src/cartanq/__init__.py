"""CartanQ: a Cartan-based toolkit for quantum compilation and pulse control.

So far it provides the AshN scheme, time-optimal pulse control for arbitrary
two-qubit gates: an implementation of the gate scheme of Algorithm 1 in

    Z. Yang, D. Ding, Q. Ye, C. Huang, J. Chen and Y. Xie,
    "Reconfigurable Quantum Instruction Set Computers for High Performance
    Attainable on Hardware", arXiv:2511.06746.

Given any two-qubit coupling Hamiltonian ``H`` and any target ``U`` in SU(4),
the scheme finds constant local drives ``H1, H2`` and the shortest possible
interaction time ``tau`` such that ``exp(-i tau (H + H1 + H2))`` equals ``U``
up to single-qubit gates.

Quick start::

    import cartanq

    scheme = cartanq.AshN(cartanq.xy_coupling(g=1.0))
    pulse = scheme.synthesize(cartanq.gates.CNOT)
    pulse.tau, pulse.omega1, pulse.omega2, pulse.delta, pulse.subscheme
    pulse.unitary()        # equals CNOT
"""

from . import gates
from .core import DEFAULT_MIRROR_THRESHOLD, AshN, AshNPulse, synthesize
from .hamiltonian import (
    NormalForm,
    canonical_hamiltonian,
    normal_form,
    xx_coupling,
    xy_coupling,
)
from .linalg import (
    canonical_gate,
    equal_up_to_global_phase,
    evolution_operator,
    infidelity,
    random_hermitian,
    random_special_unitary,
    random_unitary,
)
from .solver import (
    DEFAULT_MAX_DRIVE_ANGLE,
    EASolution,
    PulseParameters,
    SingularTargetError,
    Subscheme,
    ea_lhs,
    ea_rhs,
    gate_duration,
    select_subscheme,
    solve_pulse,
)
from .weyl import (
    KAKDecomposition,
    canonical_decompose,
    canonicalize_coordinates,
    in_weyl_chamber,
    mirror_coordinates,
    weyl_coordinates,
)

__version__ = "0.1.0"

__all__ = [
    "DEFAULT_MAX_DRIVE_ANGLE",
    "DEFAULT_MIRROR_THRESHOLD",
    "AshN",
    "AshNPulse",
    "EASolution",
    "KAKDecomposition",
    "NormalForm",
    "PulseParameters",
    "SingularTargetError",
    "Subscheme",
    "canonical_decompose",
    "canonical_gate",
    "canonical_hamiltonian",
    "canonicalize_coordinates",
    "ea_lhs",
    "ea_rhs",
    "equal_up_to_global_phase",
    "evolution_operator",
    "gate_duration",
    "select_subscheme",
    "gates",
    "in_weyl_chamber",
    "infidelity",
    "mirror_coordinates",
    "normal_form",
    "random_hermitian",
    "random_special_unitary",
    "random_unitary",
    "solve_pulse",
    "synthesize",
    "weyl_coordinates",
    "xx_coupling",
    "xy_coupling",
]
