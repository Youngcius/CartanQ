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
    from qiskit.circuit.library import CXGate

    scheme = cartanq.AshN(cartanq.xy_coupling(g=1.0))
    pulse = scheme.implement(CXGate())       # any 4x4 unitary
    pulse.tau, pulse.omega1, pulse.omega2, pulse.delta, pulse.subscheme
    pulse.unitary()        # equals the CNOT

The subpackages ``cartanq.basics`` (gates), ``cartanq.synthesis`` (two-qubit unitaries to circuits)
and ``cartanq.transforms`` (rebase of whole circuits) need Qiskit and are loaded on first use.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from .pulse.ashn import DEFAULT_MIRROR_THRESHOLD, AshN, AshNPulse, implement
from .utils.hamiltonian import (
    NormalForm,
    canonical_hamiltonian,
    normal_form,
    xx_coupling,
    xxz_coupling,
    xy_coupling,
)
from .utils.linalg import (
    canonical_unitary,
    equal_up_to_global_phase,
    evolution_operator,
    infidelity,
    random_hermitian,
)
from .pulse.solver import (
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
from .utils.weyl import (
    KAKDecomposition,
    canonical_decompose,
    canonicalize_coordinates,
    in_weyl_chamber,
    mirror_coordinates,
    weyl_coordinates,
)

if TYPE_CHECKING:  # lets editors resolve the lazily loaded subpackages
    from . import basics, synthesis, transforms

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
    "canonical_unitary",
    "canonical_hamiltonian",
    "canonicalize_coordinates",
    "ea_lhs",
    "ea_rhs",
    "equal_up_to_global_phase",
    "evolution_operator",
    "gate_duration",
    "select_subscheme",
    "implement",
    "in_weyl_chamber",
    "infidelity",
    "mirror_coordinates",
    "normal_form",
    "random_hermitian",
    "solve_pulse",
    "weyl_coordinates",
    "xx_coupling",
    "xxz_coupling",
    "xy_coupling",
]

_LAZY_SUBPACKAGES = ("basics", "synthesis", "transforms")


def __getattr__(name: str):
    if name in _LAZY_SUBPACKAGES:
        return import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *_LAZY_SUBPACKAGES})
