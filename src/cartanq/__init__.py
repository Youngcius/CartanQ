"""CartanQ: a Cartan-based toolkit for quantum compilation and pulse control.

Up to single-qubit gates, a two-qubit gate is a point ``(x, y, z)`` of the Weyl chamber (its KAK
decomposition) and a two-qubit coupling Hamiltonian a normal form ``a XX + b YY + c ZZ``. The
parts of the package build on these two decompositions:

* :mod:`cartanq.linalg`: the two decompositions themselves, i.e. the KAK decomposition with the
  Weyl chamber and the normal form of Hamiltonians, and the linear algebra around them;
* :mod:`cartanq.pulse`: the AshN scheme, time-optimal pulses for any two-qubit gate under any
  coupling Hamiltonian (Algorithm 1 of arXiv:2511.06746), and its solver; microwave pulses for
  single-qubit gates;
* :mod:`cartanq.gates`: two-qubit gates as Qiskit gates, the evolution of an AshN pulse among
  them;
* :mod:`cartanq.synthesis`: unitaries on two or three qubits as circuits over given two-qubit
  gates, and what a gate costs in them;
* :mod:`cartanq.transforms`: whole circuits: rebase to another gate set, qubit mapping (Canopus,
  arXiv:2511.04608), merging of gates, resynthesis of gates on three qubits, lowering of gates
  to pulses;
* :mod:`cartanq.utils`: helpers for circuits, coupling maps of common devices.

What all parts share is at the top level: the decompositions of gates and Hamiltonians, the
common couplings, and :class:`AshN`, whose durations are the cost of a gate on a device::

    import cartanq
    from qiskit.circuit.library import CXGate

    cartanq.weyl_coordinates(CXGate().to_matrix())      # [π/4, 0, 0]
    scheme = cartanq.AshN(cartanq.xy_coupling(g=1.0))
    pulse = scheme.implement(CXGate())                  # any 4x4 unitary
    pulse.tau, pulse.omega1, pulse.omega2, pulse.delta, pulse.subscheme
    pulse.unitary()                                     # equals the CNOT

The gates of :mod:`cartanq.gates` are at the top level as well, ``cartanq.CanonicalGate``,
``cartanq.SQiSWGate``, ``cartanq.BGate`` and ``cartanq.AshNGate``, and so is every function of
:mod:`cartanq.synthesis` and :mod:`cartanq.transforms` that takes a matrix or a circuit::

    circuit = cartanq.rebase_to_canonical(circuit)
    circuit = cartanq.optimize_locals(cartanq.consolidate_commuting(circuit))
    cartanq.two_qubit_unitary_to_cx_circuit(unitary)
    pulses = cartanq.lower_to_ashn(circuit, cartanq.xy_coupling(g=1.0))

The passes behind these functions, e.g. ``OptimizeLocals``, are in the subpackages of
:mod:`cartanq.transforms`, the solver of the AshN scheme is in :mod:`cartanq.pulse`, and the
helpers are in :mod:`cartanq.linalg` and :mod:`cartanq.utils`. ``gates``, ``synthesis`` and
``transforms`` need Qiskit and are loaded on first use, as are their names at the top level, so
that ``import cartanq`` loads NumPy and SciPy only.
"""

from importlib import import_module
from typing import TYPE_CHECKING

from . import linalg, pulse, utils
from .linalg import (
    KAKDecomposition,
    NormalForm,
    canonical_decompose,
    canonical_hamiltonian,
    canonical_unitary,
    canonicalize_coordinates,
    in_weyl_chamber,
    mirror_coordinates,
    normalize_hamiltonian,
    weyl_coordinates,
    xx_coupling,
    xxz_coupling,
    xy_coupling,
)
from .pulse.ashn import AshN, AshNPulse
from .pulse.pmw import pmw_pulses

if TYPE_CHECKING:  # lets editors resolve what is loaded lazily
    from . import gates, synthesis, transforms
    from .gates import AshNGate, BGate, CanonicalGate, SQiSWGate
    from .synthesis import (
        SynthesisCost,
        three_qubit_unitary_to_circuit,
        two_qubit_unitary_to_b_circuit,
        two_qubit_unitary_to_canonical_circuit,
        two_qubit_unitary_to_circuit,
        two_qubit_unitary_to_cx_circuit,
        two_qubit_unitary_to_cz_circuit,
        two_qubit_unitary_to_sqisw_circuit,
        two_qubit_unitary_to_zzphase_circuit,
    )
    from .transforms.lowering import lower_to_ashn
    from .transforms.mapping import map_to_target
    from .transforms.optimize import (
        absorb_swaps,
        consolidate_commuting,
        logical_optimize,
        optimize_locals,
        resynthesize_blocks,
    )
    from .transforms.rebase import (
        normalize_canonical,
        rebase_to_b,
        rebase_to_canonical,
        rebase_to_custom,
        rebase_to_cx,
        rebase_to_cz,
        rebase_to_sqisw,
        rebase_to_target,
        rebase_to_zzphase,
        synthesize_clifford_circuit,
    )

__version__ = "0.1.0"

__all__ = [
    # modules and subpackages
    "gates",
    "linalg",
    "pulse",
    "synthesis",
    "transforms",
    "utils",
    # two-qubit gates: KAK decomposition and Weyl chamber
    "KAKDecomposition",
    "canonical_decompose",
    "canonical_unitary",
    "canonicalize_coordinates",
    "in_weyl_chamber",
    "mirror_coordinates",
    "weyl_coordinates",
    # two-qubit Hamiltonians: normal form and common couplings
    "NormalForm",
    "canonical_hamiltonian",
    "normalize_hamiltonian",
    "xx_coupling",
    "xxz_coupling",
    "xy_coupling",
    # the AshN scheme; its solver is in cartanq.pulse
    "AshN",
    "AshNPulse",
    # microwave pulses for a single-qubit gate, from cartanq.pulse
    "pmw_pulses",
    # what follows needs Qiskit and is loaded on first use
    # two-qubit gates as Qiskit gates, from cartanq.gates
    "AshNGate",
    "BGate",
    "CanonicalGate",
    "SQiSWGate",
    # unitaries as circuits and the cost of a gate, from cartanq.synthesis
    "SynthesisCost",
    "three_qubit_unitary_to_circuit",
    "two_qubit_unitary_to_b_circuit",
    "two_qubit_unitary_to_canonical_circuit",
    "two_qubit_unitary_to_circuit",
    "two_qubit_unitary_to_cx_circuit",
    "two_qubit_unitary_to_cz_circuit",
    "two_qubit_unitary_to_sqisw_circuit",
    "two_qubit_unitary_to_zzphase_circuit",
    # another gate set for a circuit, from cartanq.transforms.rebase
    "normalize_canonical",
    "rebase_to_b",
    "rebase_to_canonical",
    "rebase_to_custom",
    "rebase_to_cx",
    "rebase_to_cz",
    "rebase_to_sqisw",
    "rebase_to_target",
    "rebase_to_zzphase",
    "synthesize_clifford_circuit",
    # qubit mapping, from cartanq.transforms.mapping
    "map_to_target",
    # optimization of a circuit, from cartanq.transforms.optimize
    "absorb_swaps",
    "consolidate_commuting",
    "logical_optimize",
    "optimize_locals",
    "resynthesize_blocks",
    # from gates to pulses, from cartanq.transforms.lowering
    "lower_to_ashn",
]

_LAZY_MODULES = ("gates", "synthesis", "transforms")
#: Names that the top level takes from a lazily loaded module: the gates, and the functions
#: that take a matrix or a circuit. The passes stay in the subpackages of ``transforms``.
_LAZY_NAMES = {
    "AshNGate": "gates",
    "BGate": "gates",
    "CanonicalGate": "gates",
    "SQiSWGate": "gates",
    "SynthesisCost": "synthesis",
    "three_qubit_unitary_to_circuit": "synthesis",
    "two_qubit_unitary_to_b_circuit": "synthesis",
    "two_qubit_unitary_to_canonical_circuit": "synthesis",
    "two_qubit_unitary_to_circuit": "synthesis",
    "two_qubit_unitary_to_cx_circuit": "synthesis",
    "two_qubit_unitary_to_cz_circuit": "synthesis",
    "two_qubit_unitary_to_sqisw_circuit": "synthesis",
    "two_qubit_unitary_to_zzphase_circuit": "synthesis",
    "normalize_canonical": "transforms.rebase",
    "rebase_to_b": "transforms.rebase",
    "rebase_to_canonical": "transforms.rebase",
    "rebase_to_custom": "transforms.rebase",
    "rebase_to_cx": "transforms.rebase",
    "rebase_to_cz": "transforms.rebase",
    "rebase_to_sqisw": "transforms.rebase",
    "rebase_to_target": "transforms.rebase",
    "rebase_to_zzphase": "transforms.rebase",
    "synthesize_clifford_circuit": "transforms.rebase",
    "map_to_target": "transforms.mapping",
    "absorb_swaps": "transforms.optimize",
    "consolidate_commuting": "transforms.optimize",
    "logical_optimize": "transforms.optimize",
    "optimize_locals": "transforms.optimize",
    "resynthesize_blocks": "transforms.optimize",
    "lower_to_ashn": "transforms.lowering",
}


def __getattr__(name: str):
    if name in _LAZY_MODULES:
        return import_module(f"{__name__}.{name}")
    if name in _LAZY_NAMES:
        value = getattr(import_module(f"{__name__}.{_LAZY_NAMES[name]}"), name)
        globals()[name] = value  # an ordinary attribute from now on
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return [*__all__, "__version__"]
