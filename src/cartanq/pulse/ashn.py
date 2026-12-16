"""The AshN gate scheme: Algorithm 1 of arXiv:2511.06746.

Given a device coupling Hamiltonian ``H`` and a target two-qubit gate ``U``,
:class:`AshN` returns the shortest interaction time ``tau``, constant local
drive Hamiltonians ``H1, H2`` and single-qubit corrections such that::

    U = e^{i phi} (A1 ⊗ A2) exp(-i tau (H + H1 ⊗ I + I ⊗ H2)) (B1 ⊗ B2).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..utils.hamiltonian import NormalForm, canonical_hamiltonian, normal_form
from ..utils.linalg import SWAP, evolution_operator, infidelity, local_hamiltonian
from ..utils.weyl import _decompose_near, canonical_decompose, weyl_coordinates
from .solver import (
    DEFAULT_MAX_DRIVE_ANGLE,
    PulseParameters,
    SingularTargetError,
    Subscheme,
    gate_duration,
    select_subscheme,
    solve_pulse,
)

__all__ = ["AshN", "AshNPulse", "DEFAULT_MIRROR_THRESHOLD", "implement"]

#: Default L1-norm threshold below which ``mirror="auto"`` mirrors a gate.
#: It sits between ``Can(π/8, 0, 0)`` (kept) and ``Can(π/16, 0, 0)`` (mirrored),
#: as in the QFT example of Fig. 5 of the paper.
DEFAULT_MIRROR_THRESHOLD = 0.3


@dataclass(frozen=True)
class AshNPulse:
    """A synthesized AshN pulse together with its single-qubit corrections.

    The identity realized by the pulse is::

        target = global_phase * (a1 ⊗ a2) exp(-i tau (coupling + h1 ⊗ I + I ⊗ h2)) (b1 ⊗ b2)

    Attributes
    ----------
    target:
        The unitary implemented by this pulse. With ``mirrored=True`` this is
        ``SWAP · U`` for the requested gate ``U``.
    coupling:
        Device coupling Hamiltonian ``H``.
    tau:
        Interaction time (time-optimal).
    h1, h2:
        Constant local drive Hamiltonians applied to qubit 1 and qubit 2 while
        the coupling is on. For a coupling that is not in normal form these
        also cancel its single-qubit terms.
    a1, a2:
        Single-qubit gates applied after the pulse.
    b1, b2:
        Single-qubit gates applied before the pulse.
    global_phase:
        Unit-modulus phase factor.
    parameters:
        The control parameters ``(Omega1, Omega2, delta)`` in the canonical
        frame, together with the subscheme and solver diagnostics.
    mirrored:
        Whether gate mirroring was applied: the pulse then realizes ``SWAP · U``
        and the compiler has to swap the two qubit labels afterward.
    """

    target: np.ndarray
    coupling: np.ndarray
    tau: float
    h1: np.ndarray
    h2: np.ndarray
    a1: np.ndarray
    a2: np.ndarray
    b1: np.ndarray
    b2: np.ndarray
    global_phase: complex
    parameters: PulseParameters
    mirrored: bool = False

    @property
    def omega1(self) -> float:
        return self.parameters.omega1

    @property
    def omega2(self) -> float:
        return self.parameters.omega2

    @property
    def delta(self) -> float:
        return self.parameters.delta

    @property
    def subscheme(self) -> Subscheme:
        return self.parameters.subscheme

    @property
    def coordinates(self) -> tuple[float, float, float]:
        """Weyl coordinate of the implemented gate."""
        return self.parameters.coordinates

    @property
    def rabi_amplitudes(self) -> tuple[float, float]:
        """Rabi amplitudes ``(A1, A2)`` in the canonical frame."""
        return self.parameters.rabi_amplitudes

    def hamiltonian(self) -> np.ndarray:
        """Total Hamiltonian during the pulse, ``H + h1 ⊗ I + I ⊗ h2``."""
        return self.coupling + local_hamiltonian(self.h1, self.h2)

    def evolution(self) -> np.ndarray:
        """The bare two-qubit evolution ``exp(-i tau (H + h1 ⊗ I + I ⊗ h2))``."""
        return evolution_operator(self.hamiltonian(), self.tau)

    def unitary(self) -> np.ndarray:
        """The full gate: evolution dressed with corrections and global phase."""
        return (
            self.global_phase
            * np.kron(self.a1, self.a2)
            @ self.evolution()
            @ np.kron(self.b1, self.b2)
        )

    def infidelity(self) -> float:
        """``1 - |Tr(target† unitary)| / 4``."""
        return infidelity(self.target, self.unitary())

    def coordinate_error(self) -> float:
        """Largest deviation of the realized Weyl coordinate from the target's."""
        return self.parameters.coordinate_error()

    def __repr__(self) -> str:
        x, y, z = self.coordinates
        return (
            f"AshNPulse(subscheme={self.subscheme.value}, tau={self.tau:.6g}, "
            f"omega1={self.omega1:.6g}, omega2={self.omega2:.6g}, delta={self.delta:.6g}, "
            f"coordinates=({x:.6g}, {y:.6g}, {z:.6g}), mirrored={self.mirrored})"
        )


def _is_coordinates(target: np.ndarray) -> bool:
    return target.shape[-1] == 3 and target.shape[-2:] != (4, 4)


class AshN:
    """The AshN gate scheme for a fixed device coupling.

    Parameters
    ----------
    coupling:
        Either a 4x4 Hermitian coupling Hamiltonian (of any form, including
        single-qubit terms) or a triple ``(a, b, c)`` standing for
        ``a XX + b YY + c ZZ``.

    Examples
    --------
    >>> import numpy as np, cartanq
    >>> from qiskit.circuit.library import CXGate
    >>> scheme = cartanq.AshN(cartanq.xy_coupling(g=1.0))
    >>> pulse = scheme.implement(CXGate())
    >>> pulse.subscheme.value, round(pulse.tau / np.pi, 6)
    ('ND', 0.5)
    >>> bool(np.allclose(pulse.unitary(), CXGate()))
    True
    """

    def __init__(self, coupling):
        coupling = np.asarray(coupling)
        if coupling.shape == (3,):
            coupling = canonical_hamiltonian(*(float(v) for v in coupling.real))
        self.coupling: np.ndarray = np.array(coupling, dtype=complex)
        self.normal_form: NormalForm = normal_form(self.coupling)
        if self.normal_form.a <= 1e-14 * max(1.0, np.abs(self.coupling).max()):
            raise ValueError("the Hamiltonian has no two-qubit coupling term")

    @property
    def coefficients(self) -> tuple[float, float, float]:
        """Canonical coupling coefficients ``(a, b, c)``."""
        return self.normal_form.coefficients

    @property
    def strength(self) -> float:
        """Coupling strength ``g = a + b + |c|``."""
        return self.normal_form.strength

    def _coordinates(self, target) -> np.ndarray:
        target = np.asarray(target)
        if _is_coordinates(target):
            return np.asarray(target, dtype=float)
        return weyl_coordinates(target)

    def duration(self, target):
        """Time-optimal duration for ``target``.

        ``target`` is a unitary of shape ``(..., 4, 4)`` or Weyl coordinates of
        shape ``(..., 3)``; leading axes are broadcast.
        """
        return gate_duration(self._coordinates(target), self.coefficients)

    def subscheme(self, target):
        """Subscheme (ND, EA+ or EA-) used for ``target``.

        Accepts the same inputs as :meth:`duration`; a batch gives an array of
        the subscheme names.
        """
        return select_subscheme(self._coordinates(target), self.coefficients)

    def solve(
        self,
        target,
        *,
        polish: bool = True,
        max_drive_angle: float = DEFAULT_MAX_DRIVE_ANGLE,
    ) -> PulseParameters:
        """Control parameters in the canonical frame (lines 3-32 of Algorithm 1).

        ``target`` is a 4x4 unitary or a Weyl coordinate ``(x, y, z)``. The
        result ignores single-qubit corrections; use :meth:`implement` for the
        complete decomposition.
        """
        return solve_pulse(
            self._coordinates(target),
            self.coefficients,
            polish=polish,
            max_drive_angle=max_drive_angle,
        )

    def implement(
        self,
        target: np.ndarray,
        *,
        mirror: bool | str = False,
        mirror_threshold: float = DEFAULT_MIRROR_THRESHOLD,
        polish: bool = True,
        max_drive_angle: float = DEFAULT_MAX_DRIVE_ANGLE,
    ) -> AshNPulse:
        """Run Algorithm 1 for a target two-qubit unitary.

        Parameters
        ----------
        target:
            4x4 unitary ``U``.
        mirror:
            ``False`` implements ``U`` itself. ``True`` implements ``SWAP · U``
            instead (gate mirroring, Section 4.3). ``"auto"`` mirrors the gates
            that would need excessive drives: near-identity gates, whose Weyl
            coordinate has ``x + y + |z| <= mirror_threshold`` and whose drive
            amplitudes grow like ``1 / tau``, and gates for which no pulse
            within ``max_drive_angle`` is found.
        mirror_threshold:
            Threshold used by ``mirror="auto"``.
        polish, max_drive_angle:
            Passed to :func:`cartanq.solve_pulse`.

        Raises
        ------
        SingularTargetError
            If the (possibly mirrored) target needs a drive beyond
            ``max_drive_angle``.
        """
        unitary = np.asarray(target, dtype=complex)
        if unitary.shape != (4, 4):
            raise ValueError(f"expected a 4x4 unitary, got shape {unitary.shape}")
        options = {"polish": polish, "max_drive_angle": max_drive_angle}
        if mirror == "auto":
            x, y, z = weyl_coordinates(unitary)
            if x + y + abs(z) > mirror_threshold:
                try:
                    return self._implement(unitary, False, options)
                except SingularTargetError:
                    pass
            return self._implement(SWAP @ unitary, True, options)
        if not isinstance(mirror, (bool, np.bool_)):
            raise ValueError("mirror must be True, False or 'auto'")
        if mirror:
            return self._implement(SWAP @ unitary, True, options)
        return self._implement(unitary, False, options)

    def _implement(self, unitary: np.ndarray, mirrored: bool, options: dict) -> AshNPulse:
        nf = self.normal_form
        outer = canonical_decompose(unitary)  # line 1
        params = solve_pulse(outer.coordinates, nf.coefficients, **options)  # lines 3-32
        drive1, drive2 = params.drive_hamiltonians()  # line 33
        inner = _decompose_near(params.unitary(), outer.coordinates)  # line 34

        u1, u2 = nf.u1, nf.u2
        h1 = u1 @ drive1 @ u1.conj().T - nf.h1  # line 35
        h2 = u2 @ drive2 @ u2.conj().T - nf.h2
        a1 = outer.a1 @ inner.a1.conj().T @ u1.conj().T  # line 36
        a2 = outer.a2 @ inner.a2.conj().T @ u2.conj().T
        b1 = u1 @ inner.b1.conj().T @ outer.b1  # line 37
        b2 = u2 @ inner.b2.conj().T @ outer.b2

        evolution = evolution_operator(self.coupling + local_hamiltonian(h1, h2), params.tau)
        overlap = np.vdot(np.kron(a1, a2) @ evolution @ np.kron(b1, b2), unitary)
        if 1 - abs(overlap) / 4 > 1e-8:
            raise RuntimeError(
                "AshN synthesis did not converge "
                f"(infidelity {1 - abs(overlap) / 4:.3e}); please report this target"
            )
        return AshNPulse(
            target=unitary,
            coupling=self.coupling,
            tau=params.tau,
            h1=h1,
            h2=h2,
            a1=a1,
            a2=a2,
            b1=b1,
            b2=b2,
            global_phase=complex(overlap / abs(overlap)),
            parameters=params,
            mirrored=mirrored,
        )


def implement(target: np.ndarray, coupling, **kwargs) -> AshNPulse:
    """Shorthand for ``AshN(coupling).implement(target, **kwargs)``."""
    return AshN(coupling).implement(target, **kwargs)
