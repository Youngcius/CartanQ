"""Two-qubit coupling Hamiltonians and their normal form.

Any two-qubit Hamiltonian splits into an identity offset, single-qubit terms
and a purely two-body part. Single-qubit basis changes bring the two-body part
to the *normal form* ``a XX + b YY + c ZZ`` with ``a >= b >= |c|``::

    H = offset * I + h1 ⊗ I + I ⊗ h2 + (u1 ⊗ u2)(a XX + b YY + c ZZ)(u1 ⊗ u2)†

``(a, b, c)`` are the canonical coupling coefficients; they decide how fast a
device can generate entanglement, and ``g = a + b + |c|`` is used as the
coupling strength when comparing platforms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linalg import I2, PAULI_PAIRS, PAULIS, determinant, local_hamiltonian, su2_from_so3

__all__ = [
    "NormalForm",
    "canonical_hamiltonian",
    "normal_form",
    "xx_coupling",
    "xy_coupling",
    "xxz_coupling",
]

_PAULI_BASIS = (I2, *PAULIS)


def canonical_hamiltonian(a: float, b: float, c: float) -> np.ndarray:
    """Return ``a XX + b YY + c ZZ``."""
    return sum(coef * pair for coef, pair in zip((a, b, c), PAULI_PAIRS))


def xy_coupling(g: float = 1.0) -> np.ndarray:
    """``(g/2)(XX + YY)``: flux-tunable transmons after the rotating-wave approximation."""
    return canonical_hamiltonian(g / 2, g / 2, 0.0)


def xx_coupling(g: float = 1.0) -> np.ndarray:
    """``g XX``: trapped ions, or capacitively coupled transmons in the lab frame."""
    return canonical_hamiltonian(g, 0.0, 0.0)


def xxz_coupling(g: float = 1.0, h: float = 0.0) -> np.ndarray:
    """``(g/2)(XX + YY) + h ZZ``: transmons with residual ZZ, Rydberg atoms, dipolar spins.

    ``h = 0`` is :func:`xy_coupling` and ``h = g/2`` the isotropic Heisenberg exchange. Once
    ``|h| > g/2`` the ZZ term is the largest, so the normal form is ``(|h|, g/2, sign(h) g/2)``.
    """
    return canonical_hamiltonian(g / 2, g / 2, h)


@dataclass(frozen=True)
class NormalForm:
    """Normal form of a two-qubit Hamiltonian (see the module docstring)."""

    a: float
    b: float
    c: float
    h1: np.ndarray
    h2: np.ndarray
    u1: np.ndarray
    u2: np.ndarray
    offset: float = 0.0

    @property
    def coefficients(self) -> tuple[float, float, float]:
        """Canonical coupling coefficients ``(a, b, c)`` with ``a >= b >= |c|``."""
        return (self.a, self.b, self.c)

    @property
    def strength(self) -> float:
        """Coupling strength ``g = a + b + |c|``."""
        return self.a + self.b + abs(self.c)

    def canonical_hamiltonian(self) -> np.ndarray:
        """The two-body part in its normal form, ``a XX + b YY + c ZZ``."""
        return canonical_hamiltonian(self.a, self.b, self.c)

    def hamiltonian(self) -> np.ndarray:
        """Rebuild the original Hamiltonian from the stored pieces."""
        frame = np.kron(self.u1, self.u2)
        return (
            self.offset * np.eye(4)
            + local_hamiltonian(self.h1, self.h2)
            + frame @ self.canonical_hamiltonian() @ frame.conj().T
        )


def normal_form(hamiltonian: np.ndarray) -> NormalForm:
    """Compute the normal form of a 4x4 Hermitian matrix.

    The two-body part ``Σ J[j, k] σ_j ⊗ σ_k`` is diagonalized by a singular
    value decomposition ``J = R1 diag(a, b, c) R2ᵀ`` restricted to proper
    rotations, each of which is the adjoint action of a single-qubit unitary.
    """
    h = np.asarray(hamiltonian, dtype=complex)
    if h.shape != (4, 4):
        raise ValueError(f"expected a 4x4 matrix, got shape {h.shape}")
    if not np.allclose(h, h.conj().T, atol=1e-9 * max(1.0, np.abs(h).max()), rtol=0):
        raise ValueError("Hamiltonian is not Hermitian")

    pauli = np.array(
        [[np.vdot(np.kron(p, q), h).real / 4 for q in _PAULI_BASIS] for p in _PAULI_BASIS]
    )
    offset = float(pauli[0, 0])
    h1 = sum(coef * p for coef, p in zip(pauli[1:, 0], PAULIS))
    h2 = sum(coef * p for coef, p in zip(pauli[0, 1:], PAULIS))

    coupling = pauli[1:, 1:]
    a, b, c = (float(v) for v in np.diag(coupling))
    tol = 1e-12 * max(np.abs(coupling).max(), 1e-300)
    if np.abs(coupling - np.diag([a, b, c])).max() <= tol and a + tol >= b >= abs(c) - tol:
        # Already in normal form: keep the device frame. (The decomposition
        # below is not unique for degenerate couplings such as XY.)
        b = min(b, a)
        c = min(max(c, -b), b)
        identity = np.eye(2, dtype=complex)
        return NormalForm(a, b, c, h1, h2, identity, identity.copy(), offset)

    r1, singular, r2t = np.linalg.svd(coupling)
    r2 = r2t.T
    singular = singular.copy()
    for rotation in (r1, r2):
        if determinant(rotation) < 0:  # improper: move the reflection into c
            rotation[:, 2] *= -1
            singular[2] *= -1
    a, b, c = (float(s) for s in singular)
    return NormalForm(a, b, c, h1, h2, su2_from_so3(r1), su2_from_so3(r2), offset)
