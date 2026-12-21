"""Small linear-algebra toolbox shared by the rest of the package.

Conventions
-----------
* Qubit ordering is big-endian: ``np.kron(A, B)`` acts with ``A`` on qubit 1 and
  ``B`` on qubit 2.
* The canonical gate is ``Can(x, y, z) = exp(-i (x XX + y YY + z ZZ))``, the
  convention of the main text of arXiv:2511.06746.

Two-qubit Hamiltonians
----------------------
Any two-qubit Hamiltonian splits into an identity offset, single-qubit terms
and a purely two-body part. Single-qubit basis changes bring the two-body part
to the *normal form* ``a XX + b YY + c ZZ`` with ``a >= b >= |c|``::

    H = offset * I + h1 ⊗ I + I ⊗ h2 + (u1 ⊗ u2)(a XX + b YY + c ZZ)(u1 ⊗ u2)†

``(a, b, c)`` are the canonical coupling coefficients; they decide how fast a
device can generate entanglement, and ``g = a + b + |c|`` is used as the
coupling strength when comparing platforms. :func:`normalize_hamiltonian` computes it.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass

import numpy as np
import scipy.linalg

__all__ = [
    "I2",
    "X",
    "Y",
    "Z",
    "XX",
    "YY",
    "ZZ",
    "SWAP",
    "NormalForm",
    "canonical_hamiltonian",
    "canonical_unitary",
    "equal_up_to_global_phase",
    "evolution_operator",
    "infidelity",
    "kron_factor",
    "local_hamiltonian",
    "normalize_hamiltonian",
    "random_hermitian",
    "random_special_unitary",
    "random_unitary",
    "su2_from_so3",
    "xx_coupling",
    "xxz_coupling",
    "xy_coupling",
]

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = (X, Y, Z)
_PAULI_BASIS = (I2, *PAULIS)

XX = np.kron(X, X)
YY = np.kron(Y, Y)
ZZ = np.kron(Z, Z)
PAULI_PAIRS = (XX, YY, ZZ)

SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)


def canonical_unitary(x: float, y: float, z: float) -> np.ndarray:
    """Return ``Can(x, y, z) = exp(-i (x XX + y YY + z ZZ))``."""
    gate = np.eye(4, dtype=complex)
    for angle, pauli_pair in zip((x, y, z), PAULI_PAIRS):
        gate = gate @ (np.cos(angle) * np.eye(4) - 1j * np.sin(angle) * pauli_pair)
    return gate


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


def local_hamiltonian(h1: np.ndarray, h2: np.ndarray) -> np.ndarray:
    """Return ``h1 ⊗ I + I ⊗ h2``."""
    return np.kron(h1, I2) + np.kron(I2, h2)


def evolution_operator(hamiltonian: np.ndarray, time: float) -> np.ndarray:
    """Return ``exp(-i * time * hamiltonian)`` for a Hermitian ``hamiltonian``."""
    hamiltonian = np.asarray(hamiltonian, dtype=complex)
    energies, states = np.linalg.eigh((hamiltonian + hamiltonian.conj().T) / 2)
    return (states * np.exp(-1j * time * energies)) @ states.conj().T


def infidelity(u: np.ndarray, v: np.ndarray) -> float:
    """Return ``1 - |Tr(u† v)| / dim``, which is insensitive to a global phase."""
    u = np.asarray(u)
    v = np.asarray(v)
    return max(0.0, float(1.0 - abs(np.vdot(u, v)) / u.shape[0]))


def equal_up_to_global_phase(u: np.ndarray, v: np.ndarray, atol: float = 1e-9) -> bool:
    """Whether ``u = e^{i phi} v`` entrywise within ``atol``."""
    u = np.asarray(u, dtype=complex)
    v = np.asarray(v, dtype=complex)
    overlap = np.vdot(v, u)
    if abs(overlap) < 1e-300:
        return bool(np.allclose(u, v, atol=atol, rtol=0))
    return bool(np.allclose(u, (overlap / abs(overlap)) * v, atol=atol, rtol=0))


def to_su2(matrix: np.ndarray) -> np.ndarray:
    """Rescale a multiple of a single-qubit unitary to determinant one.

    Both ``u`` and ``-u`` qualify. The first of ``Re u[0, 0]``, ``Im u[0, 0]``, ``Re u[1, 0]``
    and ``Im u[1, 0]`` that is not negligible is made positive, so that round-off in the input
    cannot change the sign. A plain ``m / sqrt(det m)`` does not have this property: where
    ``det m`` is negative, the sign of its round-off-sized imaginary part selects the branch
    of the square root.
    """
    u = matrix / np.sqrt(scipy.linalg.det(matrix))
    for component in (u[0, 0].real, u[0, 0].imag, u[1, 0].real, u[1, 0].imag):
        if abs(component) > 1e-9:
            return -u if component < 0 else u
    return u


def _stable_angle(angle: float) -> float:
    """An angle modulo 2π in ``(-π, π]``: zero where it is negligible, and π rather than -π."""
    angle = math.remainder(angle, 2 * math.pi)
    if abs(angle) < 1e-13:
        return 0.0
    return angle + 2 * math.pi if angle < -math.pi + 1e-9 else angle


def u_angles(unitary: np.ndarray) -> tuple[float, float, float, float]:
    """Angles and phase with ``unitary = e^{i phase} U(theta, phi, lam)``, stable against round-off.

    ``U`` is the ``UGate`` of Qiskit::

        U(θ, φ, λ) = [[cos(θ/2), -e^{iλ} sin(θ/2)], [e^{iφ} sin(θ/2), e^{i(φ+λ)} cos(θ/2)]]

    A matrix does not always determine the angles: only ``φ + λ`` matters where ``θ = 0`` and
    only ``φ - λ`` where ``θ = π``, and an angle of π is as good as -π. Here ``φ = 0`` in the
    first case and ``λ = 0`` in the second, ``φ`` and ``λ`` lie in ``(-π, π]``, and angles below
    1e-13 are zero. Round-off in the matrix then cannot pick other angles or turn a zero into
    a small number. Qiskit compares the parameters of gates with a relative tolerance, for which
    circuits made with these angles from matrices that differ by round-off are equal.
    """
    a, b, c, d = (complex(entry) for entry in np.asarray(unitary).ravel())
    theta = 2 * math.atan2(abs(c), abs(a))
    # φ + λ from the two entries with cos(θ/2) and φ - λ from the two with sin(θ/2): an entry
    # that is small spoils only the angle that hardly matters.
    total, difference = cmath.phase(d * a.conjugate()), cmath.phase(-c * b.conjugate())
    if theta < 1e-13:
        theta, phi, lam = 0.0, 0.0, _stable_angle(total)
    elif math.pi - theta < 1e-13:
        theta, phi, lam = math.pi, _stable_angle(difference), 0.0
    else:
        phi = (total + difference) / 2
        if math.cos(phi - cmath.phase(c * a.conjugate())) < 0:  # both angles are off by π
            phi += math.pi
        phi, lam = _stable_angle(phi), _stable_angle(total - phi)
    phase = cmath.phase(a) if theta < 2 else cmath.phase(-b) - lam
    return theta, phi, lam, phase


def kron_factor(gate: np.ndarray) -> tuple[np.ndarray, np.ndarray, complex]:
    """Factor a 4x4 product operator as ``phase * kron(a, b)`` with ``a, b`` in SU(2).

    ``gate`` must be (numerically) a tensor product of two single-qubit
    unitaries; a ``ValueError`` is raised otherwise.
    """
    gate = np.asarray(gate, dtype=complex)
    # gate[2i+k, 2j+l] = a[i, j] * b[k, l]  ->  rank-one matrix indexed by (ij, kl).
    rearranged = gate.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4)
    left, singular, right = np.linalg.svd(rearranged)
    if singular[1] > 1e-6 * singular[0]:
        raise ValueError("operator is not a tensor product of single-qubit operators")
    a = to_su2(left[:, 0].reshape(2, 2))
    b = to_su2(right[0].reshape(2, 2))
    phase = np.vdot(np.kron(a, b), gate) / 4
    return a, b, complex(phase / abs(phase))


def su2_from_so3(rotation: np.ndarray) -> np.ndarray:
    """Return ``u`` in SU(2) with ``u σ_k u† = Σ_j rotation[j, k] σ_j``.

    The answer is unique up to an overall sign.
    """
    r = np.asarray(rotation, dtype=float)
    trace = r[0, 0] + r[1, 1] + r[2, 2]
    # Shepperd's method: pick the largest of the four quaternion components.
    if trace > 0:
        s = 2.0 * np.sqrt(1.0 + trace)
        q = (s / 4, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s)
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = ((r[2, 1] - r[1, 2]) / s, s / 4, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s)
    elif r[1, 1] >= r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = ((r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, s / 4, (r[1, 2] + r[2, 1]) / s)
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = ((r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, s / 4)
    q = np.asarray(q) / np.linalg.norm(q)
    return q[0] * I2 - 1j * (q[1] * X + q[2] * Y + q[3] * Z)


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


def normalize_hamiltonian(hamiltonian: np.ndarray) -> NormalForm:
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
        if scipy.linalg.det(rotation) < 0:  # improper: move the reflection into c
            rotation[:, 2] *= -1
            singular[2] *= -1
    a, b, c = (float(s) for s in singular)
    return NormalForm(a, b, c, h1, h2, su2_from_so3(r1), su2_from_so3(r2), offset)


def random_unitary(dim: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Sample a Haar-random ``dim x dim`` unitary.

    This is the factor ``Q`` of the QR decomposition of a matrix of independent complex Gaussian
    numbers, times the phases of the diagonal of ``R`` (Mezzadri, arXiv:math-ph/0609050). Without
    these phases the result depends on the conventions of the QR routine and is not uniform.
    """
    rng = np.random.default_rng(rng)
    ginibre = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(ginibre)
    diagonal = np.diag(r)
    return q * (diagonal / np.abs(diagonal))


def random_special_unitary(dim: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Sample a Haar-random element of SU(dim).

    This is the unitary that :func:`random_unitary` returns for the same ``rng``, divided by a
    root of its determinant.
    """
    u = random_unitary(dim, rng)
    return u / scipy.linalg.det(u) ** (1.0 / dim)


def random_hermitian(dim: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Sample a Hermitian matrix with Gaussian entries (GUE, unnormalized)."""
    rng = np.random.default_rng(rng)
    m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return (m + m.conj().T) / 2
