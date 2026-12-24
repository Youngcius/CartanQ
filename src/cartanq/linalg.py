"""Linear algebra shared by the rest of the package: a small toolbox, the canonical (KAK) decomposition
of two-qubit gates with the Weyl chamber, and the normal form of two-qubit Hamiltonians.

Conventions
-----------
* Qubit ordering is big-endian: ``np.kron(A, B)`` acts with ``A`` on qubit 1 and
  ``B`` on qubit 2.
* The canonical gate is ``Can(x, y, z) = exp(-i (x XX + y YY + z ZZ))``, the
  convention of the main text of arXiv:2511.06746.

Two-qubit gates
---------------
Every ``U`` in U(4) can be written as::

    U = e^{i phi} (A1 ⊗ A2) Can(x, y, z) (B1 ⊗ B2),

with single-qubit gates ``A1, A2, B1, B2`` in SU(2) and a unique *Weyl
coordinate* ``(x, y, z)`` in the Weyl chamber

    W = {π/4 >= x >= y >= |z|,  z >= 0 if x = π/4}.

Two gates are locally equivalent (differ by single-qubit gates only) iff they
share the same Weyl coordinate. :func:`canonical_decompose` computes the decomposition and
:func:`weyl_coordinates` the coordinate alone.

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
from itertools import pairwise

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
    "CouplingNormalForm",
    "KAKDecomposition",
    "canonical_decompose",
    "canonical_hamiltonian",
    "canonical_unitary",
    "canonicalize_coordinates",
    "check_unitary",
    "equal_up_to_global_phase",
    "evolution_operator",
    "in_weyl_chamber",
    "infidelity",
    "kron_factor",
    "local_hamiltonian",
    "mirror_coordinates",
    "normalize_hamiltonian",
    "random_hermitian",
    "random_special_unitary",
    "random_unitary",
    "su2_from_so3",
    "weyl_coordinates",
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

SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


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


def check_unitary(u: np.ndarray, dim: int | None = None) -> np.ndarray:
    """Return ``u`` as a complex array; raise ``ValueError`` if it is not a unitary matrix.

    With ``dim``, the matrix has to be ``dim x dim``.
    """
    u = np.asarray(u, dtype=complex)
    if dim is not None and u.shape != (dim, dim):
        raise ValueError(f"expected a matrix of size {dim}x{dim}, got shape {u.shape}")
    if u.ndim != 2 or u.shape[0] != u.shape[1]:
        raise ValueError(f"expected a square matrix, got shape {u.shape}")
    if not np.allclose(u.conj().T @ u, np.eye(len(u)), atol=1e-8, rtol=0):
        raise ValueError("matrix is not unitary")
    return u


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


def _matrix_key(matrix: np.ndarray, decimals: int = 12) -> bytes:
    """A key for caching what was computed for a matrix, the same for matrices equal up to round-off.

    The entries are rounded to ``decimals`` places and ``-0.0`` becomes ``0.0``, so that a matrix
    gets the result of an earlier one whose entries differ by less than that.
    """
    return (np.asarray(matrix, dtype=complex).round(decimals) + 0.0).tobytes()


def to_su2(matrix: np.ndarray) -> np.ndarray:
    """Rescale a multiple of a single-qubit unitary to determinant one.

    Both ``u`` and ``-u`` qualify. The first of ``Re u[0, 0]``, ``Im u[0, 0]``, ``Re u[1, 0]``
    and ``Im u[1, 0]`` that is not negligible is made positive, so that round-off in the input
    cannot change the sign.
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

    Where the matrix leaves the angles open, they are fixed so that round-off cannot change them:
    ``φ = 0`` where ``θ = 0``, ``λ = 0`` where ``θ = π``, ``φ`` and ``λ`` lie in ``(-π, π]``, and
    angles below 1e-13 are zero.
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
class CouplingNormalForm:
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


def normalize_hamiltonian(hamiltonian: np.ndarray) -> CouplingNormalForm:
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

    pauli = np.array([[np.vdot(np.kron(p, q), h).real / 4 for q in _PAULI_BASIS] for p in _PAULI_BASIS])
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
        return CouplingNormalForm(a, b, c, h1, h2, identity, identity.copy(), offset)

    r1, singular, r2t = np.linalg.svd(coupling)
    r2 = r2t.T
    singular = singular.copy()
    for rotation in (r1, r2):
        if scipy.linalg.det(rotation) < 0:  # improper: move the reflection into c
            rotation[:, 2] *= -1
            singular[2] *= -1
    a, b, c = (float(s) for s in singular)
    return CouplingNormalForm(a, b, c, h1, h2, su2_from_so3(r1), su2_from_so3(r2), offset)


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


# From here on: the canonical (KAK) decomposition of two-qubit gates and the Weyl chamber.

_HALF_PI = np.pi / 2
_QUARTER_PI = np.pi / 4

# Magic (Bell) basis: conjugation by it maps SU(2)⊗SU(2) onto SO(4) and
# diagonalizes XX, YY and ZZ simultaneously.
_MAGIC = np.array([[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]], dtype=complex) / np.sqrt(2)
_MAGIC_DAG = _MAGIC.conj().T
# _MAGIC_SIGNS[p, k] = eigenvalue of (XX, YY, ZZ)[p] on the k-th magic basis state.
_MAGIC_SIGNS = np.array([np.real(np.diag(_MAGIC_DAG @ pair @ _MAGIC)) for pair in PAULI_PAIRS])
# Fixed mixing angles used to diagonalize symmetric unitaries deterministically.
_MIXING_ANGLES = np.random.default_rng(251106746).uniform(0, np.pi, size=24)
# Coordinates closer than _WALL to a wall of the Weyl chamber are put on it, and branch cuts are
# kept _CUT away from the values that gates such as CX, iSWAP and SWAP take.
_WALL = 1e-13
_CUT = 1e-9


@dataclass(frozen=True)
class KAKDecomposition:
    """``U = global_phase * (a1 ⊗ a2) Can(x, y, z) (b1 ⊗ b2)``.

    ``b1, b2`` act first (before the canonical gate) and ``a1, a2`` act last.
    """

    global_phase: complex
    a1: np.ndarray
    a2: np.ndarray
    coordinates: tuple[float, float, float]
    b1: np.ndarray
    b2: np.ndarray

    def unitary(self) -> np.ndarray:
        """Multiply the factors back together."""
        return (
            self.global_phase
            * np.kron(self.a1, self.a2)
            @ canonical_unitary(*self.coordinates)
            @ np.kron(self.b1, self.b2)
        )


class _Frame:
    """Mutable ``U ∝ (l1 ⊗ l2) Can(v) (r1 ⊗ r2)`` used to walk the Weyl group.

    Each move changes the coordinate ``v`` to a locally equivalent one and
    absorbs the difference into the single-qubit factors. Global phases are
    ignored here and recovered once at the end.
    """

    def __init__(self, l1, l2, v, r1, r2):
        self.l1, self.l2, self.r1, self.r2 = l1, l2, r1, r2
        self.v = [float(c) for c in v]

    def shift(self, axis: int, n: int) -> None:
        """``v[axis] -= n π/2`` using ``exp(-i π/2 PP) = -i PP``."""
        self.v[axis] -= n * _HALF_PI
        if n % 2:
            pauli = PAULIS[axis]
            self.r1 = pauli @ self.r1
            self.r2 = pauli @ self.r2

    def flip(self, i: int, j: int) -> None:
        """Negate ``v[i]`` and ``v[j]`` by conjugating qubit 1 with the third Pauli."""
        pauli = PAULIS[3 - i - j]
        self.v[i], self.v[j] = -self.v[i], -self.v[j]
        self.l1 = self.l1 @ pauli
        self.r1 = pauli @ self.r1

    def swap(self, i: int, j: int) -> None:
        """Exchange ``v[i]`` and ``v[j]`` with the Clifford ``(P_i + P_j)/√2``."""
        clifford = (PAULIS[i] + PAULIS[j]) / np.sqrt(2)
        self.v[i], self.v[j] = self.v[j], self.v[i]
        self.l1 = self.l1 @ clifford
        self.l2 = self.l2 @ clifford
        self.r1 = clifford @ self.r1
        self.r2 = clifford @ self.r2

    def mirror(self) -> None:
        """``(x, y, z) -> (π/2 - x, y, -z)``."""
        self.flip(0, 2)
        self.shift(0, -1)

    def to_weyl_chamber(self, atol: float) -> None:
        """Move ``v`` into the Weyl chamber, by steps that round-off in ``v`` cannot change."""
        v = self.v
        for axis in range(3):  # into (-π/4, π/4]; round-off does not decide where ±π/4 goes
            self.shift(axis, int(np.ceil(v[axis] / _HALF_PI - 0.5 - _WALL)))
            if v[axis] > _QUARTER_PI - _WALL:
                v[axis] = _QUARTER_PI
            elif abs(v[axis]) < _WALL:
                v[axis] = 0.0
        for i, j in ((0, 1), (0, 2), (1, 2)):
            if abs(abs(v[i]) - abs(v[j])) < _WALL:
                v[j] = float(np.copysign(abs(v[i]), v[j]))
        # The coordinates on a wall are now exactly equal or zero, and the comparisons below
        # give the same answers whatever the round-off of the input.
        for i, j in ((0, 1), (1, 2), (0, 1)):
            if abs(v[i]) < abs(v[j]):
                self.swap(i, j)
        if v[0] < 0:
            self.flip(0, 1 if v[1] < 0 else 2)
        if v[1] < 0:
            self.flip(1, 2)
        if v[2] < -atol and v[0] > _QUARTER_PI - atol:
            self.mirror()

    def finalize(self, unitary: np.ndarray) -> KAKDecomposition:
        """The decomposition of ``unitary`` that the frame has reached, with its global phase."""
        l1, l2, r1, r2 = (to_su2(m) for m in (self.l1, self.l2, self.r1, self.r2))
        x, y, z = (c + 0.0 for c in self.v)  # no negative zeros
        product = np.kron(l1, l2) @ canonical_unitary(x, y, z) @ np.kron(r1, r2)
        phase = np.vdot(product, unitary)
        return KAKDecomposition(complex(phase / abs(phase)), l1, l2, (x, y, z), r1, r2)


def _angle(z):
    """``numpy.angle`` with values in ``(-π + _CUT, π + _CUT]``.

    The angle of a negative real number is π whatever the sign of the round-off in its
    imaginary part.
    """
    angle = np.angle(z)
    return np.where(angle <= -np.pi + _CUT, angle + 2 * np.pi, angle)


def _canonical_basis(vectors: np.ndarray) -> np.ndarray:
    """Orthonormal basis of the space spanned by orthonormal columns, a function of the space alone.

    One after the other, the basis vectors are the normalized projections of a standard basis
    vector onto what is left of the space: the one with the longest projection, or the first
    of them if several are equally long.
    """
    projector = vectors @ vectors.T
    basis = np.empty_like(vectors)
    for k in range(vectors.shape[1]):
        lengths = np.sqrt(np.clip(np.diag(projector), 0.0, None))
        pivot = int(np.argmax(lengths > lengths.max() - 1e-6))
        basis[:, k] = projector[:, pivot] / lengths[pivot]
        projector = projector - np.outer(basis[:, k], basis[:, k])
    return basis


def _diagonalize_symmetric_unitary(s: np.ndarray) -> np.ndarray:
    """Return ``p`` in SO(4) such that ``p.T @ s @ p`` is diagonal.

    The real and imaginary parts of a symmetric unitary are commuting real
    symmetric matrices, so a generic real combination of them has the same
    eigenvectors. A few fixed combinations are tried to dodge accidental
    degeneracies of a particular one.

    Eigenvectors are defined up to a sign, and those of a repeated eigenvalue up to a rotation
    of its eigenspace. The eigenspaces are therefore ordered by the phase of their eigenvalues
    and each is given the basis of :func:`_canonical_basis`, which makes ``p`` a function of
    ``s`` that is stable against round-off.
    """
    best_p, best_off = None, np.inf
    for angle in _MIXING_ANGLES:
        mix = np.cos(angle) * s.real + np.sin(angle) * s.imag
        _, p = np.linalg.eigh((mix + mix.T) / 2)
        d = p.T @ s @ p
        off = np.linalg.norm(d - np.diag(np.diag(d)))
        if off < best_off:
            best_p, best_off = p, off
        if off < 1e-13:
            break
    if best_off > 1e-8:
        raise np.linalg.LinAlgError("failed to diagonalize the symmetric unitary")
    phases = _angle(np.einsum("ji,jk,ki->i", best_p, s, best_p))
    order = np.argsort(phases)
    phases, best_p = phases[order], best_p[:, order]
    # A gap of 4 _WALL between phases is a distance of _WALL between the coordinates and a wall.
    bounds = [0, *(k for k in range(1, 4) if phases[k] - phases[k - 1] > 4 * _WALL), 4]
    if len(bounds) == 5:  # no repeated eigenvalue: _canonical_basis for the four columns at once
        size = np.abs(best_p)
        pivots = np.argmax(size > size.max(axis=0) - 1e-6, axis=0)
        p = best_p * np.sign(best_p[pivots, np.arange(4)])
    else:
        p = np.hstack([_canonical_basis(best_p[:, a:b]) for a, b in pairwise(bounds)])
    if scipy.linalg.det(p) < 0:
        p[:, 0] *= -1
    return p


def _raw_frame(u: np.ndarray) -> _Frame:
    """KAK decomposition with a coordinate that is not yet in the Weyl chamber."""
    det = scipy.linalg.det(u)
    su = u / (abs(det) ** 0.25 * np.exp(0.25j * _angle(det)))
    um = _MAGIC_DAG @ su @ _MAGIC
    s = um.T @ um
    p = _diagonalize_symmetric_unitary(s)
    theta = _angle(np.einsum("ji,jk,ki->i", p, s, p)) / 2
    if np.cos(theta.sum()) < 0:  # keep det(exp(i theta)) = +1
        theta[0] += np.pi
    o1 = (um @ p) * np.exp(-1j * theta)  # real orthogonal up to round-off
    l1, l2, _ = kron_factor(_MAGIC @ o1.real @ _MAGIC_DAG)
    r1, r2, _ = kron_factor(_MAGIC @ p.T @ _MAGIC_DAG)
    return _Frame(l1, l2, -(_MAGIC_SIGNS @ theta) / 4, r1, r2)


def canonical_decompose(unitary: np.ndarray, *, atol: float = 1e-12) -> KAKDecomposition:
    """Canonical (KAK) decomposition of a two-qubit unitary.

    Parameters
    ----------
    unitary:
        Any 4x4 unitary matrix (not necessarily of unit determinant).
    atol:
        Tolerance used to decide that ``x = π/4``, where the sign of ``z`` is
        fixed to be non-negative.

    Returns
    -------
    KAKDecomposition
        Factors such that ``U = phase * (a1 ⊗ a2) Can(x, y, z) (b1 ⊗ b2)`` with
        ``(x, y, z)`` in the Weyl chamber.

    Notes
    -----
    The single-qubit factors are not unique, least of all for a gate on the boundary of the
    chamber such as CX, iSWAP or SWAP. Which ones are returned is a matter of fixed conventions,
    so that matrices that differ by round-off get factors that differ by round-off.
    """
    u = check_unitary(unitary, 4)
    frame = _raw_frame(u)
    frame.to_weyl_chamber(atol)
    return frame.finalize(u)


def _decompose_near(
    unitary: np.ndarray, reference: tuple[float, float, float], *, atol: float = 1e-12
) -> KAKDecomposition:
    """KAK decomposition whose coordinate is the representative closest to ``reference``.

    The canonical coordinate is discontinuous across the face ``x = π/4`` of the
    Weyl chamber, where ``(x, y, z)`` and ``(π/2 - x, y, -z)`` meet. When a gate
    is compared with a target sitting on (or next to) that face, the mirrored
    representative may be the one that is numerically close to the target.
    """
    u = check_unitary(unitary, 4)
    frame = _raw_frame(u)
    frame.to_weyl_chamber(atol)
    x, y, z = frame.v
    reference = np.asarray(reference, dtype=float)
    direct = np.abs(np.array([x, y, z]) - reference).max()
    mirrored = np.abs(np.array([_HALF_PI - x, y, -z]) - reference).max()
    if mirrored < direct - atol:  # equally close: the canonical one
        frame.mirror()
    return frame.finalize(u)


def canonicalize_coordinates(coordinates, *, atol: float = 1e-12) -> np.ndarray:
    """Map arbitrary canonical-gate parameters into the Weyl chamber.

    ``coordinates`` has shape ``(..., 3)``; the result has the same shape and
    describes gates locally equivalent to ``Can(*coordinates)``.
    """
    v = np.array(coordinates, dtype=float)
    v = v - np.round(v / _HALF_PI) * _HALF_PI
    order = np.argsort(-np.abs(v), axis=-1, kind="stable")
    v = np.take_along_axis(v, order, axis=-1)
    x, y, z = v[..., 0].copy(), v[..., 1].copy(), v[..., 2].copy()
    both = (x < 0) & (y < 0)
    only_x = (x < 0) & ~both
    y = np.where(both, -y, y)
    z = np.where(only_x, -z, z)
    x = np.abs(x)
    negative_y = y < 0
    z = np.where(negative_y, -z, z)
    y = np.abs(y)
    mirror = (z < -atol) & (x > _QUARTER_PI - atol)
    x = np.where(mirror, _HALF_PI - x, x)
    z = np.where(mirror, -z, z)
    return np.stack([x, y, z], axis=-1)


def weyl_coordinates(unitary: np.ndarray, *, atol: float = 1e-12) -> np.ndarray:
    """Weyl coordinates ``(x, y, z)`` of one or many two-qubit unitaries.

    ``unitary`` has shape ``(..., 4, 4)`` and the result has shape ``(..., 3)``.
    Only eigenvalues are computed, so this is much cheaper than
    :func:`canonical_decompose` and is vectorized over leading axes.
    """
    u = np.asarray(unitary, dtype=complex)
    if u.shape[-2:] != (4, 4):
        raise ValueError(f"expected matrices of shape (..., 4, 4), got {u.shape}")
    det = scipy.linalg.det(u)
    su = u / (det**0.25)[..., None, None]
    um = _MAGIC_DAG @ su @ _MAGIC
    s = np.swapaxes(um, -1, -2) @ um
    theta = np.angle(np.linalg.eigvals(s)) / 2
    theta[..., 0] += np.where(np.cos(theta.sum(axis=-1)) < 0, np.pi, 0.0)
    return canonicalize_coordinates(-(theta @ _MAGIC_SIGNS.T) / 4, atol=atol)


def _as_coordinates(target) -> np.ndarray:
    """Weyl coordinates of unitaries ``(..., 4, 4)``; coordinates ``(..., 3)`` are passed through."""
    target = np.asarray(target)
    if target.shape[-1:] == (3,):
        return np.asarray(target, dtype=float)
    return weyl_coordinates(target)


def in_weyl_chamber(coordinates, *, atol: float = 1e-9) -> bool:
    """Whether ``π/4 >= x >= y >= |z|`` holds within ``atol``."""
    x, y, z = (float(c) for c in coordinates)
    return bool(_QUARTER_PI + atol >= x and x + atol >= y and y + atol >= abs(z))


def mirror_coordinates(x: float, y: float, z: float, *, atol: float = 1e-12) -> tuple[float, float, float]:
    """Weyl coordinate of ``SWAP · Can(x, y, z)`` (Section 4.3 of arXiv:2511.06746).

    ``(x, y, z)`` must lie in the Weyl chamber, and so does the result. Gates
    close to the identity are mapped close to the SWAP corner and vice versa.
    """
    if z >= atol:
        return (_QUARTER_PI - z, _QUARTER_PI - y, x - _QUARTER_PI)
    return (_QUARTER_PI + z, _QUARTER_PI - y, _QUARTER_PI - x)
