"""Small linear-algebra toolbox shared by the rest of the package.

Conventions
-----------
* Qubit ordering is big-endian: ``np.kron(A, B)`` acts with ``A`` on qubit 1 and
  ``B`` on qubit 2.
* The canonical gate is ``Can(x, y, z) = exp(-i (x XX + y YY + z ZZ))``, the
  convention of the main text of arXiv:2511.06746.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "I2",
    "X",
    "Y",
    "Z",
    "XX",
    "YY",
    "ZZ",
    "SWAP",
    "canonical_gate",
    "equal_up_to_global_phase",
    "evolution_operator",
    "infidelity",
    "kron_factor",
    "local_hamiltonian",
    "random_hermitian",
    "random_special_unitary",
    "random_unitary",
    "su2_from_so3",
]

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
PAULIS = (X, Y, Z)

XX = np.kron(X, X)
YY = np.kron(Y, Y)
ZZ = np.kron(Z, Z)
PAULI_PAIRS = (XX, YY, ZZ)

SWAP = np.array(
    [[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex
)


def canonical_gate(x: float, y: float, z: float) -> np.ndarray:
    """Return ``Can(x, y, z) = exp(-i (x XX + y YY + z ZZ))``."""
    gate = np.eye(4, dtype=complex)
    for angle, pauli_pair in zip((x, y, z), PAULI_PAIRS):
        gate = gate @ (np.cos(angle) * np.eye(4) - 1j * np.sin(angle) * pauli_pair)
    return gate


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


def determinant(matrix):
    """Determinant, as ``numpy.linalg.det`` (also for stacks of matrices).

    Under NumPy 1.x on macOS the LAPACK call behind it raises a spurious
    "divide by zero" warning for complex matrices with exact zeros, such as
    CNOT; the result is correct. The floating-point flags are masked here so
    that the package stays silent on every supported NumPy.
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.linalg.det(matrix)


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
    a = left[:, 0].reshape(2, 2)
    b = right[0].reshape(2, 2)
    a = a / np.sqrt(determinant(a))
    b = b / np.sqrt(determinant(b))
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


def random_unitary(dim: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Sample a Haar-random ``dim x dim`` unitary."""
    rng = np.random.default_rng(rng)
    ginibre = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(ginibre)
    diagonal = np.diag(r)
    return q * (diagonal / np.abs(diagonal))


def random_special_unitary(
    dim: int, rng: np.random.Generator | int | None = None
) -> np.ndarray:
    """Sample a Haar-random element of SU(dim)."""
    u = random_unitary(dim, rng)
    return u / determinant(u) ** (1.0 / dim)


def random_hermitian(dim: int, rng: np.random.Generator | int | None = None) -> np.ndarray:
    """Sample a Hermitian matrix with Gaussian entries (GUE, unnormalised)."""
    rng = np.random.default_rng(rng)
    m = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    return (m + m.conj().T) / 2
