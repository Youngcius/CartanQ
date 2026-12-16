"""Canonical (KAK) decomposition of two-qubit gates and Weyl-chamber utilities.

Every ``U`` in U(4) can be written as::

    U = e^{i phi} (A1 ⊗ A2) Can(x, y, z) (B1 ⊗ B2),
    Can(x, y, z) = exp(-i (x XX + y YY + z ZZ)),

with single-qubit gates ``A1, A2, B1, B2`` in SU(2) and a unique *Weyl
coordinate* ``(x, y, z)`` in the Weyl chamber

    W = {π/4 >= x >= y >= |z|,  z >= 0 if x = π/4}.

Two gates are locally equivalent (differ by single-qubit gates only) iff they
share the same Weyl coordinate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .linalg import PAULI_PAIRS, PAULIS, canonical_unitary, determinant, kron_factor

__all__ = [
    "KAKDecomposition",
    "canonical_decompose",
    "canonicalize_coordinates",
    "in_weyl_chamber",
    "mirror_coordinates",
    "weyl_coordinates",
]

_HALF_PI = np.pi / 2
_QUARTER_PI = np.pi / 4

# Magic (Bell) basis: conjugation by it maps SU(2)⊗SU(2) onto SO(4) and
# diagonalizes XX, YY and ZZ simultaneously.
_MAGIC = np.array(
    [[1, 0, 0, 1j], [0, 1j, 1, 0], [0, 1j, -1, 0], [1, 0, 0, -1j]], dtype=complex
) / np.sqrt(2)
_MAGIC_DAG = _MAGIC.conj().T
# _MAGIC_SIGNS[p, k] = eigenvalue of (XX, YY, ZZ)[p] on the k-th magic basis state.
_MAGIC_SIGNS = np.array(
    [np.real(np.diag(_MAGIC_DAG @ pair @ _MAGIC)) for pair in PAULI_PAIRS]
)
# Fixed mixing angles used to diagonalize symmetric unitaries deterministically.
_MIXING_ANGLES = np.random.default_rng(251106746).uniform(0, np.pi, size=24)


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
        v = self.v
        for axis in range(3):
            self.shift(axis, int(np.round(v[axis] / _HALF_PI)))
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
        l1, l2, r1, r2 = (
            m / np.sqrt(determinant(m)) for m in (self.l1, self.l2, self.r1, self.r2)
        )
        x, y, z = self.v
        product = np.kron(l1, l2) @ canonical_unitary(x, y, z) @ np.kron(r1, r2)
        phase = np.vdot(product, unitary)
        return KAKDecomposition(complex(phase / abs(phase)), l1, l2, (x, y, z), r1, r2)


def _check_unitary(unitary: np.ndarray) -> np.ndarray:
    u = np.asarray(unitary, dtype=complex)
    if u.shape != (4, 4):
        raise ValueError(f"expected a 4x4 matrix, got shape {u.shape}")
    if not np.allclose(u.conj().T @ u, np.eye(4), atol=1e-8, rtol=0):
        raise ValueError("matrix is not unitary")
    return u


def _diagonalize_symmetric_unitary(s: np.ndarray) -> np.ndarray:
    """Return ``p`` in SO(4) such that ``p.T @ s @ p`` is diagonal.

    The real and imaginary parts of a symmetric unitary are commuting real
    symmetric matrices, so a generic real combination of them has the same
    eigenvectors. A few fixed combinations are tried to dodge accidental
    degeneracies of a particular one.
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
    if determinant(best_p) < 0:
        best_p[:, 0] *= -1
    return best_p


def _raw_frame(u: np.ndarray) -> _Frame:
    """KAK decomposition with a coordinate that is not yet in the Weyl chamber."""
    su = u / determinant(u) ** 0.25
    um = _MAGIC_DAG @ su @ _MAGIC
    s = um.T @ um
    p = _diagonalize_symmetric_unitary(s)
    theta = np.angle(np.einsum("ji,jk,ki->i", p, s, p)) / 2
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
    """
    u = _check_unitary(unitary)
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
    u = _check_unitary(unitary)
    frame = _raw_frame(u)
    frame.to_weyl_chamber(atol)
    x, y, z = frame.v
    reference = np.asarray(reference, dtype=float)
    direct = np.abs(np.array([x, y, z]) - reference).max()
    mirrored = np.abs(np.array([_HALF_PI - x, y, -z]) - reference).max()
    if mirrored < direct:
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
    det = determinant(u)
    su = u / (det ** 0.25)[..., None, None]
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


def mirror_coordinates(
    x: float, y: float, z: float, *, atol: float = 1e-12
) -> tuple[float, float, float]:
    """Weyl coordinate of ``SWAP · Can(x, y, z)`` (Section 4.3 of the paper).

    ``(x, y, z)`` must lie in the Weyl chamber, and so does the result. Gates
    close to the identity are mapped close to the SWAP corner and vice versa.
    """
    if z >= atol:
        return (_QUARTER_PI - z, _QUARTER_PI - y, x - _QUARTER_PI)
    return (_QUARTER_PI + z, _QUARTER_PI - y, _QUARTER_PI - x)
