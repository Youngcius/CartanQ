import numpy as np
import pytest
from scipy.linalg import det, expm

import cartanq
import gates_ref
from cartanq.linalg import (
    PAULIS,
    SWAP,
    XX,
    YY,
    ZZ,
    _matrix_key,
    kron_factor,
    local_hamiltonian,
    random_special_unitary,
    random_unitary,
    su2_from_so3,
    to_su2,
    u_angles,
)
from conftest import round_off


def test_canonical_unitary_is_the_exponential_of_its_generator(rng):
    for _ in range(20):
        x, y, z = rng.uniform(-3, 3, size=3)
        expected = expm(-1j * (x * XX + y * YY + z * ZZ))
        assert np.allclose(cartanq.canonical_unitary(x, y, z), expected, atol=1e-13)


def test_canonical_unitary_special_values():
    assert np.allclose(cartanq.canonical_unitary(0, 0, 0), np.eye(4))
    # SWAP = exp(i π/4) Can(π/4, π/4, π/4)
    quarter = np.pi / 4
    assert np.allclose(np.exp(1j * quarter) * cartanq.canonical_unitary(quarter, quarter, quarter), SWAP)
    # A shift by π/2 is a local gate: Can(π/2, 0, 0) = -i XX.
    assert np.allclose(cartanq.canonical_unitary(np.pi / 2, 0, 0), -1j * XX)


def test_evolution_operator_matches_expm(rng):
    for _ in range(10):
        h = cartanq.linalg.random_hermitian(4, rng)
        t = rng.uniform(0, 3)
        u = cartanq.linalg.evolution_operator(h, t)
        assert np.allclose(u, expm(-1j * t * h), atol=1e-12)
        assert np.allclose(u.conj().T @ u, np.eye(4), atol=1e-13)


def test_random_hermitian_is_hermitian_and_reproducible(rng):
    h = cartanq.linalg.random_hermitian(4, rng)
    assert np.allclose(h, h.conj().T)
    # Seeding with an integer is reproducible.
    assert np.allclose(cartanq.linalg.random_hermitian(4, 7), cartanq.linalg.random_hermitian(4, 7))


@pytest.mark.parametrize("dim", [1, 2, 4, 8])
def test_random_unitaries_are_unitary_and_reproducible(dim):
    u = random_unitary(dim, 3)
    assert u.shape == (dim, dim)
    assert np.allclose(u.conj().T @ u, np.eye(dim), rtol=0, atol=1e-12)
    # A seed gives the same matrix every time, a generator goes on.
    assert np.array_equal(u, random_unitary(dim, 3))
    assert not np.allclose(u, random_unitary(dim, 4))
    rng = np.random.default_rng(3)
    assert np.array_equal(u, random_unitary(dim, rng))
    assert not np.allclose(u, random_unitary(dim, rng))

    special = random_special_unitary(dim, 3)
    assert np.isclose(det(special), 1, rtol=0, atol=1e-12)
    assert cartanq.linalg.equal_up_to_global_phase(special, u)
    assert cartanq.linalg.random_unitary is random_unitary


@pytest.mark.parametrize("sample", [random_unitary, random_special_unitary])
def test_random_unitaries_follow_the_haar_measure(sample):
    # Under the Haar measure the mean of U is 0, that of |tr U|² is 1 and that of |tr U²|² is 2.
    # The Q of a QR decomposition alone has 0.34, 1.6 and 2.1 here.
    rng = np.random.default_rng(0)
    samples = np.array([sample(3, rng) for _ in range(4000)])
    assert np.abs(samples.mean(axis=0)).max() < 0.05
    traces = np.trace(samples, axis1=1, axis2=2)
    assert abs(np.mean(np.abs(traces) ** 2) - 1) < 0.1
    squares = np.trace(samples @ samples, axis1=1, axis2=2)
    assert abs(np.mean(np.abs(squares) ** 2) - 2) < 0.15


def test_infidelity_and_phase_insensitive_comparison(rng):
    u = random_unitary(4, rng)
    v = random_unitary(4, rng)
    assert cartanq.linalg.infidelity(u, u) == pytest.approx(0.0, abs=1e-14)
    assert all(cartanq.linalg.infidelity(w, w) >= 0.0 for w in (random_unitary(4, rng) for _ in range(50)))
    assert cartanq.linalg.infidelity(u, np.exp(0.7j) * u) == pytest.approx(0.0, abs=1e-14)
    assert cartanq.linalg.infidelity(u, v) > 1e-3
    assert cartanq.linalg.equal_up_to_global_phase(u, np.exp(-2.1j) * u)
    assert not cartanq.linalg.equal_up_to_global_phase(u, v)


def test_kron_factor_round_trip(rng):
    for _ in range(20):
        a = random_unitary(2, rng)
        b = random_unitary(2, rng)
        fa, fb, phase = kron_factor(np.kron(a, b))
        assert np.isclose(det(fa), 1.0) and np.isclose(det(fb), 1.0)
        assert np.isclose(abs(phase), 1.0)
        assert np.allclose(phase * np.kron(fa, fb), np.kron(a, b), atol=1e-13)


def test_kron_factor_rejects_entangling_gates():
    with pytest.raises(ValueError):
        kron_factor(gates_ref.CNOT)


def test_su2_from_so3_reproduces_the_adjoint_action(rng):
    for _ in range(50):
        u = random_special_unitary(2, rng)
        rotation = np.array(
            [[0.5 * np.trace(PAULIS[j] @ u @ PAULIS[k] @ u.conj().T).real for k in range(3)] for j in range(3)]
        )
        v = su2_from_so3(rotation)
        assert min(np.abs(u - v).max(), np.abs(u + v).max()) < 1e-12


@pytest.mark.parametrize("axis", range(3))
def test_su2_from_so3_handles_half_turns(axis):
    # A rotation by π has trace -1, the hard case for quaternion extraction.
    rotation = -np.eye(3)
    rotation[axis, axis] = 1.0
    u = su2_from_so3(rotation)
    for k in range(3):
        expected = sum(rotation[j, k] * PAULIS[j] for j in range(3))
        assert np.allclose(u @ PAULIS[k] @ u.conj().T, expected, atol=1e-13)


def test_local_hamiltonian():
    h1, h2 = PAULIS[0], PAULIS[2]
    assert np.allclose(local_hamiltonian(h1, h2), np.kron(h1, np.eye(2)) + np.kron(np.eye(2), h2))


def test_to_su2_has_a_sign_that_round_off_cannot_flip(rng):
    x, y, z = PAULIS
    # det = -1 for the first four: the principal square root would follow the sign of round-off
    for matrix in (x, y, z, (x + z) / np.sqrt(2), 3j * y, np.eye(2), random_unitary(2, rng)):
        expected = to_su2(matrix)
        assert np.isclose(det(expected), 1.0)
        assert np.allclose(expected * np.sqrt(det(matrix)), matrix, atol=1e-13) or np.allclose(
            -expected * np.sqrt(det(matrix)), matrix, atol=1e-13
        )
        for factor in (1 + 3e-16j, 1 - 3e-16j, np.exp(1e-15j), np.exp(-1e-15j)):
            assert np.allclose(to_su2(matrix * factor), expected, atol=1e-12)
        for _ in range(5):
            assert np.allclose(to_su2(round_off(matrix, rng)), expected, atol=1e-12)


def u_gate(theta, phi, lam):
    """Qiskit's UGate."""
    cos, sin = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[cos, -np.exp(1j * lam) * sin], [np.exp(1j * phi) * sin, np.exp(1j * (phi + lam)) * cos]])


def test_u_angles_reconstruct_the_matrix(rng):
    for k in range(600):
        theta, phi, lam, phase = rng.uniform(-7, 7, size=4)
        if k % 3 == 1:  # close to the values of theta where phi and lam are not both defined
            theta = rng.choice([0, np.pi]) + rng.choice([-1, 1]) * 10.0 ** rng.uniform(-15, -1)
        elif k % 3 == 2:  # multiples of π/2
            theta, phi, lam = rng.integers(-4, 5, size=3) * np.pi / 2
        matrix = np.exp(1j * phase) * u_gate(theta, phi, lam)
        theta, phi, lam, phase = u_angles(matrix)
        assert 0 <= theta <= np.pi
        assert -np.pi < phi <= np.pi + 1e-9 and -np.pi < lam <= np.pi + 1e-9
        assert np.allclose(np.exp(1j * phase) * u_gate(theta, phi, lam), matrix, atol=1e-12)


def test_u_angles_where_the_matrix_does_not_determine_them():
    x, _, z = PAULIS
    assert u_angles(np.eye(2)) == (0.0, 0.0, 0.0, 0.0)
    assert u_angles(z)[:3] == (0.0, 0.0, np.pi)
    assert u_angles(u_gate(0.0, 0.4, 0.5))[:3] == pytest.approx((0.0, 0.0, 0.9))
    assert u_angles(x)[:3] == (np.pi, np.pi, 0.0)
    assert u_angles(u_gate(np.pi, 0.4, 0.5))[:3] == pytest.approx((np.pi, -0.1, 0.0))
    assert u_angles(u_gate(1.0, -np.pi, 4.0))[:3] == pytest.approx((1.0, np.pi, 4.0 - 2 * np.pi))


def test_u_angles_are_stable_against_round_off(rng):
    x, y, z = PAULIS
    special = [np.eye(2), x, y, z, (x + z) / np.sqrt(2), np.diag([1, 1j]), 1j * x]
    special += [u_gate(*angles) for angles in ((0.3, 0.0, 0.0), (-0.3, 0.0, 0.0), (0.0, 0.4, 0.5))]
    special += [u_gate(*angles) for angles in ((np.pi, 0.4, 0.5), (0.7, np.pi, -np.pi), (1.2, 0.0, 2.0))]
    for matrix in (*special, *(random_unitary(2, rng) for _ in range(20))):
        expected = u_angles(matrix)[:3]
        for _ in range(10):
            # Qiskit's comparison of gate parameters: relative, hence exact at zero
            assert np.allclose(u_angles(round_off(matrix, rng))[:3], expected, rtol=1e-10, atol=2e-16)


def test_key_of_a_matrix_does_not_depend_on_round_off(rng):
    for matrix in (gates_ref.CNOT, gates_ref.SQISW, cartanq.canonical_unitary(0.3, 0.2, 0.1), random_unitary(4, rng)):
        key = _matrix_key(matrix)
        assert _matrix_key(round_off(np.asarray(matrix, dtype=complex), rng)) == key
        assert _matrix_key(-1.0 * (-1.0 * matrix)) == key  # zeros of either sign
        assert _matrix_key(matrix + 1e-9) != key
    assert _matrix_key(-0.0 * np.eye(2)) == _matrix_key(np.zeros((2, 2)))
