import numpy as np
import pytest
from scipy.linalg import expm

import cartanq
from cartanq.linalg import (
    PAULIS,
    SWAP,
    XX,
    YY,
    ZZ,
    determinant,
    kron_factor,
    local_hamiltonian,
    su2_from_so3,
)


def test_canonical_gate_is_the_exponential_of_its_generator(rng):
    for _ in range(20):
        x, y, z = rng.uniform(-3, 3, size=3)
        expected = expm(-1j * (x * XX + y * YY + z * ZZ))
        assert np.allclose(cartanq.canonical_gate(x, y, z), expected, atol=1e-13)


def test_canonical_gate_special_values():
    assert np.allclose(cartanq.canonical_gate(0, 0, 0), np.eye(4))
    # SWAP = exp(i π/4) Can(π/4, π/4, π/4)
    quarter = np.pi / 4
    assert np.allclose(np.exp(1j * quarter) * cartanq.canonical_gate(quarter, quarter, quarter), SWAP)
    # A shift by π/2 is a local gate: Can(π/2, 0, 0) = -i XX.
    assert np.allclose(cartanq.canonical_gate(np.pi / 2, 0, 0), -1j * XX)


def test_evolution_operator_matches_expm(rng):
    for _ in range(10):
        h = cartanq.random_hermitian(4, rng)
        t = rng.uniform(0, 3)
        u = cartanq.evolution_operator(h, t)
        assert np.allclose(u, expm(-1j * t * h), atol=1e-12)
        assert np.allclose(u.conj().T @ u, np.eye(4), atol=1e-13)


def test_random_matrices_have_the_advertised_structure(rng):
    u = cartanq.random_unitary(4, rng)
    assert np.allclose(u.conj().T @ u, np.eye(4), atol=1e-13)
    su = cartanq.random_special_unitary(4, rng)
    assert np.isclose(determinant(su), 1.0)
    h = cartanq.random_hermitian(4, rng)
    assert np.allclose(h, h.conj().T)
    # Seeding with an integer is reproducible.
    assert np.allclose(cartanq.random_unitary(4, 7), cartanq.random_unitary(4, 7))


def test_infidelity_and_phase_insensitive_comparison(rng):
    u = cartanq.random_unitary(4, rng)
    v = cartanq.random_unitary(4, rng)
    assert cartanq.infidelity(u, u) == pytest.approx(0.0, abs=1e-14)
    assert all(cartanq.infidelity(w, w) >= 0.0 for w in (cartanq.random_unitary(4, rng) for _ in range(50)))
    assert cartanq.infidelity(u, np.exp(0.7j) * u) == pytest.approx(0.0, abs=1e-14)
    assert cartanq.infidelity(u, v) > 1e-3
    assert cartanq.equal_up_to_global_phase(u, np.exp(-2.1j) * u)
    assert not cartanq.equal_up_to_global_phase(u, v)


def test_kron_factor_round_trip(rng):
    for _ in range(20):
        a = cartanq.random_unitary(2, rng)
        b = cartanq.random_unitary(2, rng)
        fa, fb, phase = kron_factor(np.kron(a, b))
        assert np.isclose(determinant(fa), 1.0) and np.isclose(determinant(fb), 1.0)
        assert np.isclose(abs(phase), 1.0)
        assert np.allclose(phase * np.kron(fa, fb), np.kron(a, b), atol=1e-13)


def test_kron_factor_rejects_entangling_gates():
    with pytest.raises(ValueError):
        kron_factor(cartanq.gates.CNOT)


def test_su2_from_so3_reproduces_the_adjoint_action(rng):
    for _ in range(50):
        u = cartanq.random_special_unitary(2, rng)
        rotation = np.array(
            [
                [0.5 * np.trace(PAULIS[j] @ u @ PAULIS[k] @ u.conj().T).real for k in range(3)]
                for j in range(3)
            ]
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


def test_determinant_is_silent_for_complex_matrices_with_zeros():
    # NumPy 1.x on macOS raises a spurious "divide by zero" warning in
    # numpy.linalg.det for such matrices; the package must not pass it on.
    import warnings

    from cartanq import gates

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert determinant(gates.CNOT.astype(complex)) == pytest.approx(-1)
        assert determinant(np.eye(2, dtype=complex)) == pytest.approx(1)
        stack = determinant(np.array([gates.SWAP, gates.CZ], dtype=complex))
    assert stack == pytest.approx([-1, -1])
