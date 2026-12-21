import numpy as np
import pytest
from scipy.linalg import det

import cartanq
from cartanq.utils.linalg import PAULIS, XX, YY, ZZ, local_hamiltonian, random_unitary


def test_normal_form_reconstructs_random_hamiltonians(rng):
    for _ in range(300):
        h = cartanq.utils.random_hermitian(4, rng) * rng.uniform(0.1, 5)
        nf = cartanq.normalize_hamiltonian(h)
        assert np.allclose(nf.hamiltonian(), h, atol=1e-12)
        assert nf.a >= nf.b >= abs(nf.c)
        assert nf.a > 0
        assert nf.offset == pytest.approx(np.trace(h).real / 4)
        for u in (nf.u1, nf.u2):
            assert np.allclose(u.conj().T @ u, np.eye(2), atol=1e-13)
            assert np.isclose(det(u), 1.0)
        for h_local in (nf.h1, nf.h2):
            assert np.allclose(h_local, h_local.conj().T)
            assert abs(np.trace(h_local)) < 1e-12


def test_normal_form_separates_local_and_two_body_parts():
    a, b, c = 1.3, 0.7, -0.4
    h1 = 0.3 * PAULIS[0] - 0.8 * PAULIS[2]
    h2 = 0.5 * PAULIS[1]
    h = cartanq.canonical_hamiltonian(a, b, c) + local_hamiltonian(h1, h2) + 2.5 * np.eye(4)
    nf = cartanq.normalize_hamiltonian(h)
    assert np.allclose(nf.coefficients, (a, b, c), atol=1e-13)
    assert np.allclose(nf.h1, h1, atol=1e-13) and np.allclose(nf.h2, h2, atol=1e-13)
    assert nf.offset == pytest.approx(2.5)
    assert nf.strength == pytest.approx(a + b + abs(c))


@pytest.mark.parametrize(
    "hamiltonian, expected",
    [
        (cartanq.xy_coupling(2.0), (1.0, 1.0, 0.0)),
        (cartanq.xx_coupling(1.5), (1.5, 0.0, 0.0)),
        (cartanq.xxz_coupling(2.0, 0.3), (1.0, 1.0, 0.3)),
        # Once |h| > g/2 the ZZ term leads; the sign of the product of coefficients stays.
        (cartanq.xxz_coupling(2.0, -1.5), (1.5, 1.0, -1.0)),
        (0.7 * ZZ, (0.7, 0.0, 0.0)),
        (-0.7 * ZZ, (0.7, 0.0, 0.0)),
        (XX + YY + ZZ, (1.0, 1.0, 1.0)),
        # An odd number of negative signs cannot be removed by local unitaries.
        (-(XX + YY + ZZ), (1.0, 1.0, -1.0)),
        (0.2 * XX + 0.9 * YY - 0.5 * ZZ, (0.9, 0.5, -0.2)),
        (-0.2 * XX + 0.9 * YY - 0.5 * ZZ, (0.9, 0.5, 0.2)),
    ],
)
def test_canonical_coefficients_of_known_couplings(hamiltonian, expected):
    nf = cartanq.normalize_hamiltonian(hamiltonian)
    assert np.allclose(nf.coefficients, expected, atol=1e-13)
    assert np.allclose(nf.hamiltonian(), hamiltonian, atol=1e-13)


@pytest.mark.parametrize(
    "coefficients",
    [(0.5, 0.5, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 1.0), (1.0, 1.0, -1.0), (1.0, 0.6, 0.25), (0.9, 0.5, -0.5)],
)
def test_couplings_in_normal_form_keep_the_device_frame(coefficients):
    """No basis change for a coupling that is canonical already, degenerate or not."""
    local = local_hamiltonian(0.3 * PAULIS[1], -0.2 * PAULIS[2])
    nf = cartanq.normalize_hamiltonian(cartanq.canonical_hamiltonian(*coefficients) + local)
    assert nf.coefficients == pytest.approx(coefficients, abs=1e-14)
    assert nf.a >= nf.b >= abs(nf.c)
    assert np.array_equal(nf.u1, np.eye(2)) and np.array_equal(nf.u2, np.eye(2))
    assert np.allclose(nf.h1, 0.3 * PAULIS[1]) and np.allclose(nf.h2, -0.2 * PAULIS[2])


def test_coefficients_are_invariant_under_local_basis_changes(rng):
    base = cartanq.canonical_hamiltonian(1.1, 0.6, -0.3)
    for _ in range(20):
        k = np.kron(random_unitary(2, rng), random_unitary(2, rng))
        nf = cartanq.normalize_hamiltonian(k @ base @ k.conj().T)
        assert np.allclose(nf.coefficients, (1.1, 0.6, -0.3), atol=1e-12)


def test_coupling_strength_helpers():
    assert cartanq.normalize_hamiltonian(cartanq.xy_coupling(3.0)).strength == pytest.approx(3.0)
    assert cartanq.normalize_hamiltonian(cartanq.xx_coupling(3.0)).strength == pytest.approx(3.0)
    assert np.allclose(cartanq.canonical_hamiltonian(1, 2, 3), XX + 2 * YY + 3 * ZZ)


def test_normal_form_rejects_bad_input():
    with pytest.raises(ValueError):
        cartanq.normalize_hamiltonian(np.eye(3))
    with pytest.raises(ValueError):
        cartanq.normalize_hamiltonian(np.triu(np.ones((4, 4))))
