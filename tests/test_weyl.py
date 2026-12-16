import cirq
import numpy as np
import pytest

import cartanq
from cartanq.utils.linalg import SWAP, determinant
from cartanq.utils.weyl import _decompose_near

PI = np.pi


def random_local():
    return np.kron(cirq.testing.random_unitary(2), cirq.testing.random_unitary(2))


def test_decomposition_reconstructs_random_unitaries():
    for _ in range(500):
        u = cirq.testing.random_unitary(4)
        kak = cartanq.canonical_decompose(u)
        assert np.allclose(kak.unitary(), u, atol=1e-12)
        assert cartanq.in_weyl_chamber(kak.coordinates, atol=1e-11)
        assert np.isclose(abs(kak.global_phase), 1.0)
        for factor in (kak.a1, kak.a2, kak.b1, kak.b2):
            assert np.allclose(factor.conj().T @ factor, np.eye(2), atol=1e-12)
            assert np.isclose(determinant(factor), 1.0)


@pytest.mark.parametrize(
    "coordinates",
    [
        (0.0, 0.0, 0.0),
        (PI / 4, 0.0, 0.0),
        (PI / 4, PI / 4, 0.0),
        (PI / 4, PI / 4, PI / 4),
        (PI / 8, PI / 8, PI / 8),
        (PI / 4, PI / 8, 0.0),
        (0.3, 0.3, -0.3),
        (0.3, 0.2, -0.2),
        (0.5, 0.2, 0.0),
        (0.3, 0.2, -0.1),
    ],
)
def test_decomposition_on_walls_edges_and_corners(coordinates):
    """Degenerate spectra are the hard case for the eigen-decomposition."""
    for _ in range(5):
        u = random_local() @ cartanq.canonical_unitary(*coordinates) @ random_local()
        kak = cartanq.canonical_decompose(u)
        assert np.allclose(kak.unitary(), u, atol=1e-12)
        assert np.allclose(kak.coordinates, coordinates, atol=1e-12)
        assert np.allclose(cartanq.weyl_coordinates(u), coordinates, atol=1e-12)


def test_local_gates_have_zero_coordinates(rng):
    for _ in range(20):
        u = np.exp(1j * rng.uniform(0, 6)) * random_local()
        kak = cartanq.canonical_decompose(u)
        assert np.allclose(kak.coordinates, 0.0, atol=1e-12)
        assert np.allclose(kak.unitary(), u, atol=1e-12)


def test_coordinates_are_invariant_under_local_gates(rng):
    for _ in range(50):
        u = cirq.testing.random_unitary(4)
        v = random_local() @ u @ random_local() * np.exp(1j * rng.uniform(0, 6))
        assert np.allclose(cartanq.weyl_coordinates(u), cartanq.weyl_coordinates(v), atol=1e-11)


def test_weyl_coordinates_is_vectorized_and_consistent():
    batch = np.array([cirq.testing.random_unitary(4) for _ in range(40)]).reshape(8, 5, 4, 4)
    coordinates = cartanq.weyl_coordinates(batch)
    assert coordinates.shape == (8, 5, 3)
    for index in np.ndindex(8, 5):
        expected = cartanq.canonical_decompose(batch[index]).coordinates
        assert np.allclose(coordinates[index], expected, atol=1e-12)


def test_canonicalize_coordinates_preserves_the_gate_class(rng):
    raw = rng.uniform(-5, 5, size=(200, 3))
    canonical = cartanq.canonicalize_coordinates(raw)
    assert canonical.shape == raw.shape
    for before, after in zip(raw, canonical):
        assert cartanq.in_weyl_chamber(after, atol=1e-11)
        assert np.allclose(
            cartanq.weyl_coordinates(cartanq.canonical_unitary(*before)), after, atol=1e-11
        )
    # Points of the chamber are left alone.
    assert np.allclose(cartanq.canonicalize_coordinates(canonical), canonical, atol=1e-14)


def test_sign_of_z_is_fixed_on_the_face_x_equals_quarter_pi():
    # (π/4, y, z) and (π/4, y, -z) are the same class; z >= 0 is the convention.
    kak = cartanq.canonical_decompose(cartanq.canonical_unitary(PI / 4, 0.3, -0.2))
    assert np.allclose(kak.coordinates, (PI / 4, 0.3, 0.2), atol=1e-12)
    assert np.allclose(cartanq.canonicalize_coordinates((PI / 4, 0.3, -0.2)), (PI / 4, 0.3, 0.2))
    # Away from that face the sign of z is meaningful.
    assert np.allclose(cartanq.canonicalize_coordinates((0.5, 0.3, -0.2)), (0.5, 0.3, -0.2))


def test_decompose_near_follows_the_reference_across_the_mirror_face():
    gate = cartanq.canonical_unitary(PI / 4 - 1e-9, 0.3, -0.2)
    assert cartanq.canonical_decompose(gate).coordinates[2] < 0
    near = _decompose_near(gate, (PI / 4, 0.3, 0.2))
    assert np.allclose(near.coordinates, (PI / 4, 0.3, 0.2), atol=1e-8)
    assert np.allclose(near.unitary(), gate, atol=1e-12)


def test_mirror_coordinates_describe_swap_times_gate():
    for _ in range(100):
        coordinates = cartanq.weyl_coordinates(cirq.testing.random_unitary(4))
        mirrored = cartanq.mirror_coordinates(*coordinates)
        assert cartanq.in_weyl_chamber(mirrored)
        expected = cartanq.weyl_coordinates(SWAP @ cartanq.canonical_unitary(*coordinates))
        assert np.allclose(mirrored, expected, atol=1e-10)
    # Mirroring exchanges identity <-> SWAP and CNOT <-> iSWAP.
    assert np.allclose(cartanq.mirror_coordinates(0, 0, 0), (PI / 4, PI / 4, PI / 4))
    assert np.allclose(cartanq.mirror_coordinates(PI / 4, PI / 4, PI / 4), (0, 0, 0))
    assert np.allclose(cartanq.mirror_coordinates(PI / 4, 0, 0), (PI / 4, PI / 4, 0))


def test_mirror_coordinates_stay_in_the_chamber_on_its_boundary():
    """Targets with z = 0 are mirrored onto the face x = π/4, where z >= 0."""
    for coordinates in [(0, 0, 0), (PI / 8, 0, 0), (PI / 8, PI / 8, 0), (0.5, 0.2, 0), (0.3, 0.3, -0.3),
                        (0.3, 0.3, 0.3), (PI / 4, 0.2, 0.1), (PI / 4, PI / 4, 0)]:
        mirrored = cartanq.mirror_coordinates(*coordinates)
        assert cartanq.in_weyl_chamber(mirrored)
        expected = cartanq.weyl_coordinates(SWAP @ cartanq.canonical_unitary(*coordinates))
        assert np.allclose(mirrored, expected, atol=1e-10)
        # Mirroring twice gives the original class back.
        assert np.allclose(cartanq.mirror_coordinates(*mirrored), coordinates, atol=1e-12)


def test_mirror_coordinates_next_to_the_face_use_its_representative():
    """For 0 < z < atol the image is closer than atol to the face x = π/4, where z >= 0."""
    for z in (1e-17, 1e-15, 1e-13, 9e-13):
        mirrored = cartanq.mirror_coordinates(0.6, 0.3, z)
        assert mirrored == (PI / 4 + z, PI / 4 - 0.3, PI / 4 - 0.6)
        expected = cartanq.weyl_coordinates(SWAP @ cartanq.canonical_unitary(0.6, 0.3, z))
        assert np.allclose(mirrored, expected, atol=1e-14, rtol=0)
        assert np.allclose(cartanq.mirror_coordinates(*mirrored), (0.6, 0.3, z), atol=1e-15, rtol=0)
    # From the tolerance on, the image is the point short of the face, with z < 0.
    assert cartanq.mirror_coordinates(0.6, 0.3, 1e-12) == (PI / 4 - 1e-12, PI / 4 - 0.3, 0.6 - PI / 4)
    for z in (2e-12, 1e-11, 1e-6):
        mirrored = cartanq.mirror_coordinates(0.6, 0.3, z)
        assert mirrored == (PI / 4 - z, PI / 4 - 0.3, 0.6 - PI / 4)
        expected = cartanq.weyl_coordinates(SWAP @ cartanq.canonical_unitary(0.6, 0.3, z))
        assert np.allclose(mirrored, expected, atol=1e-14, rtol=0)
    # The tolerance is the one of weyl_coordinates.
    gate = SWAP @ cartanq.canonical_unitary(0.6, 0.3, 1e-9)
    assert np.allclose(
        cartanq.mirror_coordinates(0.6, 0.3, 1e-9, atol=1e-8), cartanq.weyl_coordinates(gate, atol=1e-8), atol=1e-14, rtol=0
    )
    assert cartanq.mirror_coordinates(0.6, 0.3, 1e-9, atol=1e-8)[2] > 0 > cartanq.mirror_coordinates(0.6, 0.3, 1e-9)[2]


def test_in_weyl_chamber():
    assert cartanq.in_weyl_chamber((0.5, 0.3, -0.2))
    assert not cartanq.in_weyl_chamber((0.3, 0.5, 0.0))
    assert not cartanq.in_weyl_chamber((1.0, 0.1, 0.0))
    assert not cartanq.in_weyl_chamber((0.5, 0.2, -0.3))


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        cartanq.canonical_decompose(np.eye(2))
    with pytest.raises(ValueError):
        cartanq.canonical_decompose(2 * np.eye(4))
    with pytest.raises(ValueError):
        cartanq.weyl_coordinates(np.eye(3))
