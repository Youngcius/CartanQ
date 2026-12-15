import numpy as np
import pytest

import cartanq
from cartanq.linalg import SWAP, determinant
from cartanq.weyl import _decompose_near

PI = np.pi


def random_local(rng):
    return np.kron(cartanq.random_unitary(2, rng), cartanq.random_unitary(2, rng))


def test_decomposition_reconstructs_random_unitaries(rng):
    for _ in range(500):
        u = cartanq.random_unitary(4, rng)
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
def test_decomposition_on_walls_edges_and_corners(coordinates, rng):
    """Degenerate spectra are the hard case for the eigen-decomposition."""
    for _ in range(5):
        u = random_local(rng) @ cartanq.canonical_gate(*coordinates) @ random_local(rng)
        kak = cartanq.canonical_decompose(u)
        assert np.allclose(kak.unitary(), u, atol=1e-12)
        assert np.allclose(kak.coordinates, coordinates, atol=1e-12)
        assert np.allclose(cartanq.weyl_coordinates(u), coordinates, atol=1e-12)


def test_local_gates_have_zero_coordinates(rng):
    for _ in range(20):
        u = np.exp(1j * rng.uniform(0, 6)) * random_local(rng)
        kak = cartanq.canonical_decompose(u)
        assert np.allclose(kak.coordinates, 0.0, atol=1e-12)
        assert np.allclose(kak.unitary(), u, atol=1e-12)


def test_coordinates_are_invariant_under_local_gates(rng):
    for _ in range(50):
        u = cartanq.random_unitary(4, rng)
        v = random_local(rng) @ u @ random_local(rng) * np.exp(1j * rng.uniform(0, 6))
        assert np.allclose(cartanq.weyl_coordinates(u), cartanq.weyl_coordinates(v), atol=1e-11)


def test_weyl_coordinates_is_vectorised_and_consistent(rng):
    batch = np.array([cartanq.random_unitary(4, rng) for _ in range(40)]).reshape(8, 5, 4, 4)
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
            cartanq.weyl_coordinates(cartanq.canonical_gate(*before)), after, atol=1e-11
        )
    # Points of the chamber are left alone.
    assert np.allclose(cartanq.canonicalize_coordinates(canonical), canonical, atol=1e-14)


def test_sign_of_z_is_fixed_on_the_face_x_equals_quarter_pi():
    # (π/4, y, z) and (π/4, y, -z) are the same class; z >= 0 is the convention.
    kak = cartanq.canonical_decompose(cartanq.canonical_gate(PI / 4, 0.3, -0.2))
    assert np.allclose(kak.coordinates, (PI / 4, 0.3, 0.2), atol=1e-12)
    assert np.allclose(cartanq.canonicalize_coordinates((PI / 4, 0.3, -0.2)), (PI / 4, 0.3, 0.2))
    # Away from that face the sign of z is meaningful.
    assert np.allclose(cartanq.canonicalize_coordinates((0.5, 0.3, -0.2)), (0.5, 0.3, -0.2))


def test_decompose_near_follows_the_reference_across_the_mirror_face():
    gate = cartanq.canonical_gate(PI / 4 - 1e-9, 0.3, -0.2)
    assert cartanq.canonical_decompose(gate).coordinates[2] < 0
    near = _decompose_near(gate, (PI / 4, 0.3, 0.2))
    assert np.allclose(near.coordinates, (PI / 4, 0.3, 0.2), atol=1e-8)
    assert np.allclose(near.unitary(), gate, atol=1e-12)


def test_mirror_coordinates_describe_swap_times_gate(rng):
    for _ in range(100):
        coordinates = cartanq.weyl_coordinates(cartanq.random_unitary(4, rng))
        mirrored = cartanq.mirror_coordinates(*coordinates)
        assert cartanq.in_weyl_chamber(mirrored)
        expected = cartanq.weyl_coordinates(SWAP @ cartanq.canonical_gate(*coordinates))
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
        expected = cartanq.weyl_coordinates(SWAP @ cartanq.canonical_gate(*coordinates))
        assert np.allclose(mirrored, expected, atol=1e-10)
        # Mirroring twice gives the original class back.
        assert np.allclose(cartanq.mirror_coordinates(*mirrored), coordinates, atol=1e-12)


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
