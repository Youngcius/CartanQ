"""End-to-end tests of Algorithm 1: U = (A1 ⊗ A2) exp(-i tau (H + H1 + H2)) (B1 ⊗ B2)."""

import doctest

import cirq
import numpy as np
import pytest

import cartanq
import cartanq.pulse.ashn
from cartanq import Subscheme
from cartanq.utils.linalg import I2, SWAP, X, Z, determinant, local_hamiltonian

import gates_ref
from test_gates import MATRICES

PI = np.pi


def random_coupling(rng) -> np.ndarray:
    """A generic two-qubit Hamiltonian: two-body, single-qubit and identity terms."""
    return cartanq.random_hermitian(4, rng) * rng.uniform(0.2, 3.0)


def assert_valid(pulse: cartanq.AshNPulse, atol: float = 1e-9) -> None:
    """The defining identity of Algorithm 1 and the structure of its outputs."""
    assert np.allclose(pulse.unitary(), pulse.target, atol=atol)
    assert pulse.infidelity() < 1e-12
    assert abs(abs(pulse.global_phase) - 1) < 1e-12
    for gate in (pulse.a1, pulse.a2, pulse.b1, pulse.b2):
        assert gate.shape == (2, 2)
        assert np.allclose(gate.conj().T @ gate, I2, atol=1e-11)
        assert np.isclose(determinant(gate), 1.0)
    for drive in (pulse.h1, pulse.h2):
        assert drive.shape == (2, 2)
        assert np.allclose(drive, drive.conj().T, atol=1e-12)
    # The bare evolution is already locally equivalent to the target.
    realized = cartanq.weyl_coordinates(pulse.evolution())
    target = np.array(pulse.coordinates)
    mirror = np.array([PI / 2 - realized[0], realized[1], -realized[2]])
    assert min(np.abs(realized - target).max(), np.abs(mirror - target).max()) < 1e-9
    assert pulse.coordinate_error() < 1e-9


# ---------------------------------------------------------------------------
# Named gates and random instances
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("gate_name", sorted(MATRICES))
@pytest.mark.parametrize("coupling_name", ["XY", "XX", "generic"])
def test_named_gates(gate_name, coupling_name):
    coupling = {
        "XY": cartanq.xy_coupling(1.0),
        "XX": cartanq.xx_coupling(1.0),
        "generic": random_coupling(np.random.default_rng(99)),
    }[coupling_name]
    scheme = cartanq.AshN(coupling)
    target = MATRICES[gate_name]
    pulse = scheme.implement(target)
    assert_valid(pulse)
    assert np.allclose(pulse.target, target)
    assert not pulse.mirrored
    assert pulse.tau == pytest.approx(scheme.duration(target), rel=1e-10)
    assert np.allclose(pulse.coordinates, gates_ref.WEYL_COORDINATES[gate_name], atol=1e-11)


def test_random_couplings_and_haar_random_targets(rng):
    subschemes = set()
    for _ in range(250):
        coupling = random_coupling(rng)
        target = cirq.testing.random_unitary(4)
        pulse = cartanq.implement(target, coupling)
        assert_valid(pulse)
        subschemes.add(pulse.subscheme)
        assert pulse.tau == pytest.approx(cartanq.AshN(coupling).duration(target), rel=1e-10)
    assert subschemes == set(Subscheme)


def test_targets_with_arbitrary_global_phase_and_local_dressing(rng):
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    for name in ["CNOT", "SWAP", "B", "QFT"]:
        left = np.kron(cirq.testing.random_unitary(2), cirq.testing.random_unitary(2))
        right = np.kron(cirq.testing.random_unitary(2), cirq.testing.random_unitary(2))
        target = np.exp(1j * rng.uniform(0, 6)) * left @ MATRICES[name] @ right
        pulse = scheme.implement(target)
        assert_valid(pulse)
        # Local dressing changes the corrections, not the pulse.
        bare = scheme.implement(MATRICES[name])
        assert pulse.tau == pytest.approx(bare.tau)
        assert pulse.omega1 == pytest.approx(bare.omega1, abs=1e-8)
        assert pulse.omega2 == pytest.approx(bare.omega2, abs=1e-8)
        assert pulse.delta == pytest.approx(bare.delta, abs=1e-8)


def test_local_and_identity_targets_need_no_interaction(rng):
    scheme = cartanq.AshN(random_coupling(rng))
    for target in [np.eye(4), np.kron(cirq.testing.random_unitary(2), cirq.testing.random_unitary(2))]:
        pulse = scheme.implement(target)
        assert pulse.tau == 0.0
        assert_valid(pulse)


# ---------------------------------------------------------------------------
# Structure of the solution
# ---------------------------------------------------------------------------


def test_drives_in_the_canonical_frame_are_x_and_z_only():
    """For H = a XX + b YY + c ZZ the drives are (Omega1 ± Omega2) X + delta Z (line 33)."""
    scheme = cartanq.AshN((1.0, 0.6, 0.25))
    for name in ["CNOT", "SWAP", "QFT", "B"]:
        pulse = scheme.implement(MATRICES[name])
        assert np.allclose(pulse.h1, (pulse.omega1 + pulse.omega2) * X + pulse.delta * Z, atol=1e-12)
        assert np.allclose(pulse.h2, (pulse.omega1 - pulse.omega2) * X + pulse.delta * Z, atol=1e-12)
        a1, a2 = pulse.rabi_amplitudes
        assert np.allclose(pulse.h1, -a1 / 2 * X + pulse.delta * Z, atol=1e-12)
        assert np.allclose(pulse.h2, -a2 / 2 * X + pulse.delta * Z, atol=1e-12)
        if pulse.subscheme is Subscheme.ND:
            assert pulse.delta == 0.0
        elif pulse.subscheme is Subscheme.EA_PLUS:
            assert pulse.omega1 == 0.0  # equal amplitudes, opposite signs
            assert np.allclose(pulse.h1 - pulse.delta * Z, -(pulse.h2 - pulse.delta * Z))
        else:
            assert pulse.omega2 == 0.0  # equal amplitudes, same sign
            assert np.allclose(pulse.h1, pulse.h2)


@pytest.mark.parametrize("coupling_name", ["XY", "XX"])
def test_drives_for_standard_couplings_are_in_the_device_frame(coupling_name):
    """XY and XX couplings are in normal form, so the drives are those of the paper."""
    coupling = {"XY": cartanq.xy_coupling(1.3), "XX": cartanq.xx_coupling(1.3)}[coupling_name]
    scheme = cartanq.AshN(coupling)
    for name in ["CNOT", "SWAP", "B", "QFT"]:
        pulse = scheme.implement(MATRICES[name])
        assert np.allclose(pulse.h1, (pulse.omega1 + pulse.omega2) * X + pulse.delta * Z, atol=1e-12)
        assert np.allclose(pulse.h2, (pulse.omega1 - pulse.omega2) * X + pulse.delta * Z, atol=1e-12)
    # CNOT under XY coupling: a resonant drive of amplitude sqrt(15) g on qubit 1 only.
    if coupling_name == "XY":
        cnot = scheme.implement(gates_ref.CNOT)
        assert np.allclose(cnot.h1, np.sqrt(15) / 2 * 1.3 * X, atol=1e-10)
        assert np.allclose(cnot.h2, 0.0, atol=1e-10)
        assert cnot.rabi_amplitudes == pytest.approx((-np.sqrt(15) * 1.3, 0.0), abs=1e-10)
        assert str(cnot.rabi_amplitudes[1]) == "0.0"  # no negative zero


def test_drives_cancel_the_local_terms_of_the_coupling(rng):
    """Line 35: H + H1 + H2 is the canonical driven Hamiltonian in a rotated local frame."""
    coupling = random_coupling(rng)
    scheme = cartanq.AshN(coupling)
    pulse = scheme.implement(gates_ref.B)
    nf = scheme.normal_form
    frame = np.kron(nf.u1, nf.u2)
    expected = (
        frame @ pulse.parameters.hamiltonian() @ frame.conj().T + nf.offset * np.eye(4)
    )
    assert np.allclose(pulse.hamiltonian(), expected, atol=1e-11)
    assert np.allclose(pulse.hamiltonian(), coupling + local_hamiltonian(pulse.h1, pulse.h2))
    # Without drives the coupling's own local terms would spoil the gate.
    assert np.allclose(cartanq.normal_form(pulse.hamiltonian()).coefficients, nf.coefficients, atol=1e-11)


def test_pulse_is_independent_of_the_local_frame_of_the_coupling(rng):
    base = cartanq.canonical_hamiltonian(1.0, 0.6, 0.25)
    reference = cartanq.AshN(base).implement(gates_ref.QFT2)
    for _ in range(5):
        frame = np.kron(cirq.testing.random_unitary(2), cirq.testing.random_unitary(2))
        coupling = frame @ base @ frame.conj().T + local_hamiltonian(
            cartanq.random_hermitian(2, rng), cartanq.random_hermitian(2, rng)
        )
        pulse = cartanq.AshN(coupling).implement(gates_ref.QFT2)
        assert_valid(pulse)
        assert pulse.tau == pytest.approx(reference.tau)
        assert abs(pulse.delta) == pytest.approx(abs(reference.delta), abs=1e-8)
        assert abs(pulse.omega1) + abs(pulse.omega2) == pytest.approx(
            abs(reference.omega1) + abs(reference.omega2), abs=1e-8
        )


def test_time_optimality_scales_with_the_coupling_strength():
    for g in [0.5, 1.0, 4.0]:
        scheme = cartanq.AshN(cartanq.xy_coupling(g))
        assert scheme.strength == pytest.approx(g)
        assert scheme.coefficients == pytest.approx((g / 2, g / 2, 0.0))
        pulse = scheme.implement(gates_ref.CNOT)
        assert pulse.tau == pytest.approx(PI / (2 * g))
        # Amplitudes are proportional to g, so that amplitude * time is invariant.
        assert pulse.omega1 * pulse.tau == pytest.approx(np.sqrt(15) * PI / 8)


def test_no_shorter_pulse_exists_within_the_ansatz(rng):
    """Shortening tau by 2% must make the target unreachable for any (Omega1, Omega2, delta)."""
    from scipy.optimize import minimize

    scheme = cartanq.AshN((1.0, 0.6, 0.25))
    target = cartanq.canonical_unitary(0.55, 0.3, 0.1)
    pulse = scheme.implement(target)
    coupling = scheme.coupling

    def distance(parameters, tau):
        o1, o2, d = parameters
        h = coupling + local_hamiltonian((o1 + o2) * X + d * Z, (o1 - o2) * X + d * Z)
        realized = cartanq.weyl_coordinates(cartanq.evolution_operator(h, tau))
        return np.abs(realized - np.array(pulse.coordinates)).max()

    exact = [pulse.omega1, pulse.omega2, pulse.delta]
    assert distance(exact, pulse.tau) < 1e-11
    best = min(
        minimize(distance, rng.uniform(-4, 4, size=3), args=(0.98 * pulse.tau,), method="Nelder-Mead").fun
        for _ in range(25)
    )
    assert best > 1e-3


# ---------------------------------------------------------------------------
# Gate mirroring (Section 4.3)
# ---------------------------------------------------------------------------


def test_mirroring_implements_swap_times_target():
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    for _ in range(20):
        target = cirq.testing.random_unitary(4)
        pulse = scheme.implement(target, mirror=True)
        assert pulse.mirrored
        assert np.allclose(pulse.target, SWAP @ target)
        assert_valid(pulse)
        expected = cartanq.mirror_coordinates(*cartanq.weyl_coordinates(target))
        assert np.allclose(pulse.coordinates, expected, atol=1e-9)


def test_mirroring_tames_near_identity_gates():
    """Fig. 5: near-identity gates need huge drives; their mirrors do not."""
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    target = cartanq.canonical_unitary(PI / 64, 0.0, 0.0)
    direct = scheme.implement(target)
    mirrored = scheme.implement(target, mirror=True)
    assert_valid(direct)
    assert_valid(mirrored)
    assert direct.omega1 > 10.0
    assert abs(mirrored.omega1) + abs(mirrored.omega2) + abs(mirrored.delta) < 3.0
    # The price is a longer gate; the SWAP itself is free (a relabeling of qubits).
    assert mirrored.tau > direct.tau
    assert np.allclose(SWAP @ mirrored.unitary(), target, atol=1e-9)


def test_automatic_mirroring_uses_the_l1_threshold():
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    # QFT example of Fig. 5: Can(π/8, 0, 0) is kept, Can(π/16, 0, 0) and smaller are mirrored.
    kept = scheme.implement(cartanq.canonical_unitary(PI / 8, 0, 0), mirror="auto")
    assert not kept.mirrored
    for k in (16, 32, 64):
        pulse = scheme.implement(cartanq.canonical_unitary(PI / k, 0, 0), mirror="auto")
        assert pulse.mirrored
        assert_valid(pulse)
    custom = scheme.implement(
        cartanq.canonical_unitary(PI / 8, 0, 0), mirror="auto", mirror_threshold=0.5
    )
    assert custom.mirrored
    assert cartanq.DEFAULT_MIRROR_THRESHOLD == pytest.approx(0.3)
    with pytest.raises(ValueError):
        scheme.implement(gates_ref.CNOT, mirror="sometimes")


def test_singular_targets_raise_and_are_resolved_by_mirroring():
    """For a != b the wall x = y is a control singularity of the EA subschemes."""
    scheme = cartanq.AshN((1.0, 0.5, 0.5))
    target = cartanq.canonical_unitary(PI / 8, PI / 8, 0.0)
    with pytest.raises(cartanq.SingularTargetError):
        scheme.implement(target)
    for mode in (True, "auto"):
        pulse = scheme.implement(target, mirror=mode)
        assert pulse.mirrored
        assert_valid(pulse)
        assert (abs(pulse.omega1) + abs(pulse.omega2) + abs(pulse.delta)) * pulse.tau < 6.0
    # A regular target is left alone by "auto".
    assert not scheme.implement(gates_ref.CNOT, mirror="auto").mirrored
    assert issubclass(cartanq.SingularTargetError, RuntimeError)


def test_max_drive_angle_is_forwarded():
    scheme = cartanq.AshN((1.0, 0.5, 0.5))
    target = cartanq.canonical_unitary(PI / 8 + 1e-4, PI / 8 - 1e-4, 0.0)
    strong = scheme.implement(target)
    assert_valid(strong)
    angle = (abs(strong.omega1) + abs(strong.omega2) + abs(strong.delta)) * strong.tau
    assert angle > 10.0
    with pytest.raises(cartanq.SingularTargetError):
        scheme.implement(target, max_drive_angle=10.0)
    with pytest.raises(cartanq.SingularTargetError):
        scheme.solve(target, max_drive_angle=10.0)
    assert scheme.implement(target, mirror="auto", max_drive_angle=10.0).mirrored


# ---------------------------------------------------------------------------
# API details
# ---------------------------------------------------------------------------


def test_constructor_accepts_coefficients_or_a_matrix():
    from_matrix = cartanq.AshN(cartanq.canonical_hamiltonian(0.2, 0.9, -0.5))
    from_triple = cartanq.AshN((0.2, 0.9, -0.5))
    assert np.allclose(from_matrix.coupling, from_triple.coupling)
    assert from_triple.coefficients == pytest.approx((0.9, 0.5, -0.2))
    assert from_triple.strength == pytest.approx(1.6)
    assert_valid(from_triple.implement(gates_ref.SQISW))


def test_constructor_rejects_hamiltonians_without_coupling():
    with pytest.raises(ValueError):
        cartanq.AshN(local_hamiltonian(X, Z))
    with pytest.raises(ValueError):
        cartanq.AshN(np.zeros((4, 4)))
    with pytest.raises(ValueError):
        cartanq.AshN(np.triu(np.ones((4, 4))))


def test_duration_accepts_unitaries_coordinates_and_batches():
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    assert scheme.duration(gates_ref.CNOT) == pytest.approx(PI / 2)
    assert scheme.duration((PI / 4, 0, 0)) == pytest.approx(PI / 2)
    batch = np.array([cirq.testing.random_unitary(4) for _ in range(6)])
    durations = scheme.duration(batch)
    assert durations.shape == (6,)
    assert durations[3] == pytest.approx(scheme.implement(batch[3]).tau)
    assert np.allclose(scheme.duration(cartanq.weyl_coordinates(batch)), durations)


def test_subscheme_accepts_unitaries_coordinates_and_batches():
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    assert scheme.subscheme(gates_ref.CNOT) is Subscheme.ND
    assert scheme.subscheme(gates_ref.WEYL_COORDINATES["SWAP"]) is Subscheme.EA_MINUS
    batch = np.array([cirq.testing.random_unitary(4) for _ in range(8)])
    labels = scheme.subscheme(batch)
    assert labels.shape == (8,)
    for unitary, label in zip(batch, labels):
        assert scheme.implement(unitary).subscheme == label


def test_solve_returns_canonical_frame_parameters(rng):
    scheme = cartanq.AshN(random_coupling(rng))
    target = cirq.testing.random_unitary(4)
    from_unitary = scheme.solve(target)
    from_coordinates = scheme.solve(cartanq.weyl_coordinates(target))
    assert isinstance(from_unitary, cartanq.PulseParameters)
    assert from_unitary.tau == pytest.approx(from_coordinates.tau)
    assert from_unitary.coefficients == pytest.approx(scheme.coefficients)
    pulse = scheme.implement(target)
    assert pulse.parameters.omega1 == pytest.approx(from_unitary.omega1, abs=1e-9)
    assert pulse.delta == pytest.approx(from_unitary.delta, abs=1e-9)


def test_invalid_targets_are_rejected():
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    with pytest.raises(ValueError):
        scheme.implement(np.eye(2))
    with pytest.raises(ValueError):
        scheme.implement(2 * np.eye(4))


def test_repr_and_docstring_example():
    pulse = cartanq.AshN(cartanq.xy_coupling(1.0)).implement(gates_ref.CNOT)
    text = repr(pulse)
    assert "subscheme=ND" in text and "mirrored=False" in text
    assert doctest.testmod(cartanq.pulse.ashn).failed == 0
