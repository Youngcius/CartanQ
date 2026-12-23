"""Tests of the canonical-frame solver (lines 3-32 of Algorithm 1)."""

import numpy as np
import pytest

import cartanq
import gates_ref
from cartanq.pulse import Subscheme
from cartanq.pulse.solver import _ea_amplitudes
from cartanq.utils.linalg import I2, XX, YY, X, Z, random_unitary
from conftest import COUPLINGS, weyl_lattice

PI = np.pi
XI, IX = np.kron(X, I2), np.kron(I2, X)
ZI_IZ = np.kron(Z, I2) + np.kron(I2, Z)


def drive_angle(pulse) -> float:
    return (abs(pulse.omega1) + abs(pulse.omega2) + abs(pulse.delta)) * pulse.tau


# ---------------------------------------------------------------------------
# Durations: Theorem 1, Fig. 6(a) and Table 3 of the paper
# ---------------------------------------------------------------------------

#: Fig. 6(a): durations under XY coupling in units of π/g.
XY_DURATIONS = {
    "SQiSW": 0.25,
    "iSWAP": 0.5,
    "QTSW": 0.1875,
    "SQSW": 0.375,
    "SWAP": 0.75,
    "CV": 0.25,
    "CNOT": 0.5,
    "B": 0.5,
    "ECP": 0.5,
    "QFT": 0.625,
}


@pytest.mark.parametrize("name", sorted(XY_DURATIONS))
def test_durations_of_common_gates_under_xy_coupling(name):
    g = 1.7
    tau = cartanq.pulse.gate_duration(gates_ref.WEYL_COORDINATES[name], (g / 2, g / 2, 0.0))
    assert tau * g / PI == pytest.approx(XY_DURATIONS[name], abs=1e-12)


def test_cnot_is_faster_than_the_conventional_cz_scheme():
    # Section 4.4: π/(2g) versus π/(√2 g) on flux-tunable transmons.
    g = 1.0
    tau = cartanq.pulse.gate_duration(gates_ref.WEYL_COORDINATES["CNOT"], (g / 2, g / 2, 0.0))
    assert tau == pytest.approx(PI / (2 * g))
    assert (PI / (np.sqrt(2) * g)) / tau == pytest.approx(np.sqrt(2))


def test_gate_duration_matches_the_bound_of_theorem_1(rng):
    for _ in range(200):
        a, b, c = np.sort(np.abs(rng.normal(size=3)))[::-1] * [1, 1, rng.choice([-1, 1])]
        x, y, z = cartanq.weyl_coordinates(random_unitary(4, rng))
        tau1 = max(x / a, (x + y + z) / (a + b + c), (x + y - z) / (a + b - c))
        tau2 = max(
            (PI / 2 - x) / a,
            (PI / 2 - x + y - z) / (a + b + c),
            (PI / 2 - x + y + z) / (a + b - c),
        )
        assert cartanq.pulse.gate_duration((x, y, z), (a, b, c)) == pytest.approx(min(tau1, tau2))


def test_gate_duration_is_vectorized(rng):
    coordinates = cartanq.weyl_coordinates(np.array([random_unitary(4, rng) for _ in range(12)]))
    durations = cartanq.pulse.gate_duration(coordinates.reshape(3, 4, 3), (1.0, 0.6, 0.2))
    assert durations.shape == (3, 4)
    assert durations[1, 2] == pytest.approx(cartanq.pulse.gate_duration(coordinates[6], (1.0, 0.6, 0.2)))
    assert isinstance(cartanq.pulse.gate_duration(coordinates[0], (1.0, 0.6, 0.2)), float)


@pytest.mark.parametrize(
    "coefficients, expected",
    [((0.5, 0.5, 0.0), 1.341), ((1.0, 0.0, 0.0), 1.178)],
    ids=["XY", "XX"],
)
def test_haar_average_duration_reproduces_table_3(coefficients, expected):
    """Table 3: average SU(4) duration of 1.341/g (XY) and 1.178/g (XX)."""
    rng = np.random.default_rng(3)
    unitaries = np.array([random_unitary(4, rng) for _ in range(20000)])
    durations = cartanq.pulse.gate_duration(cartanq.weyl_coordinates(unitaries), coefficients)
    assert durations.mean() == pytest.approx(expected, abs=0.01)


def test_invalid_coefficients_are_rejected():
    for bad in [(0.5, 1.0, 0.0), (1.0, 0.2, 0.5), (0.0, 0.0, 0.0), (-1.0, 0.5, 0.0)]:
        with pytest.raises(ValueError):
            cartanq.pulse.gate_duration((0.1, 0.1, 0.0), bad)
        with pytest.raises(ValueError):
            cartanq.pulse.solve_pulse((0.1, 0.1, 0.0), bad)


# ---------------------------------------------------------------------------
# The EA equation (lines 17-18)
# ---------------------------------------------------------------------------


def lhs_as_printed_in_the_paper(alpha, beta, eta, t):
    """Line 17 of Algorithm 1, transcribed literally."""
    w3 = ((1 - alpha) * (1 + alpha + beta) - (1 - alpha + beta) * eta) / (
        (1 - alpha + beta) * (1 - eta + alpha + 2 * beta)
    )
    w2 = (beta * (1 + alpha + beta) - (1 - alpha + beta) * eta) / ((1 - alpha + beta) * (2 * alpha + beta - eta))
    w1 = ((1 + alpha - eta) * eta - beta * (1 - alpha - eta)) / (
        (2 * alpha + beta - eta) * (1 + alpha + 2 * beta - eta)
    )
    return (
        w3 * np.exp(-1j * (2 + 2 * beta - eta) * t)
        + w2 * np.exp(1j * (eta - 2 * alpha) * t)
        + w1 * np.exp(1j * (2 * alpha + 2 * beta - eta) * t)
    )


def random_ea_point(rng):
    eta = rng.uniform(0, 1)
    alpha = rng.uniform(0, 1)
    beta = rng.uniform(max(0.0, eta - alpha), 5)
    return alpha, beta, eta, rng.uniform(0.01, PI)


def test_ea_lhs_equals_the_formula_printed_in_the_paper(rng):
    checked = 0
    while checked < 500:
        alpha, beta, eta, t = random_ea_point(rng)
        if min(abs(1 - alpha + beta), abs(2 * alpha + beta - eta)) < 1e-2:
            continue  # the printed form is 0/0 there
        assert cartanq.pulse.ea_lhs(alpha, beta, eta, t) == pytest.approx(
            lhs_as_printed_in_the_paper(alpha, beta, eta, t), abs=1e-11
        )
        checked += 1


def test_ea_parametrization_gives_the_spectrum_and_the_trace(rng):
    """(alpha, beta) parametrize the triplet eigenvalues; lhs is Tr[exp(-itH) YY] on it."""
    for _ in range(300):
        alpha, beta, eta, t = random_ea_point(rng)
        drive, detuning = _ea_amplitudes(alpha, beta, eta)
        h = XX + (1 - eta) * YY + drive * (XI + IX) + detuning * ZI_IZ
        expected = [eta - 2 * (alpha + beta), 2 * alpha - eta, 2 - eta + 2 * beta, -(2 - eta)]
        assert np.allclose(np.linalg.eigvalsh(h), np.sort(expected), atol=1e-12)
        # The singlet is an eigenvector of H with energy -(2 - eta), and YY = -1 on it.
        trace = np.trace(cartanq.utils.evolution_operator(h, t) @ YY) + np.exp(1j * (2 - eta) * t)
        assert cartanq.pulse.ea_lhs(alpha, beta, eta, t) == pytest.approx(trace, abs=1e-12)


def test_ea_lhs_is_finite_and_continuous_at_the_removable_singularities():
    eta, t = 0.3, 0.7
    for alpha, beta in [(1.0, 0.0), (0.0, eta)]:
        at = cartanq.pulse.ea_lhs(alpha, beta, eta, t)
        assert np.isfinite(at)
        assert cartanq.pulse.ea_lhs(alpha - 1e-7, beta + 2e-7, eta, t) == pytest.approx(at, abs=1e-5)
    # Arrays broadcast.
    assert cartanq.pulse.ea_lhs(np.linspace(0, 1, 5)[:, None], np.linspace(1, 2, 4)[None, :], eta, t).shape == (5, 4)


def test_ea_rhs():
    x, y, z = 0.4, 0.3, -0.1
    expected = np.exp(1j * (x - y - z)) - np.exp(1j * (y - x - z)) + np.exp(1j * (z - x - y))
    assert cartanq.pulse.ea_rhs(x, y, z) == pytest.approx(expected, abs=1e-15)
    assert cartanq.pulse.ea_rhs(0, 0, 0) == pytest.approx(1.0)


def test_undriven_evolution_solves_the_ea_equation():
    # Without drive (beta = 0, alpha = eta) the gate is Can(a t, b t, 0) with a = 1, b = 1 - eta.
    eta, t = 0.35, 0.8
    assert cartanq.pulse.ea_lhs(eta, 0.0, eta, t) == pytest.approx(
        cartanq.pulse.ea_rhs(t, (1 - eta) * t, 0.0), abs=1e-14
    )


# ---------------------------------------------------------------------------
# Closed-form results
# ---------------------------------------------------------------------------


def test_cnot_under_xy_coupling_has_a_closed_form():
    g = 1.3
    pulse = cartanq.pulse.solve_pulse(gates_ref.WEYL_COORDINATES["CNOT"], (g / 2, g / 2, 0.0))
    assert pulse.subscheme is Subscheme.ND
    assert pulse.tau == pytest.approx(PI / (2 * g))
    # S tau = π  =>  Omega1 = Omega2 = sqrt(15) g / 4: only qubit 1 is driven.
    assert pulse.omega1 == pytest.approx(np.sqrt(15) * g / 4)
    assert pulse.omega2 == pytest.approx(np.sqrt(15) * g / 4)
    assert pulse.delta == 0.0
    a1, a2 = pulse.rabi_amplitudes
    assert a1 == pytest.approx(-np.sqrt(15) * g) and a2 == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("s", [0.1, 0.25, 0.5, 0.8, 1.0])
def test_iswap_family_needs_no_drive_under_xy_coupling(s):
    pulse = cartanq.pulse.solve_pulse((s * PI / 4, s * PI / 4, 0.0), (0.5, 0.5, 0.0))
    assert pulse.subscheme is Subscheme.ND
    assert (pulse.omega1, pulse.omega2, pulse.delta) == (0.0, 0.0, 0.0)
    assert pulse.tau == pytest.approx(s * PI / 2)


@pytest.mark.parametrize("s", [0.1, 0.5, 1.0])
def test_cnot_family_needs_no_drive_under_xx_coupling(s):
    pulse = cartanq.pulse.solve_pulse((s * PI / 4, 0.0, 0.0), (1.0, 0.0, 0.0))
    assert pulse.subscheme is Subscheme.ND
    assert (pulse.omega1, pulse.omega2, pulse.delta) == (0.0, 0.0, 0.0)
    assert pulse.tau == pytest.approx(s * PI / 4)


def test_swap_under_xx_coupling_matches_figure_4():
    """Fig. 4: the optimal root for SWAP under XX coupling.

    The three triplet levels must be commensurate with the gate time, which
    gives (alpha, beta) = (2/3, 1) exactly.
    """
    g = 1.0
    pulse = cartanq.pulse.solve_pulse(gates_ref.WEYL_COORDINATES["SWAP"], (g, 0.0, 0.0))
    assert pulse.subscheme in (Subscheme.EA_PLUS, Subscheme.EA_MINUS)
    assert pulse.tau == pytest.approx(0.75 * PI / g)
    assert pulse.ea.eta == pytest.approx(1.0)
    assert (pulse.ea.alpha, pulse.ea.beta) == pytest.approx((2 / 3, 1.0), abs=1e-6)
    assert abs(pulse.omega1) + abs(pulse.omega2) == pytest.approx(np.sqrt(5) / 3 * g, abs=1e-9)
    assert abs(pulse.delta) == pytest.approx(2 * np.sqrt(2) / 3 * g, abs=1e-9)
    assert pulse.coordinate_error() < 1e-12


def test_iswap_under_xx_coupling_only_needs_a_detuning():
    # H = g XX + delta (ZI + IZ): the odd-parity block swaps, the even one makes a 2π turn.
    g = 0.8
    pulse = cartanq.pulse.solve_pulse(gates_ref.WEYL_COORDINATES["iSWAP"], (g, 0.0, 0.0))
    assert pulse.tau == pytest.approx(PI / (2 * g))
    assert abs(pulse.omega1) + abs(pulse.omega2) == pytest.approx(0.0, abs=1e-9)
    assert abs(pulse.delta) == pytest.approx(np.sqrt(3) / 2 * g, abs=1e-9)


def test_identity_needs_no_pulse():
    pulse = cartanq.pulse.solve_pulse((0.0, 0.0, 0.0), (1.0, 0.6, 0.2))
    assert (pulse.tau, pulse.omega1, pulse.omega2, pulse.delta) == (0.0, 0.0, 0.0, 0.0)
    assert np.allclose(pulse.unitary(), np.eye(4))


# ---------------------------------------------------------------------------
# Correctness over the whole Weyl chamber
# ---------------------------------------------------------------------------


def solve_or_none(coordinates, coefficients):
    try:
        return cartanq.pulse.solve_pulse(coordinates, coefficients)
    except cartanq.pulse.SingularTargetError:
        return None


@pytest.mark.parametrize("name", sorted(COUPLINGS))
def test_pulses_on_a_lattice_of_the_weyl_chamber(name):
    """Walls, edges and corners of the chamber are where ties and degeneracies live."""
    coefficients = COUPLINGS[name]
    a, b, _ = coefficients
    singular = 0
    for coordinates in weyl_lattice(4):
        pulse = solve_or_none(coordinates, coefficients)
        if pulse is None:
            # Only the wall x = y of an EA region can be singular, and only if a != b.
            assert coordinates[0] == coordinates[1] and a != b
            singular += 1
            continue
        assert pulse.coordinate_error() < 1e-10
        assert pulse.tau == pytest.approx(cartanq.pulse.gate_duration(coordinates, coefficients), rel=1e-11)
        assert np.allclose(pulse.coordinates, coordinates, atol=1e-12)
        if pulse.subscheme is Subscheme.ND:
            assert pulse.delta == 0.0
        elif pulse.subscheme is Subscheme.EA_PLUS:
            assert pulse.omega1 == 0.0
        else:
            assert pulse.omega2 == 0.0
    assert singular <= 6


@pytest.mark.parametrize("name", sorted(COUPLINGS))
def test_pulses_for_haar_random_targets(name, rng):
    coefficients = COUPLINGS[name]
    targets = cartanq.weyl_coordinates(np.array([random_unitary(4, rng) for _ in range(60)]))
    for coordinates in targets:
        pulse = cartanq.pulse.solve_pulse(coordinates, coefficients)
        assert pulse.coordinate_error() < 1e-11
        assert pulse.tau == pytest.approx(cartanq.pulse.gate_duration(coordinates, coefficients), rel=1e-11)
        assert drive_angle(pulse) < 20.0


def test_pulses_for_random_couplings_and_targets(rng):
    seen = set()
    for _ in range(300):
        magnitudes = np.sort(np.abs(rng.normal(size=3)))[::-1]
        coefficients = (magnitudes[0], magnitudes[1], magnitudes[2] * rng.choice([-1, 1]))
        coordinates = cartanq.weyl_coordinates(random_unitary(4, rng))
        pulse = cartanq.pulse.solve_pulse(coordinates, coefficients)
        seen.add(pulse.subscheme)
        assert pulse.coordinate_error() < 1e-11
        assert cartanq.utils.infidelity(pulse.unitary(), pulse.unitary()) < 1e-14
    assert seen == set(Subscheme)


def test_all_three_subschemes_partition_the_chamber_under_xy_coupling(rng):
    """Fig. 6(b): under XY coupling ND, EA+ and EA- all occupy a finite volume."""
    targets = cartanq.weyl_coordinates(np.array([random_unitary(4, rng) for _ in range(300)]))
    counts = dict.fromkeys(Subscheme, 0)
    for coordinates in targets:
        counts[cartanq.pulse.solve_pulse(coordinates, (0.5, 0.5, 0.0)).subscheme] += 1
    assert min(counts.values()) > 10
    assert counts[Subscheme.ND] > counts[Subscheme.EA_PLUS] + counts[Subscheme.EA_MINUS]


def test_select_subscheme_agrees_with_the_solver(rng):
    targets = cartanq.weyl_coordinates(np.array([random_unitary(4, rng) for _ in range(150)]))
    for name in ["XY", "XX", "generic+", "generic-", "XXZ"]:
        coefficients = COUPLINGS[name]
        labels = cartanq.pulse.select_subscheme(targets, coefficients)
        assert labels.shape == (150,)
        for coordinates, label in zip(targets, labels):
            assert cartanq.pulse.solve_pulse(coordinates, coefficients).subscheme == label
        for coordinates in weyl_lattice(3):
            pulse = solve_or_none(coordinates, coefficients)
            if pulse is not None:
                assert cartanq.pulse.select_subscheme(coordinates, coefficients) is pulse.subscheme
    # Batches keep their shape; a single coordinate gives the enum.
    assert cartanq.pulse.select_subscheme(targets.reshape(10, 15, 3), (0.5, 0.5, 0.0)).shape == (10, 15)
    assert cartanq.pulse.select_subscheme(gates_ref.WEYL_COORDINATES["CNOT"], (0.5, 0.5, 0.0)) is Subscheme.ND
    # Under XX coupling ND only covers the CNOT family (y = z = 0).
    assert cartanq.pulse.select_subscheme((0.5, 0.2, 0.1), (1.0, 0.0, 0.0)) is Subscheme.EA_MINUS
    assert cartanq.pulse.select_subscheme((0.5, 0.2, -0.1), (1.0, 0.0, 0.0)) is Subscheme.EA_PLUS


def test_ea_plus_and_ea_minus_are_mirror_images(rng):
    """Flipping the signs of c and z exchanges EA+ and EA- (Corollary 4)."""
    for _ in range(40):
        x, y, z = cartanq.weyl_coordinates(random_unitary(4, rng))
        if x > PI / 4 - 1e-3:
            continue
        coefficients = (1.0, 0.7, 0.3)
        pulse = cartanq.pulse.solve_pulse((x, y, z), coefficients)
        mirror = cartanq.pulse.solve_pulse((x, y, -z), (1.0, 0.7, -0.3))
        assert mirror.tau == pytest.approx(pulse.tau)
        assert mirror.omega1 == pytest.approx(pulse.omega2, abs=1e-8)
        assert mirror.omega2 == pytest.approx(pulse.omega1, abs=1e-8)
        assert mirror.delta == pytest.approx(-pulse.delta, abs=1e-8)
        if pulse.subscheme is not Subscheme.ND:
            assert mirror.subscheme is not pulse.subscheme


def test_non_canonical_coordinates_are_mapped_into_the_chamber():
    pulse = cartanq.pulse.solve_pulse((0.2, -0.5, 2.0), (1.0, 0.6, 0.25))
    expected = cartanq.canonicalize_coordinates((0.2, -0.5, 2.0))
    assert np.allclose(pulse.coordinates, expected)
    assert pulse.coordinate_error() < 1e-11


def test_working_coordinates_use_the_faster_representative():
    """Lines 5-11: (π/2 - x, y, -z) is locally equivalent and sometimes reached first."""
    coefficients = (1.0, 1.0, 0.8)
    x, y, z = 0.7, 0.6, -0.5
    pulse = cartanq.pulse.solve_pulse((x, y, z), coefficients)
    assert pulse.coordinates == pytest.approx((x, y, z))
    assert pulse.working_coordinates == pytest.approx((PI / 2 - x, y, -z))
    direct = max(x / 1.0, (x + y - z) / 1.2, (x + y + z) / 2.8)
    assert pulse.tau == pytest.approx(PI / 2 - x)
    assert pulse.tau < direct
    assert pulse.coordinate_error() < 1e-11
    # With c = 0 the direct representative is never slower.
    assert cartanq.pulse.solve_pulse((x, y, z), (0.5, 0.5, 0.0)).working_coordinates == pytest.approx((x, y, z))


def test_minimal_penalty_root_is_selected():
    """The solver must return the root of smallest |Omega| + |delta| (Section 4.2)."""
    pulse = cartanq.pulse.solve_pulse(gates_ref.WEYL_COORDINATES["SWAP"], (1.0, 0.0, 0.0), polish=False)
    ea = pulse.ea
    # Brute force: scan a fine grid for points that solve the equation.
    alpha, beta = np.meshgrid(np.linspace(0, 1, 801), np.linspace(0, 4, 1601), indexing="ij")
    with np.errstate(all="ignore"):  # the formula has a pole outside of its domain
        residual = np.abs(cartanq.pulse.ea_lhs(alpha, beta, ea.eta, ea.t) - ea.target)
    residual[(alpha + beta < ea.eta) | ~np.isfinite(residual)] = np.inf
    roots = residual < 2e-3
    drive, detuning = _ea_amplitudes(alpha[roots], beta[roots], ea.eta)
    best = _ea_amplitudes(ea.alpha, ea.beta, ea.eta)
    assert roots.any()
    assert sum(best) <= (drive + detuning).min() + 2e-2


# ---------------------------------------------------------------------------
# Numerical corner cases
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["XY", "XX", "generic+", "generic-", "near-isotropic"])
@pytest.mark.parametrize("s", [1.0, 0.7, 0.5, 0.25])
def test_swap_family_is_solved_to_full_precision(name, s):
    """Powers of SWAP have a degenerate spectrum: the EA equation alone gives ~1e-8."""
    coordinates = (s * PI / 4,) * 3
    polished = cartanq.pulse.solve_pulse(coordinates, COUPLINGS[name])
    assert polished.coordinate_error() < 1e-12
    rough = cartanq.pulse.solve_pulse(coordinates, COUPLINGS[name], polish=False)
    assert rough.coordinate_error() < 1e-6
    assert polished.tau == rough.tau


@pytest.mark.parametrize("name", ["XY", "XX", "generic+", "generic-", "near-isotropic"])
@pytest.mark.parametrize("eps", [1e-2, 1e-4, 1e-6, 1e-8, 1e-11, 1e-14])
def test_near_identity_targets(name, eps):
    """Short gates need drives ~ 1/tau but a bounded drive angle."""
    for direction in [(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0.5, -1 / 3), (1, 1, -1), (1, 0.9, 0.2)]:
        coordinates = tuple(eps * d for d in direction)
        pulse = cartanq.pulse.solve_pulse(coordinates, COUPLINGS[name])
        # Below ~1e-9 the EA faces collapse to a point and the undriven pulse is returned.
        assert pulse.coordinate_error() < 1e-10
        assert drive_angle(pulse) < 6.0


def test_wall_singularity_raises_and_is_approached_with_growing_drive():
    """For a != b the wall x = y of an EA region needs an infinitely strong drive."""
    coefficients = (1.0, 0.5, 0.5)
    with pytest.raises(cartanq.pulse.SingularTargetError):
        cartanq.pulse.solve_pulse((PI / 16, PI / 16, 0.0), coefficients)
    angles = []
    for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
        pulse = cartanq.pulse.solve_pulse((PI / 8 + eps, PI / 8 - eps, 0.0), coefficients)
        assert pulse.coordinate_error() < 1e-11
        angles.append(drive_angle(pulse))
    assert angles == sorted(angles)
    assert angles[-1] > 5 * angles[0]
    # The same wall is regular when a = b ...
    assert drive_angle(cartanq.pulse.solve_pulse((PI / 8, PI / 8, PI / 16), (0.5, 0.5, 0.0))) < 6.0
    # ... and the bound on the drive angle is what turns "large" into an error.
    near_wall = (PI / 8 + 1e-4, PI / 8 - 1e-4, 0.0)
    with pytest.raises(cartanq.pulse.SingularTargetError):
        cartanq.pulse.solve_pulse(near_wall, coefficients, max_drive_angle=10.0)


def test_nearly_degenerate_durations_fall_back_to_nd():
    # On the ND/EA boundary of XY coupling: y + z = x exactly, up to rounding.
    x = 0.4
    for wiggle in [0.0, 1e-15, -1e-15]:
        pulse = cartanq.pulse.solve_pulse((x, 0.25, 0.15 + wiggle), (0.5, 0.5, 0.0))
        assert pulse.subscheme is Subscheme.ND
        assert pulse.coordinate_error() < 1e-12


def test_pulse_parameters_expose_consistent_hamiltonians():
    pulse = cartanq.pulse.solve_pulse((0.5, 0.4, 0.2), (1.0, 0.6, 0.25))
    h1, h2 = pulse.drive_hamiltonians()
    assert np.allclose(h1, (pulse.omega1 + pulse.omega2) * X + pulse.delta * Z)
    assert np.allclose(h2, (pulse.omega1 - pulse.omega2) * X + pulse.delta * Z)
    total = cartanq.canonical_hamiltonian(1.0, 0.6, 0.25) + np.kron(h1, I2) + np.kron(I2, h2)
    assert np.allclose(pulse.hamiltonian(), total)
    assert np.allclose(pulse.unitary(), cartanq.utils.evolution_operator(total, pulse.tau))
    a1, a2 = pulse.rabi_amplitudes
    assert -a1 / 2 == pytest.approx(pulse.omega1 + pulse.omega2)
    assert -a2 / 2 == pytest.approx(pulse.omega1 - pulse.omega2)
    assert str(pulse.subscheme) in {"ND", "EA+", "EA-"}
