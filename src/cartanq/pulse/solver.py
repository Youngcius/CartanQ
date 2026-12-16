"""Pulse-parameter solvers of the AshN scheme in the canonical frame.

This module covers lines 3-32 of Algorithm 1 in arXiv:2511.06746. Given the
Weyl coordinate ``(x, y, z)`` of a target gate and canonical coupling
coefficients ``a >= b >= |c|``, it finds the shortest duration ``tau`` and the
drive parameters ``(Omega1, Omega2, delta)`` such that::

    exp(-i tau (a XX + b YY + c ZZ
                + Omega1 (XI + IX) + Omega2 (XI - IX) + delta (ZI + IZ)))

is locally equivalent to ``Can(x, y, z)``. Three subschemes partition the Weyl
chamber, depending on which bound on the duration is the binding one:

``ND``  (no detuning)
    ``delta = 0``; the Hamiltonian is block diagonal and solved in closed form.
``EA+`` (equal amplitude, opposite signs)
    ``Omega1 = 0``; solved numerically.
``EA-`` (equal amplitude, same sign)
    ``Omega2 = 0``; solved numerically.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.optimize import brentq, minimize

from ..utils.hamiltonian import canonical_hamiltonian
from ..utils.linalg import I2, X, Z, evolution_operator
from ..utils.weyl import canonicalize_coordinates, weyl_coordinates

__all__ = [
    "DEFAULT_MAX_DRIVE_ANGLE",
    "EASolution",
    "PulseParameters",
    "SingularTargetError",
    "Subscheme",
    "ea_lhs",
    "ea_rhs",
    "gate_duration",
    "select_subscheme",
    "solve_pulse",
]

_HALF_PI = np.pi / 2
_XI, _IX = np.kron(X, I2), np.kron(I2, X)
_ZI_PLUS_IZ = np.kron(Z, I2) + np.kron(I2, Z)

# Relative tolerance used when comparing candidate durations.
_TIME_RTOL = 1e-12
# Coordinate error above which the numerical EA solution gets polished.
_POLISH_TOL = 1e-12
# Rescaled duration below which an EA face is treated as a single point.
_EA_MIN_T = 1e-9
# Residual of the EA equation, relative to its natural scale min(1, t), below
# which a Newton iterate counts as a root.
_ROOT_TOL = 1e-12

#: Default bound on the drive angle ``(|Omega| + |delta|) * tau`` of EA pulses.
DEFAULT_MAX_DRIVE_ANGLE = 32 * np.pi


class SingularTargetError(RuntimeError):
    """No time-optimal pulse within the allowed drive strength was found.

    For some targets the EA equation has no root at any finite drive: its
    residual decays as the drive grows without ever vanishing. This has only
    been observed for couplings with ``a != b``, and only for targets on the
    wall ``x = y`` of the Weyl chamber, where the exceptional targets form a
    thin subset (most of the wall is regular). Targets next to an exceptional
    one are solvable, with a drive angle that diverges on approach, like
    ``(x - y) ** -0.5`` in the cases examined.

    The error is raised when no root with drive angle
    ``(|Omega| + |delta|) * tau <= max_drive_angle`` exists. Ways out are gate
    mirroring (``mirror=True`` or ``"auto"`` in :meth:`cartanq.AshN.implement`),
    which moves the target elsewhere, or a larger ``max_drive_angle`` if the
    target is merely close to an exceptional one.
    """


class Subscheme(str, Enum):
    """The three control modes of the AshN scheme."""

    ND = "ND"
    EA_PLUS = "EA+"
    EA_MINUS = "EA-"

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class EASolution:
    """Diagnostics of the numerical solve behind an EA+/EA- pulse.

    ``(alpha, beta)`` solve ``ea_lhs(alpha, beta, eta, t) = target`` (lines 17-18
    and 22/28 of Algorithm 1) for the rescaled problem with ``eta`` and ``t``.
    """

    alpha: float
    beta: float
    eta: float
    t: float
    target: complex


@dataclass(frozen=True)
class PulseParameters:
    """Control parameters of an AshN pulse in the canonical frame.

    Attributes
    ----------
    tau:
        Interaction time, equal to the time-optimal lower bound.
    omega1, omega2, delta:
        Drive parameters: the local Hamiltonians are
        ``(omega1 + omega2) X + delta Z`` on qubit 1 and
        ``(omega1 - omega2) X + delta Z`` on qubit 2.
    subscheme:
        Which of ND / EA+ / EA- is used.
    coordinates:
        Weyl coordinate of the target gate.
    working_coordinates:
        The locally equivalent representative the pulse is steered to: either
        ``(x, y, z)`` itself or ``(π/2 - x, y, -z)``, whichever is reached first.
    coefficients:
        Canonical coupling coefficients ``(a, b, c)``.
    ea:
        Details of the numerical solve for EA subschemes, ``None`` for ND.
    """

    tau: float
    omega1: float
    omega2: float
    delta: float
    subscheme: Subscheme
    coordinates: tuple[float, float, float]
    working_coordinates: tuple[float, float, float]
    coefficients: tuple[float, float, float]
    ea: EASolution | None = None

    @property
    def rabi_amplitudes(self) -> tuple[float, float]:
        """Rabi amplitudes ``(A1, A2)`` with drives ``-A_i/2 X_i`` (Eq. 2 of the paper)."""
        return (-2 * (self.omega1 + self.omega2) + 0.0, -2 * (self.omega1 - self.omega2) + 0.0)

    def drive_hamiltonians(self) -> tuple[np.ndarray, np.ndarray]:
        """Single-qubit drive Hamiltonians ``(H1'', H2'')`` of line 33."""
        return (
            (self.omega1 + self.omega2) * X + self.delta * Z,
            (self.omega1 - self.omega2) * X + self.delta * Z,
        )

    def hamiltonian(self) -> np.ndarray:
        """Total Hamiltonian in the canonical frame: coupling plus both drives."""
        return _driven_hamiltonian(
            *self.coefficients, self.omega1, self.omega2, self.delta
        )

    def unitary(self) -> np.ndarray:
        """The gate generated by the pulse, ``exp(-i tau H)``."""
        return evolution_operator(self.hamiltonian(), self.tau)

    def coordinate_error(self) -> float:
        """Largest deviation of the realized Weyl coordinate from the target."""
        return _weyl_distance(self.unitary(), self.coordinates)


# ---------------------------------------------------------------------------
# Durations and subscheme selection
# ---------------------------------------------------------------------------


def _check_coefficients(coefficients) -> tuple[float, float, float]:
    a, b, c = (float(v) for v in coefficients)
    tol = 1e-9 * max(abs(a), 1e-300)
    if not a > 0:
        raise ValueError("the coupling must be non-zero (a > 0)")
    if not (a + tol >= b and b + tol >= abs(c)):
        raise ValueError(
            "coupling coefficients must satisfy a >= b >= |c|; "
            "use cartanq.normal_form to canonicalize a Hamiltonian first"
        )
    return a, b, c


def _frontier_times(x, y, z, a, b, c):
    """Times at which the ND, EA+ and EA- frontiers hit ``(x, y, z)`` (line 3)."""
    return x / a, (x + y - z) / (a + b - c), (x + y + z) / (a + b + c)


def gate_duration(coordinates, coefficients) -> np.ndarray | float:
    """Time-optimal duration of gates with the given Weyl coordinates.

    ``coordinates`` has shape ``(..., 3)`` and must lie in the Weyl chamber;
    the result has shape ``(...)``. This evaluates lines 3-7 of Algorithm 1.
    """
    a, b, c = _check_coefficients(coefficients)
    v = np.asarray(coordinates, dtype=float)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    tau1 = np.maximum.reduce(_frontier_times(x, y, z, a, b, c))
    tau2 = np.maximum.reduce(_frontier_times(_HALF_PI - x, y, -z, a, b, c))
    tau = np.minimum(tau1, tau2)
    return float(tau) if tau.ndim == 0 else tau


def select_subscheme(coordinates, coefficients):
    """Subscheme that realizes gates with the given Weyl coordinates.

    ``coordinates`` has shape ``(..., 3)`` and must lie in the Weyl chamber.
    A single coordinate gives a :class:`Subscheme`; a batch gives an array of
    its values (``"ND"``, ``"EA+"``, ``"EA-"``) of shape ``(...)``. This is the
    case distinction of lines 3-12 and 16 of Algorithm 1, the one
    :func:`solve_pulse` makes.
    """
    a, b, c = _check_coefficients(coefficients)
    v = np.asarray(coordinates, dtype=float)
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    times = np.stack(_frontier_times(x, y, z, a, b, c))
    mirrored = np.stack(_frontier_times(_HALF_PI - x, y, -z, a, b, c))
    use_mirrored = mirrored.max(axis=0) < times.max(axis=0) * (1 - _TIME_RTOL)
    tau0, tau_plus, tau_minus = np.where(use_mirrored, mirrored, times)
    tau = np.maximum(tau0, np.maximum(tau_plus, tau_minus))
    labels = np.where(
        tau0 >= tau * (1 - _TIME_RTOL),
        Subscheme.ND.value,
        np.where(tau_plus >= tau_minus, Subscheme.EA_PLUS.value, Subscheme.EA_MINUS.value),
    )
    return Subscheme(str(labels)) if labels.ndim == 0 else labels


# ---------------------------------------------------------------------------
# ND subscheme (closed form)
# ---------------------------------------------------------------------------


def _nd_rate(angle: float, k: float, tau: float) -> float:
    """Smallest ``S >= k`` with ``k sin(S tau) / S = sin(angle)`` (lines 13-14).

    ``k`` is ``b - c`` or ``b + c`` and ``0 <= angle <= k tau`` inside the ND
    region. ``S = k`` means that no drive is needed.
    """
    u0 = k * tau
    target = np.sin(angle)
    if u0 < 1e-13 or target >= np.sin(u0) - 1e-15:
        return k
    ratio = target / u0  # value of sinc(S tau), in [0, sinc(u0))
    if ratio < 1e-15:
        return np.pi / tau

    def gap(u):
        return np.sin(u) - ratio * u

    u = brentq(gap, u0, np.pi, xtol=1e-16, rtol=4 * np.finfo(float).eps)
    slope = np.cos(u) - ratio
    if slope != 0:
        u -= gap(u) / slope
    return max(u / tau, k)


def _solve_nd(x, y, z, a, b, c, tau):
    s1 = _nd_rate(y - z, b - c, tau)
    s2 = _nd_rate(y + z, b + c, tau)
    omega1 = 0.5 * np.sqrt(max(s1 * s1 - (b - c) ** 2, 0.0))
    omega2 = 0.5 * np.sqrt(max(s2 * s2 - (b + c) ** 2, 0.0))
    return omega1, omega2


# ---------------------------------------------------------------------------
# EA subschemes (numerical)
# ---------------------------------------------------------------------------


def _sinc(u):
    return np.sinc(np.asarray(u) / np.pi)


def _ea_lhs_minus_one(alpha, beta, eta: float, t: float):
    """``ea_lhs - 1`` evaluated without cancellation.

    For short gates both sides of the EA equation are ``1 + O(t)``; working
    with the differences from one keeps their relative accuracy.
    """
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)
    d12 = 2 * alpha + beta - eta
    d23 = 1 - alpha + beta
    d13 = 1 + alpha + 2 * beta - eta
    n1 = (1 + alpha - eta) * eta - beta * (1 - alpha - eta)
    n3 = (1 - alpha) * (1 + alpha + beta) - (1 - alpha + beta) * eta
    u12, u23 = d12 * t, d23 * t
    inner = n1 * np.exp(1j * u12) * _sinc(u12) - n3 * np.exp(-1j * u23) * _sinc(u23)
    phase = np.expm1(-1j * (2 * alpha - eta) * t)
    return phase + (1 + phase) * (2j * t * inner / d13)


def ea_lhs(alpha, beta, eta: float, t: float):
    """Left-hand side of the EA equation (line 17 of Algorithm 1).

    For the rescaled Hamiltonian ``XX + (1 - eta) YY + W (XI + IX) + D (ZI + IZ)``
    with ``W = sqrt((1 - alpha) beta (1 - eta + alpha + beta))`` and
    ``D = sqrt(alpha (1 + beta) (alpha + beta - eta))``, the three eigenvalues
    on the triplet subspace are ``eta - 2 (alpha + beta)``, ``2 alpha - eta``
    and ``2 - eta + 2 beta``. This function returns the trace of
    ``exp(-i t H) · YY`` over that subspace as a function of ``(alpha, beta)``.

    The paper writes it as a sum of three exponentials whose weights have
    removable singularities at ``(alpha, beta) = (1, 0)`` and ``(0, eta)``.
    Because the weights add up to one, the same quantity can be written with
    sinc functions, which is the numerically stable form used here.
    """
    return 1 + _ea_lhs_minus_one(alpha, beta, eta, t)


def _ea_rhs_minus_one(x: float, y: float, z: float) -> complex:
    return (
        np.expm1(1j * (x - y - z)) - np.expm1(1j * (y - x - z)) + np.expm1(1j * (z - x - y))
    )


def ea_rhs(x: float, y: float, z: float) -> complex:
    """Right-hand side of the EA equation (line 18 of Algorithm 1).

    It equals ``exp(i (x - y - z)) - exp(i (y - x - z)) + exp(i (z - x - y))``.
    """
    return 1 + _ea_rhs_minus_one(x, y, z)


def _ea_amplitudes(alpha, beta, eta):
    """Rescaled drive amplitude and detuning for a point of the (alpha, beta) plane."""
    drive = np.sqrt(np.maximum((1 - alpha) * beta * (1 - eta + alpha + beta), 0.0))
    detuning = np.sqrt(np.maximum(alpha * (1 + beta) * (alpha + beta - eta), 0.0))
    return drive, detuning


def _beta_grid(lo: float, hi: float, t: float) -> np.ndarray:
    """Grid on ``[lo, hi]``: geometric where beta is small, phase-resolving beyond."""
    cap = np.pi / (32 * t)  # resolve the exp(2 i beta t) oscillation
    ratio = 1.03
    points = [lo]
    while points[-1] < hi:
        current = points[-1]
        points.append(current + min((ratio - 1) * (1 + abs(current)), cap))
    return np.array(points)


def _newton(points: np.ndarray, eta: float, t: float, target: complex, iterations: int = 100):
    """Vectorized damped Newton iteration on the EA equation from many seeds.

    ``target`` is the right-hand side minus one. Returns the best iterate of
    every seed and its residual. A seed is dropped from the active set once it
    has converged or stopped improving, so that regular roots cost a handful
    of iterations while double roots, which converge only linearly, may use
    many more.
    """
    ha = 1e-5
    converged = 4e-15 * min(1.0, t)
    best = points.copy()
    best_res = np.full(len(points), np.inf)
    stall = np.zeros(len(points), dtype=int)
    p = points.copy()
    with np.errstate(all="ignore"):
        for _ in range(iterations):
            active = np.nonzero((best_res >= converged) & (stall < 8))[0]
            if len(active) == 0:
                break
            al, be = p[active, 0], p[active, 1]
            f = _ea_lhs_minus_one(al, be, eta, t) - target
            res = np.abs(f)
            res[~np.isfinite(res)] = np.inf
            improved = res < best_res[active]
            best[active[improved]] = p[active[improved]]
            best_res[active[improved]] = res[improved]
            stall[active] = np.where(improved, 0, stall[active] + 1)
            # Central differences; the step in beta is relative because for
            # short gates the roots sit at beta ~ 1 / t >> 1.
            hb = 1e-4 * (1 + np.abs(be))
            fa = (
                _ea_lhs_minus_one(al + ha, be, eta, t) - _ea_lhs_minus_one(al - ha, be, eta, t)
            ) / (2 * ha)
            fb = (
                _ea_lhs_minus_one(al, be + hb, eta, t) - _ea_lhs_minus_one(al, be - hb, eta, t)
            ) / (2 * hb)
            det = fa.real * fb.imag - fa.imag * fb.real
            da = (-f.real * fb.imag + f.imag * fb.real) / det
            db = (-fa.real * f.imag + fa.imag * f.real) / det
            # Trust region: at most a few grid cells per step.
            scale = np.maximum(np.abs(da) / 0.1, np.abs(db) / (0.1 * (1 + np.abs(be))))
            scale = np.maximum(scale, 1.0)
            da, db = da / scale, db / scale
            ok = np.isfinite(da) & np.isfinite(db)
            p[active[ok], 0] += da[ok]
            p[active[ok], 1] += db[ok]
            stall[active[~ok]] = 8
    return best, best_res


def _ea_candidates(target: complex, eta: float, t: float, lo: float, hi: float):
    """Roots of the EA equation with ``beta`` in ``[lo, hi]`` and their penalties.

    ``target`` is the right-hand side minus one.
    """
    n_alpha = 65
    pad = 1.0 / (n_alpha - 1)
    alphas = np.linspace(-pad, 1 + pad, n_alpha + 2)
    betas = _beta_grid(lo - 0.02, hi, t)
    grid_a, grid_b = np.meshgrid(alphas, betas, indexing="ij")
    with np.errstate(all="ignore"):
        f = _ea_lhs_minus_one(grid_a, grid_b, eta, t) - target
    mag = np.abs(f) / min(1.0, t)
    mag[~np.isfinite(mag)] = np.inf

    # Seeds 1: cells in which both the real and the imaginary part change sign.
    def sign_change(g):
        corners = (g[:-1, :-1], g[:-1, 1:], g[1:, :-1], g[1:, 1:])
        return (np.minimum.reduce(corners) <= 0) & (np.maximum.reduce(corners) >= 0)

    with np.errstate(invalid="ignore"):
        cells = sign_change(f.real) & sign_change(f.imag)
    ci, cj = np.nonzero(cells)
    seeds = [
        np.column_stack(
            [(alphas[ci] + alphas[ci + 1]) / 2, (betas[cj] + betas[cj + 1]) / 2]
        )
    ]
    # Seeds 2: local minima of |f|, which also catch tangential (double) roots.
    padded = np.pad(mag, 1, constant_values=np.inf)
    neighbors = [
        padded[1 + di : padded.shape[0] - 1 + di, 1 + dj : padded.shape[1] - 1 + dj]
        for di in (-1, 0, 1)
        for dj in (-1, 0, 1)
        if (di, dj) != (0, 0)
    ]
    minima = (mag <= np.minimum.reduce(neighbors)) & (mag < 0.5)
    mi, mj = np.nonzero(minima)
    seeds.append(np.column_stack([alphas[mi], betas[mj]]))
    seeds = np.concatenate(seeds)
    if len(seeds) == 0:
        return np.empty((0, 2)), np.empty(0)

    roots, residual = _newton(seeds, eta, t, target)
    # Keep converged roots inside Q_eta = {0 <= alpha <= 1, beta >= 0,
    # alpha + beta >= eta}. Iterates that merely stall at a small residual are
    # not roots: for the exceptional targets described in SingularTargetError
    # the residual decays like 1 / beta**2 without ever vanishing.
    slack = 1e-7
    al, be = roots[:, 0], roots[:, 1]
    keep = (
        (residual < _ROOT_TOL * min(1.0, t))
        & (al >= -slack)
        & (al <= 1 + slack)
        & (be >= -slack)
        & (al + be >= eta - slack)
    )
    al = np.clip(al[keep], 0.0, 1.0)
    be = np.maximum(be[keep], 0.0)
    be = np.maximum(be, eta - al)
    drive, detuning = _ea_amplitudes(al, be, eta)
    return np.column_stack([al, be]), drive + detuning


def _solve_ea(target: complex, eta: float, t: float, max_angle: float) -> tuple[float, float]:
    """Solve ``ea_lhs(alpha, beta, eta, t) = 1 + target`` (lines 22 and 28).

    Among all roots the one with the smallest "physical implementation
    penalty" ``|Omega| + |delta|`` is returned. In rescaled units the penalty
    ``P`` of a root obeys ``P >= beta - 1``, so the search window in ``beta``
    is enlarged until no root outside of it can beat the best one found, or
    until the drive angle ``P * t`` would exceed ``max_angle``.
    """
    max_penalty = max_angle / t
    limit = max_penalty + 1.0
    lo, hi = 0.0, min(2.0 + 2 * np.pi / t, limit)
    best, best_penalty = None, np.inf
    while True:
        roots, penalties = _ea_candidates(target, eta, t, lo, hi)
        if len(roots):
            k = int(np.argmin(penalties))
            if penalties[k] < best_penalty:
                best, best_penalty = roots[k], float(penalties[k])
        if best is not None and best_penalty + 1.0 <= hi:
            break
        if hi >= limit:
            break
        lo, hi = hi, min(limit, max(2 * hi, best_penalty + 1.0 if best is not None else 0.0))
    if best is None or best_penalty > max_penalty:
        raise SingularTargetError(
            "no time-optimal pulse with drive angle (|Omega| + |delta|) * tau <= "
            f"{max_angle:.4g} was found for this target; it lies on (or very close to) a "
            "target that the EA subscheme only reaches with an unbounded drive. Use gate "
            "mirroring or raise max_drive_angle."
        )
    return float(best[0]), float(best[1])


def _driven_hamiltonian(a, b, c, omega1, omega2, delta) -> np.ndarray:
    return (
        canonical_hamiltonian(a, b, c)
        + (omega1 + omega2) * _XI
        + (omega1 - omega2) * _IX
        + delta * _ZI_PLUS_IZ
    )


def _weyl_distance(unitary: np.ndarray, coordinates) -> float:
    """Distance between the Weyl coordinate of ``unitary`` and ``coordinates``.

    Both representatives that meet on the face ``x = π/4`` are compared.
    """
    v = weyl_coordinates(unitary)
    ref = np.asarray(coordinates, dtype=float)
    direct = np.abs(v - ref).max()
    mirrored = np.abs(np.array([_HALF_PI - v[0], v[1], -v[2]]) - ref).max()
    return float(min(direct, mirrored))


def _polish(coordinates, coefficients, tau, drive, detuning, opposite: bool):
    """Refine an EA solution by minimizing the realized coordinate error.

    Matching the trace (``ea_lhs = ea_rhs``) is ill-conditioned when the target
    spectrum is degenerate, e.g. for powers of SWAP: the trace is then
    stationary and only pins the parameters down to ~1e-8. The Weyl coordinate
    itself is well conditioned, so a short derivative-free descent on its error
    recovers full precision.
    """
    a, b, c = coefficients

    def error(p):
        omega1, omega2 = (0.0, p[0]) if opposite else (p[0], 0.0)
        hamiltonian = _driven_hamiltonian(a, b, c, omega1, omega2, p[1])
        return _weyl_distance(evolution_operator(hamiltonian, tau), coordinates)

    start = np.array([drive, detuning], dtype=float)
    start_error = error(start)
    if start_error <= _POLISH_TOL:
        return drive, detuning
    scale = max(abs(drive), abs(detuning), a)
    step = min(max(10 * start_error, 1e-10), 1e-3) * scale
    simplex = np.array([start, start + [step, 0.0], start + [0.0, step]])
    result = minimize(
        error,
        start,
        method="Nelder-Mead",
        options={
            "initial_simplex": simplex,
            "xatol": 1e-14 * scale,
            "fatol": 1e-15,
            "maxfev": 200,
        },
    )
    if result.fun < start_error:
        return float(result.x[0]), float(result.x[1])
    return drive, detuning


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def solve_pulse(
    coordinates,
    coefficients,
    *,
    polish: bool = True,
    max_drive_angle: float = DEFAULT_MAX_DRIVE_ANGLE,
) -> PulseParameters:
    """Time-optimal AshN pulse for a target Weyl coordinate (lines 3-32).

    Parameters
    ----------
    coordinates:
        Weyl coordinate ``(x, y, z)`` of the target; any canonical-gate
        parameters are accepted and mapped into the Weyl chamber first.
    coefficients:
        Canonical coupling coefficients ``(a, b, c)`` with ``a >= b >= |c|``.
    polish:
        Refine EA solutions whose realized coordinate error exceeds 1e-12
        (this only happens for targets with a degenerate spectrum).
    max_drive_angle:
        Upper bound on ``(|Omega| + |delta|) * tau`` for EA pulses.

    Returns
    -------
    PulseParameters

    Raises
    ------
    SingularTargetError
        If the target can only be reached with a drive beyond the bound.
    """
    a, b, c = _check_coefficients(coefficients)
    x, y, z = (float(v) for v in canonicalize_coordinates(coordinates))
    target_coordinates = (x, y, z)

    # Lines 3-11: both (x, y, z) and its mirror image (π/2 - x, y, -z) are
    # locally equivalent to the target; steer to whichever is reached first.
    times = _frontier_times(x, y, z, a, b, c)
    mirrored_times = _frontier_times(_HALF_PI - x, y, -z, a, b, c)
    if max(mirrored_times) < max(times) * (1 - _TIME_RTOL):
        x, z = _HALF_PI - x, -z
        times = mirrored_times
    tau0, tau_plus, tau_minus = times
    tau = max(times)
    working = (x, y, z)

    def result(tau, omega1, omega2, delta, subscheme, ea=None):
        return PulseParameters(
            tau=float(tau),
            omega1=float(omega1),
            omega2=float(omega2),
            delta=float(delta),
            subscheme=subscheme,
            coordinates=target_coordinates,
            working_coordinates=working,
            coefficients=(a, b, c),
            ea=ea,
        )

    if tau * a < 1e-14:  # identity class: nothing to do
        return result(0.0, 0.0, 0.0, 0.0, Subscheme.ND)

    tol = _TIME_RTOL * tau
    if tau0 >= tau - tol:
        # Lines 12-15: no detuning.
        omega1, omega2 = _solve_nd(x, y, z, a, b, c, tau0)
        return result(tau0, omega1, omega2, 0.0, Subscheme.ND)

    # Lines 16-31: equal amplitudes. EA+ is EA- for the coupling (a, b, -c),
    # the target (x, y, -z) and the opposite detuning.
    opposite = tau_plus >= tau_minus
    if opposite:
        c_eff, z_eff, subscheme = -c, -z, Subscheme.EA_PLUS
    else:
        c_eff, z_eff, subscheme = c, z, Subscheme.EA_MINUS
    scale = a - c_eff
    eta = min(max((a - b) / scale, 0.0), 1.0) if scale > 0 else 0.0
    t = scale * tau
    if t < _EA_MIN_T:
        # The EA face has a diameter of order t around the undriven point
        # (a tau, b tau, c tau). When it has collapsed to a point, because the
        # target is next to the identity or the coupling is (nearly) isotropic
        # so that the drive commutes with it, the undriven pulse is the answer.
        return result(tau, 0.0, 0.0, 0.0, subscheme)
    target = _ea_rhs_minus_one(x - c_eff * tau, y - c_eff * tau, z_eff - c_eff * tau)
    alpha, beta = _solve_ea(complex(target), eta, t, max_drive_angle)
    drive, detuning = _ea_amplitudes(alpha, beta, eta)
    drive, detuning = scale * float(drive), scale * float(detuning)
    if opposite:
        detuning = -detuning
    if polish:
        drive, detuning = _polish(target_coordinates, (a, b, c), tau, drive, detuning, opposite)
    omega1, omega2 = (0.0, drive) if opposite else (drive, 0.0)
    ea = EASolution(alpha, beta, eta, t, complex(1 + target))
    return result(tau, omega1, omega2, detuning, subscheme, ea)
