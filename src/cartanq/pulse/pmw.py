"""Single-qubit gates as microwave pulses with a phase (PMW, arXiv:2105.02398).

A resonant microwave pulse rotates a qubit about an axis in the equator of the Bloch sphere. The
area of the pulse is the angle of the rotation, its phase ``φ`` the direction ``cos φ X + sin φ Y``
of the axis: Qiskit's ``RGate(angle, φ)``. Only pulses with the angles π/2 and π have to be
calibrated, and three of them, π/2, π and π/2, make every single-qubit gate.

No rotation about Z is left over, unlike with the sequence Z·X90·Z·X90·Z of virtual Z gates, whose
Z rotations are changes of the frame for the pulses that follow. A two-qubit gate has to let such
a change pass, which CZ and iSWAP do and the evolution of an AshN pulse in general does not.

Where a rotation may be left over, about Z at the end of a circuit or about the axis that the next
two-qubit gate lets pass, two π/2 pulses are enough for every gate
(:class:`~cartanq.transforms.lowering.PMWLowering`).
"""

from __future__ import annotations

import cmath
import math

import numpy as np
from scipy.optimize import brentq

from ..utils.linalg import I2, _stable_angle, to_su2, u_angles

__all__ = ["pmw_pulses"]

_HALF_PI = math.pi / 2
_ATOL = 1e-10  # on the angles of a gate, for the gates that need fewer than three pulses


def _is_zero(angle: float) -> bool:
    """Whether an angle is a multiple of 2π."""
    return abs(math.remainder(angle, 2 * math.pi)) < _ATOL


def _rotation(angle: float, phase: float) -> np.ndarray:
    """The matrix of ``RGate(angle, phase)``."""
    cos, sin = math.cos(angle / 2), math.sin(angle / 2)
    return np.array([[cos, -1j * cmath.exp(-1j * phase) * sin], [-1j * cmath.exp(1j * phase) * sin, cos]])


def pmw_pulses(unitary: np.ndarray, pi_pulse: bool = True) -> tuple[list[tuple[float, float]], float]:
    """Microwave pulses that make a single-qubit gate.

    Returns the pulses as ``(angle, phase)`` in the order in which they are played, and the angle
    ``γ`` of the global phase: ``unitary = e^{iγ} R(angle_n, phase_n) ··· R(angle_1, phase_1)``
    with Qiskit's ``RGate`` as ``R``. The angles are π/2 and π.

    A gate needs three pulses, π/2, π and π/2 (PMW-3 of arXiv:2105.02398), and fewer if it allows:
    none for the identity, one for a quarter or half turn about an axis of the equator, and two
    for a rotation about Z, for a gate that takes the poles to the equator, and for a gate
    ``U(θ, φ, λ)`` with ``θ = ±(φ + λ)``.

    Parameters
    ----------
    unitary:
        A 2x2 unitary.
    pi_pulse:
        Whether π pulses are available. If not, two π/2 pulses with the same phase stand for each,
        so that a gate needs up to four pulses (PMW-4).
    """
    unitary = np.asarray(unitary, dtype=complex)
    theta, phi, lam, _ = u_angles(unitary)
    if theta < _ATOL:  # a rotation about Z by φ + λ
        pulses = [] if _is_zero(phi + lam) else [(math.pi, 0.0), (math.pi, (phi + lam) / 2)]
    elif math.pi - theta < _ATOL:  # a half turn about an axis of the equator
        pulses = [(math.pi, (phi - lam + math.pi) / 2)]
    elif abs(theta - _HALF_PI) < _ATOL and _is_zero(phi + lam):  # a quarter turn about such an axis
        pulses = [(_HALF_PI, phi + _HALF_PI)]
    elif _is_zero(theta - phi - lam):
        pulses = [(_HALF_PI, -lam - math.pi), (_HALF_PI, phi)]
    elif _is_zero(theta + phi + lam):
        pulses = [(_HALF_PI, -lam), (_HALF_PI, phi + math.pi)]
    elif abs(theta - _HALF_PI) < _ATOL:
        pulses = [(_HALF_PI, -lam - _HALF_PI), (math.pi, (phi - lam - math.pi) / 2)]
    else:
        pulses = [(_HALF_PI, -lam), (math.pi, (phi - lam - theta) / 2), (_HALF_PI, phi)]

    # The phase of a π pulse counts modulo π, that of a π/2 pulse modulo 2π.
    pulses = [
        (angle, _stable_angle(2 * phase) / 2 if angle > 2 else _stable_angle(phase))
        for angle, phase in pulses
    ]
    if not pi_pulse:
        pulses = [
            pulse
            for angle, phase in pulses
            for pulse in ([(_HALF_PI, phase)] * 2 if angle > 2 else [(angle, phase)])
        ]
    product = I2
    for angle, phase in pulses:
        product = _rotation(angle, phase) @ product
    return pulses, cmath.phase(np.vdot(product, unitary))


def _about(generator: np.ndarray, angle: float) -> np.ndarray:
    """The rotation ``exp(-i angle N / 2)`` for a Hermitian ``generator`` N with N² = 1."""
    return math.cos(angle / 2) * I2 - 1j * math.sin(angle / 2) * generator


def _pulses_up_to_rotation(
    unitary: np.ndarray, generator: np.ndarray, pi_pulse: bool = True
) -> list[tuple[float, list[tuple[float, float]], float]]:
    """Ways to make a single-qubit gate by pulses and a rotation about a given axis after them.

    Returns ``(t, pulses, γ)`` with ``unitary = e^{iγ} exp(i t N / 2) R(pulses)`` for the Hermitian
    ``generator`` N with N² = 1 and the pulses of :func:`pmw_pulses`: first ``t = 0``, then the
    ``t`` that leave a rotation about an axis of the equator to the pulses, and then two that leave
    a gate of two π/2 pulses. The last two exist for every gate and every axis, apart from gates
    that need one pulse or none with one of the ``t`` before.
    """
    unitary = np.asarray(unitary, dtype=complex)
    special = to_su2(unitary)
    # α(τ), the upper left entry of exp(-iτN) U for det U = 1, is cos τ · first + sin τ · second.
    first, second = special[0, 0], (-1j * generator @ special)[0, 0]

    def alpha(tau: float) -> complex:
        return math.cos(tau) * first + math.sin(tau) * second

    def excess(tau: float) -> float:  # zero for the gates of two π/2 pulses: Re α = |α|²
        value = alpha(tau)
        return value.real - abs(value) ** 2

    # α is real for a rotation about an axis of the equator: at two τ, of which one has Re α ≥ 0.
    flat = math.atan2(-first.imag, second.imag)
    if alpha(flat).real < 0:
        flat += math.pi
    angles = [0.0, 2 * flat]
    if abs(first.imag) < 1e-12 and abs(second.imag) < 1e-12:
        # α is real for all τ, as for a rotation about N itself if N is in the equator: the τ of
        # the largest α, which is the identity if that is 1, and those of a π/2 pulse.
        largest, most = math.hypot(first.real, second.real), math.atan2(second.real, first.real)
        angles.append(2 * most)
        if largest * math.sqrt(2) > 1:
            quarter = math.acos(1 / (largest * math.sqrt(2)))
            angles += [2 * (most + quarter), 2 * (most - quarter)]
    # There the excess is Re α (1 - Re α) ≥ 0, and it is ≤ 0 where Re α is least: a zero on either
    # side.
    least = math.atan2(second.real, first.real) + math.pi
    least = flat + (least - flat) % (2 * math.pi)
    for start, stop in ((flat, least), (least - 2 * math.pi, flat)):
        if excess(start) * excess(stop) < 0:
            angles.append(2 * brentq(excess, start, stop, xtol=1e-15))

    found = []
    for angle in angles:
        angle = _stable_angle(angle)
        pulses, phase = pmw_pulses(_about(generator, angle) @ unitary, pi_pulse)
        found.append((angle, pulses, phase))
    return found
