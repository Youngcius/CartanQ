"""Synthesis of two-qubit unitaries with at most three √iSWAP (SQiSW) gates.

Algorithm 1 of "Quantum Instruction Set Design for Performance", https://arxiv.org/abs/2105.06074.
A gate with Weyl coordinates ``(x, y, z)`` needs two √iSWAP gates if ``x >= y + |z|`` and three
otherwise; local gates need none and gates equivalent to √iSWAP need one.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXGate, RZGate

from ...basics.gates import SQiSWGate
from ...utils.linalg import canonical_unitary
from ...utils.weyl import canonical_decompose
from ._layers import Layer, dress, layered_circuit, merge_local

__all__ = ["two_qubit_unitary_to_sqisw_circuit"]

_EIGHTH_PI = np.pi / 8


def _interleaver(x: float, y: float, z: float) -> Layer:
    """Single-qubit gates between two √iSWAP gates that give the coordinates ``(x, y, z)``.

    The paper has ``cos α, cos β = C ± 2√c`` with ``C = cos 2x - cos 2y + cos 2z`` and
    ``c = p q`` for the ``p`` and ``q`` below. Taking arccos of that loses half of the digits
    whenever α or β is close to 0 or π (for instance on the whole plane z = 0). Here the half
    angles come from sums of non-negative terms::

        sin²(α/2) = (√p - √q)²/2 + 2 cos²y sin²z,   cos²(α/2) = (√p + √q)²/2 + 2 sin²y cos²z + cos 2x,

    and the same for β with the signs of √q exchanged.
    """
    s = abs(z)
    p = max(0.0, np.sin(x + y - s) * np.sin(x - y + s))
    q = max(0.0, np.sin(x + y + s) * np.sin(x - y - s))
    total = np.sqrt(p) + np.sqrt(q)
    difference = np.sin(2 * y) * np.sin(2 * s) / total if total > 0 else 0.0  # √p - √q
    cos_2x = max(0.0, np.cos(2 * x))
    sin_term = 2 * (np.cos(y) * np.sin(s)) ** 2
    cos_term = 2 * (np.sin(y) * np.cos(s)) ** 2 + cos_2x
    alpha = 2 * np.arctan2(
        np.sqrt(difference**2 / 2 + sin_term), np.sqrt(total**2 / 2 + cos_term)
    )
    beta = 2 * np.arctan2(
        np.sqrt(total**2 / 2 + sin_term), np.sqrt(difference**2 / 2 + cos_term)
    )
    gamma = np.arctan2(
        np.sqrt(cos_2x * max(0.0, np.cos(2 * y)) * max(0.0, np.cos(2 * s))),
        (-1 if z > 0 else 1) * 2 * np.cos(x) * np.sin(y) * np.cos(s),
    )
    rz = RZGate(-gamma).to_matrix()
    return rz @ RXGate(-alpha).to_matrix() @ rz, RXGate(-beta).to_matrix()


def _sqisw_layers(unitary: np.ndarray, atol: float) -> list[Layer]:
    target = canonical_decompose(unitary)
    x, y, z = target.coordinates
    if x <= atol:
        return [merge_local(target)]
    if max(abs(x - _EIGHTH_PI), abs(y - _EIGHTH_PI), abs(z)) <= atol:
        return dress(target, SQiSWGate(), [])
    if x >= y + abs(z) - atol:
        return dress(target, SQiSWGate(), [_interleaver(x, y, z)])

    # Split off one √iSWAP such that the rest satisfies x >= y + |z|.
    if y > _EIGHTH_PI:
        first = np.array([0.0, _EIGHTH_PI, np.copysign(_EIGHTH_PI, z)])
    else:
        first = np.array([-_EIGHTH_PI, _EIGHTH_PI, 0.0])
    head = _sqisw_layers(canonical_unitary(*first), atol)
    tail = _sqisw_layers(canonical_unitary(*(target.coordinates - first)), atol)
    layers = [
        *head[:-1],
        (tail[0][0] @ head[-1][0], tail[0][1] @ head[-1][1]),
        *tail[1:],
    ]
    layers[0] = (layers[0][0] @ target.b1, layers[0][1] @ target.b2)
    layers[-1] = (target.a1 @ layers[-1][0], target.a2 @ layers[-1][1])
    return layers


def two_qubit_unitary_to_sqisw_circuit(unitary: np.ndarray, atol: float = 1e-12) -> QuantumCircuit:
    """Synthesize a two-qubit unitary into √iSWAP and ``u`` gates, with as few √iSWAP as possible.

    Parameters
    ----------
    unitary:
        A 4x4 unitary matrix whose first tensor factor is qubit 0 of the circuit, so that
        ``Operator(circuit.reverse_bits())`` is ``unitary``, global phase included.
    atol:
        Tolerance on the Weyl coordinates (in radians) when counting the gates needed.
    """
    layers = _sqisw_layers(unitary, atol)
    return layered_circuit(unitary, layers, [(SQiSWGate(), (0, 1))] * (len(layers) - 1))
