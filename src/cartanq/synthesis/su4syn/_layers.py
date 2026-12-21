"""Two-qubit circuits as alternating layers, shared by the synthesis modules.

A circuit with ``k`` two-qubit gates is ``L_k G_k ... L_1 G_1 L_0``. A layer ``L_i`` is a pair
``(u1, u2)`` of single-qubit unitaries and stands for ``u1 ⊗ u2``. The first tensor factor is
qubit 0 of the Qiskit circuit, hence ``Operator(circuit.reverse_bits())`` is the matrix.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import UGate
from qiskit.quantum_info import Operator
from qiskit.synthesis import OneQubitEulerDecomposer

from ...utils.linalg import I2, PAULIS, SWAP
from ...utils.weyl import KAKDecomposition, _decompose_near

Layer = tuple[np.ndarray, np.ndarray]
#: A two-qubit gate and the circuit qubits it acts on.
PlacedGate = tuple[Gate, tuple[int, int]]

_euler = OneQubitEulerDecomposer(basis="U")
_REFINED = 1e-14  # entrywise error at which refine() is satisfied
_LOCAL_PAULIS = np.array([np.kron(p, I2) for p in PAULIS] + [np.kron(I2, p) for p in PAULIS])


def gate_matrix(gate: Gate, qubits: tuple[int, int] = (0, 1)) -> np.ndarray:
    """Matrix of a placed gate, with qubit 0 as the first tensor factor."""
    matrix = Operator(gate).data  # Qiskit: the first tensor factor is qubits[1]
    return matrix if qubits == (1, 0) else SWAP @ matrix @ SWAP


def merge_local(target: KAKDecomposition) -> Layer:
    """The single layer that realizes a target without interaction."""
    return target.a1 @ target.b1, target.a2 @ target.b2


def dress(target: KAKDecomposition, gate: Gate, middle: list[Layer]) -> list[Layer]:
    """Add the outer layers that turn ``gate middle[0] gate ... gate`` into ``target``.

    The bare sequence must be locally equivalent to the target.
    """
    matrix = gate_matrix(gate)
    core = matrix
    for u1, u2 in middle:
        core = matrix @ np.kron(u1, u2) @ core
    bare = _decompose_near(core, target.coordinates)
    before = (bare.b1.conj().T @ target.b1, bare.b2.conj().T @ target.b2)
    after = (target.a1 @ bare.a1.conj().T, target.a2 @ bare.a2.conj().T)
    return [before, *middle, after]


def layered_circuit(
    unitary: np.ndarray, layers: list[Layer], gates: list[PlacedGate]
) -> QuantumCircuit:
    """Circuit of the layers; its global phase is chosen to match ``unitary``."""
    circuit = QuantumCircuit(2)
    product = np.eye(4, dtype=complex)
    phase = 0.0
    for i, layer in enumerate(layers):
        if i:
            gate, qubits = gates[i - 1]
            circuit.append(gate, qubits)
            product = gate_matrix(gate, qubits) @ product
        product = np.kron(*layer) @ product
        for qubit, u in enumerate(layer):
            if np.allclose(u, u[0, 0] * I2, rtol=0, atol=1e-12):  # no gate needed
                phase += np.angle(u[0, 0])
                continue
            theta, phi, lam, euler_phase = _euler.angles_and_phase(u)
            phase += euler_phase
            circuit.append(UGate(theta, phi, lam), [qubit])
    circuit.global_phase = phase + np.angle(np.vdot(product, unitary))
    return circuit


def split_circuit(circuit: QuantumCircuit) -> tuple[list[Layer], list[PlacedGate]]:
    """Layers and gates of a two-qubit circuit made of one- and two-qubit gates."""
    layers, gates = [[I2, I2]], []
    for instruction in circuit.data:
        qubits = tuple(circuit.find_bit(q).index for q in instruction.qubits)
        if len(qubits) == 1:
            layers[-1][qubits[0]] = Operator(instruction.operation).data @ layers[-1][qubits[0]]
        else:
            gates.append((instruction.operation, qubits))
            layers.append([I2, I2])
    return [tuple(layer) for layer in layers], gates


def _rotation(vector: np.ndarray) -> np.ndarray:
    """``exp(-i v·σ)``."""
    angle = np.linalg.norm(vector)
    return np.cos(angle) * I2 - 1j * np.sinc(angle / np.pi) * np.tensordot(vector, PAULIS, 1)


def _rotate(layers: list[Layer], angles: np.ndarray) -> list[Layer]:
    return [
        (_rotation(v[:3]) @ u1, _rotation(v[3:]) @ u2)
        for (u1, u2), v in zip(layers, angles.reshape(-1, 6))
    ]


def _linearize(unitary: np.ndarray, layers: list[Layer], matrices: list[np.ndarray]):
    """Entrywise error, and residual and Jacobian with respect to rotations after every layer."""
    product = np.eye(4, dtype=complex)
    generators = []
    for i, layer in enumerate(layers):
        product = np.kron(*layer) @ (matrices[i - 1] @ product if i else product)
        generators.append(product.conj().T @ _LOCAL_PAULIS @ product)
    ratio = product.conj().T @ unitary
    ratio = ratio * np.exp(-1j * np.angle(np.trace(ratio)))  # = exp(-i h), h small
    h = 0.5j * (ratio - ratio.conj().T)
    columns = np.concatenate(generators).reshape(-1, 16).T
    return (
        np.abs(ratio - np.eye(4)).max(),
        np.concatenate([h.real.ravel(), h.imag.ravel()]),
        np.concatenate([columns.real, columns.imag]),
    )


def _descend(
    unitary: np.ndarray, layers: list[Layer], matrices: list[np.ndarray]
) -> tuple[list[Layer], float]:
    """Levenberg-Marquardt iteration from ``layers``; returns the layers reached and their error."""
    error, residual, jacobian = _linearize(unitary, layers, matrices)
    damping = error
    for _ in range(60):
        if error < _REFINED or damping > 1e3:
            break
        size = jacobian.shape[1]
        step = np.linalg.lstsq(
            np.concatenate([jacobian, damping * np.eye(size)]),
            np.concatenate([residual, np.zeros(size)]),
            rcond=None,
        )[0]
        candidate = _rotate(layers, step)
        result = _linearize(unitary, candidate, matrices)
        if result[0] < error:
            layers, (error, residual, jacobian) = candidate, result
            damping = min(damping / 3, error)
        else:
            damping *= 10
    return layers, error


def refine(
    unitary: np.ndarray, layers: list[Layer], gates: list[PlacedGate], *, attempts: int = 6
) -> list[Layer]:
    """Adjust the single-qubit gates of an almost exact circuit until it equals ``unitary``.

    The result is never less accurate than the circuit passed in. At a vertex of the region that
    the two-qubit gates can reach, the derivatives vanish in some directions and the descent has
    nowhere to go; it is then restarted from slightly perturbed layers.
    """
    matrices = [gate_matrix(*gate) for gate in gates]
    best, best_error = _descend(unitary, layers, matrices)
    rng = np.random.default_rng(0)
    for _ in range(attempts if gates else 0):
        if best_error < 10 * _REFINED:
            break
        kick = np.sqrt(best_error) * rng.normal(size=6 * len(layers))
        candidate, error = _descend(unitary, _rotate(best, kick), matrices)
        if error < best_error:
            best, best_error = candidate, error
    return best
