"""Three-qubit circuits with free parameters, and their fit to a unitary.

An ansatz is a sequence of two-qubit gates on pairs of the three qubits. Every qubit starts with a
single-qubit gate, and each two-qubit gate is followed by single-qubit gates on its two qubits. All
single-qubit gates are free. The first tensor factor of every matrix is qubit 0.

The fit is a Levenberg-Marquardt iteration in the tangent space, like
:func:`~cartanq.synthesis.su4syn._layers.refine` but from any starting point. Single-qubit gates
are kept as matrices and moved by rotations ``exp(-i v·σ)`` from the left, parameters of two-qubit
gates along their generators. So no point is singular, as those of Euler angles are, the
derivatives are exact, and the iteration ends at the accuracy of the matrix products.
"""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import UGate
from qiskit.quantum_info import Operator
from qiskit.synthesis import OneQubitEulerDecomposer

from ...basics.gates import CanonicalGate
from ...utils.linalg import I2, PAULI_PAIRS, PAULIS, canonical_unitary
from ...utils.weyl import canonical_decompose
from ..su4syn._layers import gate_matrix

_PAULIS = np.array(PAULIS)
_PAULI_PAIRS = np.array(PAULI_PAIRS)
_NO_GENERATORS = np.zeros((0, 4, 4), dtype=complex)
_UPPER = np.triu_indices(8, 1)
_DIAGONAL = np.diag_indices(8)
_euler = OneQubitEulerDecomposer(basis="U")

_ATOL = 1e-12  # on Weyl coordinates, as in the synthesis functions
_IDENTITY = 1e-14  # entrywise deviation up to which a single-qubit gate is left out
_STEP = 1e-5  # of the finite differences for the generators of a GateModel
_FLOOR = 1e-13  # Frobenius error at which a fit is as exact as the matrix products are
_MAX_STEPS = 200
_STALL, _PATIENCE = 1e-3, 8  # a descent ends after so many steps in a row that gain less
_CLOSE, _KICKS = 1e-4, 6  # distance below which a descent that stalls is restarted, and how often


def embed(matrix: np.ndarray, qubits) -> np.ndarray:
    """Operators ``(..., 2^k, 2^k)`` on ``qubits`` as operators on the three qubits."""
    lead = matrix.ndim - 2
    order = [*qubits, *(q for q in range(3) if q not in qubits)]
    full = np.einsum("...ij,kl->...ikjl", matrix, np.eye(8 // matrix.shape[-1]))
    axes = [*range(lead), *(lead + order.index(q) for q in range(3))]
    axes += [lead + 3 + order.index(q) for q in range(3)]
    shape = matrix.shape[:-2]
    return full.reshape(*shape, *[2] * 6).transpose(axes).reshape(*shape, 8, 8)


#: The Pauli matrices on each qubit: the generators of the rotations of single-qubit gates.
_ROTATIONS = [embed(_PAULIS, [q]) for q in range(3)]


def _rotation(vectors: np.ndarray) -> np.ndarray:
    """``exp(-i v·σ)`` for vectors of shape ``(..., 3)``."""
    angle = np.linalg.norm(vectors, axis=-1)[..., None, None]
    return np.cos(angle) * I2 - 1j * np.sinc(angle / np.pi) * np.tensordot(vectors, _PAULIS, 1)


def _hermitian_vector(matrices: np.ndarray) -> np.ndarray:
    """Real coordinates ``(..., 64)`` of Hermitian matrices ``(..., 8, 8)``, with the same norm."""
    upper = np.sqrt(2) * matrices[..., _UPPER[0], _UPPER[1]]
    diagonal = matrices[..., _DIAGONAL[0], _DIAGONAL[1]].real
    return np.concatenate([diagonal, upper.real, upper.imag], axis=-1)


class GateModel:
    """A two-qubit gate of Qiskit as the fit sees it: a matrix that depends on free parameters.

    The parameters are those that the gate leaves unbound, possibly none. Qiskit has no
    derivatives of a gate, so that they are finite differences.
    """

    universal = False  # whether it is any two-qubit gate up to single-qubit gates

    def __init__(self, gate: Gate):
        self._gate = gate
        self._circuit = QuantumCircuit(2)
        self._circuit.append(gate, [0, 1])
        self.parameters = list(self._circuit.parameters)
        self.num_params = len(self.parameters)
        self._matrix = None if self.parameters else gate_matrix(gate)

    def bound(self, params: np.ndarray) -> Gate:
        """The gate of Qiskit with these values of its parameters."""
        if not self.parameters:
            return self._gate
        values = dict(zip(self.parameters, np.asarray(params, dtype=float).tolist(), strict=True))
        return self._circuit.assign_parameters(values).data[0].operation

    def matrix(self, params: np.ndarray) -> np.ndarray:
        """The gate; its first tensor factor is its first qubit."""
        return gate_matrix(self.bound(params)) if self._matrix is None else self._matrix

    def generators(self, params: np.ndarray) -> np.ndarray:
        """Hermitian ``H_j``: a step ``δ`` of parameter ``j`` adds ``exp(-i δ H_j)`` after it."""
        if not self.parameters:
            return _NO_GENERATORS
        steps = _STEP * np.eye(self.num_params)
        slopes = [(self.matrix(params + s) - self.matrix(params - s)) / (2 * _STEP) for s in steps]
        generators = 1j * np.array(slopes) @ self.matrix(params).conj().T
        return (generators + generators.conj().transpose(0, 2, 1)) / 2

    def realize(self, params: np.ndarray):
        """The Qiskit gate, None if it is not needed, and the single-qubit gates around it."""
        return self.bound(params), (I2, I2), (I2, I2)


class CanonicalModel:
    """``Can(x, y, z)`` with all coordinates free, in radians: a :class:`GateModel` in closed form.

    It is any two-qubit gate up to single-qubit gates. Without Qiskit in every step the fit is
    several times faster, and the gate of the circuit has its coordinates in the Weyl chamber.
    """

    num_params = 3
    universal = True

    def matrix(self, params: np.ndarray) -> np.ndarray:
        return canonical_unitary(*params)

    def generators(self, params: np.ndarray) -> np.ndarray:
        return _PAULI_PAIRS

    def realize(self, params: np.ndarray):
        kak = canonical_decompose(canonical_unitary(*params))  # coordinates in the Weyl chamber
        gate = CanonicalGate.from_weyl(*kak.coordinates) if kak.coordinates[0] > _ATOL else None
        return gate, (kak.b1, kak.b2), (kak.a1, kak.a2)


def gate_model(gate: Gate) -> GateModel | CanonicalModel:
    """What the fit needs to know about a two-qubit gate of Qiskit, with or without parameters."""
    if not isinstance(gate, Gate) or gate.num_qubits != 2:
        raise ValueError(f"expected a two-qubit gate, got {gate!r}")
    free = isinstance(gate, CanonicalGate) and len(set(gate.params)) == 3
    if free and all(isinstance(value, Parameter) for value in gate.params):
        return CanonicalModel()
    return GateModel(gate)


class Ansatz:
    """Two-qubit gates on pairs of qubits, with values for everything that is free.

    ``layers`` are pairs ``(gate model, qubits)``, ``locals_`` the single-qubit unitaries (those
    of the three qubits, then two for every layer) and ``params`` the parameters of every layer.
    """

    __slots__ = ("layers", "locals_", "params")

    def __init__(self, layers: tuple, locals_: np.ndarray, params: list[np.ndarray]):
        self.layers, self.locals_, self.params = layers, locals_, params

    @classmethod
    def random(cls, layers, rng: np.random.Generator) -> Ansatz:
        """The gates of ``layers`` with random values for everything that is free."""
        ansatz = cls((), _rotation(rng.normal(size=(3, 3))), [])
        for model, qubits in layers:
            ansatz = ansatz.extended(model, qubits, rng)
        return ansatz

    def extended(self, model: GateModel | CanonicalModel, qubits: tuple[int, int], rng) -> Ansatz:
        """This ansatz followed by another gate with random values."""
        locals_ = np.concatenate([self.locals_, _rotation(rng.normal(size=(2, 3)))])
        params = [*self.params, rng.normal(size=model.num_params)]
        return Ansatz((*self.layers, (model, qubits)), locals_, params)

    def moved(self, step: np.ndarray) -> Ansatz:
        """The ansatz after a step in the tangent space, ordered as in :func:`linearize`."""
        rotations = np.empty((len(self.locals_), 3))
        rotations[:3] = step[:9].reshape(3, 3)
        params, position = [], 9
        for k, ((model, _), values) in enumerate(zip(self.layers, self.params, strict=True)):
            params.append(values + step[position : position + model.num_params])
            position += model.num_params + 6
            rotations[3 + 2 * k : 5 + 2 * k] = step[position - 6 : position].reshape(2, 3)
        return Ansatz(self.layers, _rotation(rotations) @ self.locals_, params)


def linearize(target: np.ndarray, ansatz: Ansatz) -> tuple[float, np.ndarray, np.ndarray]:
    """Distance of an ansatz from ``target`` and its Gauss-Newton system.

    The distance is the Frobenius norm of the difference for the best global phase, whose square
    is 16 times the infidelity. A step ``δ`` multiplies the unitary of the ansatz from the right
    by ``exp(-i Σ δ_j A_j)``. The system is ``Σ δ_j A_j = h``, where ``exp(-i h)`` is what is
    missing; residual and Jacobian are ``h`` and the ``A_j`` in real coordinates.
    """
    u = ansatz.locals_
    product = np.kron(u[0], np.kron(u[1], u[2]))
    columns = [product.conj().T @ np.concatenate(_ROTATIONS) @ product]
    for k, (model, qubits) in enumerate(ansatz.layers):
        params = ansatz.params[k]
        local = np.kron(u[3 + 2 * k], u[4 + 2 * k])
        product = embed(local @ model.matrix(params), qubits) @ product
        generators = [_ROTATIONS[qubits[0]], _ROTATIONS[qubits[1]]]
        if model.num_params:  # behind the single-qubit gates, where all generators of a layer are
            inner = local @ model.generators(params) @ local.conj().T
            generators.insert(0, embed(inner, qubits))
        columns.append(product.conj().T @ np.concatenate(generators) @ product)
    ratio = product.conj().T @ target
    ratio = ratio * np.exp(-1j * np.angle(np.trace(ratio)))  # = exp(-i h)
    h = 0.5j * (ratio - ratio.conj().T)
    error = float(np.linalg.norm(ratio - np.eye(8)))
    return error, _hermitian_vector(h), _hermitian_vector(np.concatenate(columns)).T


def fit(target: np.ndarray, ansatz: Ansatz) -> tuple[Ansatz, float]:
    """Fit an ansatz to ``target`` from the values it has: the ansatz reached and its distance.

    Where the gates only just reach the target, the derivatives vanish in some directions and the
    descent stops at a small distance; it is then restarted from slightly perturbed values.
    """
    ansatz, error = _descend(target, ansatz)
    rng = np.random.default_rng(0)
    size = 9 + sum(model.num_params + 6 for model, _ in ansatz.layers)
    for _ in range(_KICKS):
        if not _FLOOR <= error < _CLOSE:
            break
        candidate = _descend(target, ansatz.moved(np.sqrt(error) * rng.normal(size=size)))
        if candidate[1] < error:
            ansatz, error = candidate
    return ansatz, error


def _descend(target: np.ndarray, ansatz: Ansatz) -> tuple[Ansatz, float]:
    """Levenberg-Marquardt iteration from ``ansatz``."""
    error, residual, jacobian = linearize(target, ansatz)
    damping, growth, slow = 1e-2, 2.0, 0
    for _ in range(_MAX_STEPS):
        if error < _FLOOR:
            break
        gram = jacobian @ jacobian.T
        gram[np.diag_indices(64)] += damping
        step = jacobian.T @ np.linalg.solve(gram, residual)
        candidate = ansatz.moved(step)
        result = linearize(target, candidate)
        if result[0] < error:
            predicted = residual @ residual - np.sum((residual - jacobian @ step) ** 2)
            gain = min(1.0, (error**2 - result[0] ** 2) / max(predicted, 1e-300))
            slow = slow + 1 if error - result[0] < _STALL * error else 0
            ansatz, (error, residual, jacobian) = candidate, result
            damping, growth = max(1e-9, damping * max(1 / 3, 1 - (2 * gain - 1) ** 3)), 2.0
            if slow == _PATIENCE:
                break
        elif error < 1e-10 or damping > 1e8:  # rounding decides, or no step helps
            break
        else:
            damping, growth = damping * growth, 2 * growth
    return ansatz, error


def to_circuit(target: np.ndarray, ansatz: Ansatz) -> QuantumCircuit:
    """The ansatz as a circuit of its gates and ``u`` gates, with the global phase of ``target``."""
    circuit = QuantumCircuit(3)
    pending = list(ansatz.locals_[:3])  # single-qubit gates that are not in the circuit yet

    def flush(qubit: int) -> None:
        if not np.allclose(pending[qubit], pending[qubit][0, 0] * I2, rtol=0, atol=_IDENTITY):
            circuit.append(UGate(*_euler.angles(pending[qubit])), [qubit])
        pending[qubit] = I2

    for k, (model, qubits) in enumerate(ansatz.layers):
        gate, before, after = model.realize(ansatz.params[k])
        for i, qubit in enumerate(qubits):
            pending[qubit] = before[i] @ pending[qubit]
        if gate is not None:
            flush(qubits[0])
            flush(qubits[1])
            circuit.append(gate, qubits)
        for i, qubit in enumerate(qubits):
            pending[qubit] = ansatz.locals_[3 + 2 * k + i] @ after[i] @ pending[qubit]
    for qubit in range(3):
        flush(qubit)
    circuit.global_phase = np.angle(np.vdot(Operator(circuit).reverse_qargs().data, target))
    return circuit
