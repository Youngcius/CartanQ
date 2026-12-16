import cirq
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import UnitaryGate

import gates_ref
from cartanq.synthesis import two_qubit_unitary_to_sqisw_circuit
from cartanq.utils import qc2mat
from cartanq.utils.linalg import X, Y, Z


def test_first_tensor_factor_is_qubit_0():
    qc = QuantumCircuit(QuantumRegister(1, "a"), QuantumRegister(2, "b"), global_phase=0.4)
    qc.x(0)
    qc.y(1)
    qc.z(2)
    assert np.allclose(qc2mat(qc), np.exp(0.4j) * np.kron(X, np.kron(Y, Z)))


def test_control_is_the_first_factor():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    assert np.allclose(qc2mat(qc), gates_ref.CNOT)


def test_inverts_the_synthesis():
    unitary = cirq.testing.random_unitary(4)
    assert np.allclose(qc2mat(two_qubit_unitary_to_sqisw_circuit(unitary)), unitary, atol=1e-12)


def test_order_of_gates():
    u, v = cirq.testing.random_unitary(4), cirq.testing.random_unitary(4)
    qc = QuantumCircuit(2)
    for matrix in (u, v):
        qc.append(UnitaryGate(matrix), [1, 0])  # Qiskit: the first factor is the last qubit
    assert np.allclose(qc2mat(qc), v @ u)
