import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, SwapGate, UnitaryGate, iSwapGate
from qiskit.quantum_info import Operator

import cartanq
import gates_ref
from cartanq.gates import BGate, CanonicalGate, SQiSWGate
from cartanq.linalg import X, Y, Z, random_unitary
from cartanq.synthesis import SynthesisCost, two_qubit_unitary_to_sqisw_circuit
from cartanq.utils import circuit_cost, circuit_to_matrix, qiskit_to_tket, tket_to_qiskit


def test_first_tensor_factor_is_qubit_0():
    qc = QuantumCircuit(QuantumRegister(1, "a"), QuantumRegister(2, "b"), global_phase=0.4)
    qc.x(0)
    qc.y(1)
    qc.z(2)
    assert np.allclose(circuit_to_matrix(qc), np.exp(0.4j) * np.kron(X, np.kron(Y, Z)))


def test_control_is_the_first_factor():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    assert np.allclose(circuit_to_matrix(qc), gates_ref.CNOT)


def test_inverts_the_synthesis(rng):
    unitary = random_unitary(4, rng)
    assert np.allclose(circuit_to_matrix(two_qubit_unitary_to_sqisw_circuit(unitary)), unitary, atol=1e-12)


def test_order_of_gates(rng):
    u, v = random_unitary(4, rng), random_unitary(4, rng)
    qc = QuantumCircuit(2)
    for matrix in (u, v):
        qc.append(UnitaryGate(matrix), [1, 0])  # Qiskit: the first factor is the last qubit
    assert np.allclose(circuit_to_matrix(qc), v @ u)


def test_conversion_to_tket_and_back(rng):
    pytket = pytest.importorskip("pytket")
    a, b = QuantumRegister(1, "a"), QuantumRegister(3, "b")
    qc = QuantumCircuit(b, a, global_phase=0.7)
    qc.h(0)
    qc.cx(a[0], b[1])
    qc.append(CanonicalGate(0.4, 0.3, -0.2), [b[2], a[0]])
    qc.u(0.3, 0.4, 0.5, 2)
    qc.append(SQiSWGate(), [1, 2])
    qc.append(BGate(), [3, 0])
    qc.ccx(0, 1, 3)
    qc.append(UnitaryGate(random_unitary(4, rng)), [2, 0])  # passed as a matrix
    qc.rccx(3, 1, 0)  # expanded by its definition
    circuit = qiskit_to_tket(qc)
    assert np.allclose(circuit.get_unitary(), circuit_to_matrix(qc), atol=1e-10)
    assert circuit.n_gates_of_type(pytket.OpType.TK2) == 1
    back = tket_to_qiskit(circuit)
    assert np.allclose(circuit_to_matrix(back), circuit_to_matrix(qc), atol=1e-10)
    assert back.count_ops()["can"] == 1


@pytest.mark.parametrize("names, control, target", [(("a", "b"), 0, 3), (("z", "c"), 2, 1)])
def test_tket_circuit_with_several_registers(names, control, target):
    pytket = pytest.importorskip("pytket")
    circuit = pytket.Circuit()
    first, second = (circuit.add_q_register(name, 2) for name in names)
    bits = [circuit.add_c_register(name, 2) for name in ("m", "n")]
    circuit.H(first[0]).CX(first[0], second[1])
    qc = tket_to_qiskit(circuit)
    # TKET sorts the registers by name, whatever the order in which they were added.
    (cx,) = [i for i in qc.data if i.operation.name == "cx"]
    assert [qc.find_bit(q).index for q in cx.qubits] == [control, target]
    assert np.allclose(Operator(qc.reverse_bits()).data, circuit.get_unitary(), atol=1e-10)

    circuit.Measure(first[0], bits[1][1])
    (measure,) = [i for i in tket_to_qiskit(circuit).data if i.operation.name == "measure"]
    assert qc.find_bit(measure.qubits[0]).index == control
    assert qc.find_bit(measure.clbits[0]).index == 3


def test_conversion_to_tket_rejects_unbound_parameters():
    pytest.importorskip("pytket")
    qc = QuantumCircuit(2)
    qc.rzz(Parameter("t"), 0, 1)
    with pytest.raises(ValueError, match="unbound parameters"):
        qiskit_to_tket(qc)


def test_circuit_cost_is_the_sum_and_the_longest_path():
    circuit = QuantumCircuit(4, 1)
    circuit.cx(0, 1)
    circuit.swap(2, 3)
    circuit.h(1)
    circuit.barrier()
    circuit.iswap(1, 2)
    circuit.measure(3, 0)
    assert circuit_cost(circuit, SynthesisCost([CXGate()], [1.0])) == (6.0, 5.0)
    assert circuit_cost(QuantumCircuit(3), SynthesisCost([CXGate()], [1.0])) == (0.0, 0.0)
    scheme = cartanq.AshN(cartanq.xy_coupling(1.0))
    cx, swap, iswap = (scheme.duration(gate.to_matrix()) for gate in (CXGate(), SwapGate(), iSwapGate()))
    assert circuit_cost(circuit, scheme.duration) == pytest.approx((cx + swap + iswap, swap + iswap))


def test_circuit_cost_with_absorbed_swaps():
    cost = SynthesisCost([CXGate()], [1.0])
    for between, absorbed in (((0, 2), (3.0, 3.0)), ((2, 0), (5.0, 5.0))):
        circuit = QuantumCircuit(3)
        circuit.cx(0, 1)
        circuit.cx(*between)  # the SWAP reaches the first gate only if this one commutes with it
        circuit.swap(0, 1)
        assert circuit_cost(circuit, cost) == (5.0, 5.0)
        assert circuit_cost(circuit, cost, absorb_swaps=True) == absorbed


def test_circuit_cost_rejects_gates_on_more_than_two_qubits():
    circuit = QuantumCircuit(3)
    circuit.ccx(0, 1, 2)
    for absorb_swaps in (False, True):
        with pytest.raises(ValueError, match="acts on 3 qubits"):
            circuit_cost(circuit, SynthesisCost([CXGate()], [1.0]), absorb_swaps)
