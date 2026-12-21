import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CCXGate, CSwapGate, CXGate, RZZGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.transpiler import CouplingMap, PassManager

import cartanq
from cartanq.basics import CanonicalGate
from cartanq.synthesis import three_qubit_unitary_to_circuit
from cartanq.synthesis.su8syn._fit import (
    Ansatz,
    _hermitian_vector,
    embed,
    gate_model,
    linearize,
    to_circuit,
)
from cartanq.transforms.rebase import ThreeQubitSynthesis
from cartanq.utils import qc2mat

TOFFOLI = Operator(CCXGate()).reverse_qargs().data
CYCLE = [(0, 1), (1, 2), (0, 2)]


def error(circuit, unitary):
    return np.abs(qc2mat(circuit) - unitary).max()


def pairs(circuit):
    return [
        tuple(sorted(circuit.find_bit(q).index for q in i.qubits))
        for i in circuit.data
        if len(i.qubits) == 2
    ]


def unitary_of(ansatz):
    u = ansatz.locals_
    product = np.kron(u[0], np.kron(u[1], u[2]))
    for k, ((model, qubits), params) in enumerate(zip(ansatz.layers, ansatz.params, strict=True)):
        block = np.kron(u[3 + 2 * k], u[4 + 2 * k]) @ model.matrix(params)
        product = embed(block, qubits) @ product
    return product


def test_jacobian_and_circuit_of_an_ansatz():
    rng = np.random.default_rng(0)
    gates = [CanonicalGate(*(Parameter(name) for name in "abc")), CXGate(), RZZGate(Parameter("t"))]
    models = [gate_model(gate) for gate in gates]
    assert [model.num_params for model in models] == [3, 0, 1]
    layers = [(models[0], (0, 1)), (models[1], (2, 1)), (models[2], (0, 2)), (models[0], (1, 2))]
    ansatz = Ansatz.random(layers, rng)
    base = unitary_of(ansatz)
    assert error(to_circuit(base, ansatz), base) < 1e-13

    distance, residual, jacobian = linearize(base, ansatz)
    assert distance < 1e-13 and np.abs(residual).max() < 1e-13
    assert jacobian.shape == (64, 9 + sum(model.num_params + 6 for model, _ in layers))
    for j in range(jacobian.shape[1]):
        step = np.zeros(jacobian.shape[1])
        step[j] = 1e-6
        generator = 1j * (base.conj().T @ unitary_of(ansatz.moved(step)) - np.eye(8)) / 1e-6
        generator = (generator + generator.conj().T) / 2
        assert np.abs(_hermitian_vector(generator) - jacobian[:, j]).max() < 1e-5


def test_canonical_gates_by_default():
    for unitary, count in ((TOFFOLI, 5), (random_unitary(8, seed=3).data, 6)):
        circuit = three_qubit_unitary_to_circuit(unitary)
        assert circuit.count_ops()["can"] == count
        assert set(circuit.count_ops()) == {"can", "u"}
        assert error(circuit, unitary) < 1e-12
        for instruction in circuit.data:
            if instruction.operation.name == "can":
                coordinates = np.pi / 2 * np.array(instruction.operation.params, dtype=float)
                assert cartanq.in_weyl_chamber(coordinates)


def test_fixed_gates():
    circuit = three_qubit_unitary_to_circuit(TOFFOLI, [CXGate()])
    assert circuit.count_ops()["cx"] == 6
    assert error(circuit, TOFFOLI) < 1e-12


def test_gates_with_free_parameters():
    circuit = three_qubit_unitary_to_circuit(TOFFOLI, [RZZGate(Parameter("t"))])
    assert circuit.count_ops()["rzz"] == 5
    assert not circuit.parameters
    assert error(circuit, TOFFOLI) < 1e-12


def test_coupling_map():
    for coupling_map in ([(1, 0), (2, 1)], CouplingMap.from_line(3)):
        circuit = three_qubit_unitary_to_circuit(TOFFOLI, coupling_map=coupling_map)
        assert set(pairs(circuit)) == {(0, 1), (1, 2)}
        assert error(circuit, TOFFOLI) < 1e-12
    with pytest.raises(ValueError, match="qubits 0, 1 and 2"):
        three_qubit_unitary_to_circuit(TOFFOLI, coupling_map=[(0, 3)])


def test_template_of_pairs():
    circuit = three_qubit_unitary_to_circuit(TOFFOLI, template=[*CYCLE, (0, 1), (1, 2)])
    assert pairs(circuit) == [*CYCLE, (0, 1), (1, 2)]
    assert error(circuit, TOFFOLI) < 1e-12
    with pytest.raises(ValueError, match="template does not reach"):
        three_qubit_unitary_to_circuit(TOFFOLI, template=[*CYCLE, (0, 1)], starts=3)
    best = three_qubit_unitary_to_circuit(TOFFOLI, template=[*CYCLE, (0, 1)], starts=3, tol=None)
    assert pairs(best) == [*CYCLE, (0, 1)]
    assert 0.05 < cartanq.utils.infidelity(qc2mat(best), TOFFOLI) < 0.2
    with pytest.raises(ValueError, match="pass a circuit"):
        three_qubit_unitary_to_circuit(TOFFOLI, [CXGate(), RZZGate(1.0)], template=CYCLE)


def test_template_circuit():
    template = QuantumCircuit(3)
    for a, b in ((0, 1), (0, 2), (0, 1), (0, 2), (1, 2), (1, 2)):
        template.h(a)  # single-qubit gates do not count
        template.cx(a, b)
    circuit = three_qubit_unitary_to_circuit(TOFFOLI, template=template)
    placed = [
        (i.operation.name, *(circuit.find_bit(q).index for q in i.qubits)) for i in circuit.data
    ]
    assert [gate for gate in placed if gate[0] != "u"] == [
        ("cx", a, b) for a, b in ((0, 1), (0, 2), (0, 1), (0, 2), (1, 2), (1, 2))
    ]
    assert error(circuit, TOFFOLI) < 1e-12
    template.ccx(0, 1, 2)
    with pytest.raises(ValueError, match="cannot contain 'ccx'"):
        three_qubit_unitary_to_circuit(TOFFOLI, template=template)


def test_rejects_invalid_input():
    with pytest.raises(ValueError, match="8x8"):
        three_qubit_unitary_to_circuit(np.eye(4))
    with pytest.raises(ValueError, match="not unitary"):
        three_qubit_unitary_to_circuit(2 * np.eye(8))
    with pytest.raises(ValueError, match="two-qubit gate"):
        three_qubit_unitary_to_circuit(TOFFOLI, [CCXGate()])
    with pytest.raises(ValueError, match="finite and positive"):
        three_qubit_unitary_to_circuit(TOFFOLI, [CXGate()], [0.0])
    with pytest.raises(ValueError, match="no circuit of at most 2"):
        three_qubit_unitary_to_circuit(TOFFOLI, max_gates=2)


def test_pass_replaces_gates_on_three_qubits():
    circuit = QuantumCircuit(4, global_phase=0.3)
    circuit.h(0)
    circuit.ccx(0, 1, 2)
    circuit.cx(2, 3)
    circuit.ccx(3, 1, 0)
    circuit.cswap(1, 0, 2)
    synthesis = ThreeQubitSynthesis()
    result = PassManager([synthesis]).run(circuit)
    assert max(len(instruction.qubits) for instruction in result.data) == 2
    assert len(synthesis._synthesized) == 2  # both Toffoli gates are one
    assert np.abs(Operator(result).data - Operator(circuit).data).max() < 1e-12

    line = QuantumCircuit(3)
    line.append(CSwapGate(), [2, 0, 1])
    synthesis = ThreeQubitSynthesis([CXGate()], coupling_map=CouplingMap.from_line(3))
    result = PassManager([synthesis]).run(line)
    assert set(pairs(result)) == {(0, 1), (1, 2)}
    assert np.abs(Operator(result).data - Operator(line).data).max() < 1e-12
