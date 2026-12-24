import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import GlobalPhaseGate, UnitaryGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis import synth_qft_full
from qiskit.transpiler import CouplingMap

from cartanq.gates import CanonicalGate
from cartanq.transforms.mapping import absorb_swaps
from cartanq.transforms.rebase import rebase_to_canonical
from cartanq.utils import circuit_to_matrix


def pairs(circuit):
    """Sorted qubit pairs of the two-qubit gates, in order."""
    return [
        tuple(sorted(circuit.find_bit(q).index for q in i.qubits))
        for i in circuit.data
        if len(i.qubits) == 2 and i.operation.name != "barrier"
    ]


def error(circuit, reference):
    return np.abs(circuit_to_matrix(circuit) - circuit_to_matrix(reference)).max()


def rotation(circuit, tx, a, b):
    circuit.append(CanonicalGate(tx, 0, 0), [a, b])


def test_swap_next_to_a_gate():
    for order in (1, -1):
        circuit = QuantumCircuit(2, global_phase=0.4)
        # The functions are called before the loop goes on to its next circuit.
        operations = [lambda: circuit.cp(0.7, 0, 1), lambda: circuit.ry(0.3, 1), lambda: circuit.swap(0, 1)]  # noqa: B023
        for operation in operations[::order]:
            operation()
        result = absorb_swaps(circuit)
        assert pairs(result) == [(0, 1)]
        assert error(result, circuit) < 1e-12


@pytest.mark.parametrize("order", [1, -1])
def test_gate_moves_past_commuting_gates_to_the_swap(order):
    # cp gates commute whatever qubits they share; here the SWAP is behind (or in front of) them.
    gates = [("cp", 0, 1), ("cp", 1, 2), ("cp", 0, 3), ("cp", 2, 3), ("swap", 0, 1)]
    circuit = QuantumCircuit(4)
    for name, a, b in gates[::order]:
        circuit.swap(a, b) if name == "swap" else circuit.cp(0.3 + a + b, a, b)
    result = absorb_swaps(circuit)
    assert len(pairs(rebase_to_canonical(circuit))) == 5
    assert sorted(pairs(result)) == [(0, 1), (0, 3), (1, 2), (2, 3)]
    assert error(result, circuit) < 1e-12


def test_single_qubit_gates_decide_whether_gates_commute():
    for local, count in (("z", 2), ("rz", 2), ("x", 2), ("h", 3), ("ry", 3)):
        circuit = QuantumCircuit(3)
        circuit.cp(0.7, 0, 1)
        getattr(circuit, local)(*((0.4,) if local.startswith("r") else ()), 1)
        circuit.cp(0.5, 1, 2)
        circuit.ry(0.9, 1)
        circuit.swap(0, 1)
        result = absorb_swaps(circuit)
        assert len(pairs(result)) == count, local
        assert error(result, circuit) < 1e-12


def test_every_gate_in_between_has_to_commute():
    # Can(1,2) commutes with Can(0,1), but Can(1,3) is not a rotation. Counting only the last
    # commuting pair would merge the SWAP here.
    circuit = QuantumCircuit(4)
    rotation(circuit, 0.3, 0, 1)
    rotation(circuit, 0.2, 1, 2)
    circuit.append(CanonicalGate(0.4, 0.3, 0.2), [1, 3])
    circuit.swap(0, 1)
    result = absorb_swaps(circuit)
    assert len(pairs(result)) == 4
    assert error(result, circuit) < 1e-12


def test_merging_can_make_other_gates_neighbors():
    circuit = QuantumCircuit(3)
    circuit.append(UnitaryGate(random_unitary(4, seed=1)), [1, 2])
    rotation(circuit, 0.3, 0, 1)
    rotation(circuit, 0.2, 1, 2)
    circuit.swap(0, 1)
    result = absorb_swaps(circuit)
    assert pairs(result) == [(1, 2), (0, 1)]
    assert error(result, circuit) < 1e-12


def test_random_circuits():
    rng = np.random.default_rng(7)
    saved = 0
    for _ in range(60):
        n = int(rng.integers(3, 6))
        circuit = QuantumCircuit(n, global_phase=rng.uniform(0, 6))
        for _ in range(int(rng.integers(5, 25))):
            a, b = (int(q) for q in rng.permutation(n)[:2])
            kind = rng.integers(8)
            if kind < 3:
                circuit.cp(rng.choice([np.pi / 2, np.pi / 4, 0.3, 1e-5]), a, b)
            elif kind < 5:
                circuit.swap(a, b)
            elif kind == 5:
                circuit.rxx(0.4, a, b)
            elif kind == 6:
                circuit.h(a)
            else:
                circuit.append(UnitaryGate(random_unitary(4, seed=rng)), [a, b])
        result = absorb_swaps(circuit)
        merged = rebase_to_canonical(circuit)
        assert error(result, circuit) < 1e-11
        assert len(pairs(result)) <= len(pairs(merged))
        assert set(result.count_ops()) <= {"u", "can"}
        saved += len(pairs(merged)) - len(pairs(result))
    assert saved > 0


def test_nothing_moves_past_other_operations():
    circuit = QuantumCircuit(3, 1)
    circuit.cp(0.7, 0, 1)
    circuit.barrier(1)
    circuit.swap(0, 1)
    circuit.measure(1, 0)
    circuit.swap(0, 1)
    with circuit.if_test((0, 1)):
        circuit.x(0)
    circuit.swap(0, 1)
    result = absorb_swaps(circuit)
    names = [i.operation.name for i in result.data if i.operation.name != "u"]
    assert names == ["can", "barrier", "can", "measure", "can", "if_else", "can"]


def test_gates_without_qubits_and_with_three():
    circuit = QuantumCircuit(3)
    circuit.append(GlobalPhaseGate(0.8), [])
    circuit.ccx(0, 1, 2)
    circuit.swap(0, 2)
    assert error(absorb_swaps(circuit), circuit) < 1e-12


def test_rejects_unbound_parameters():
    circuit = QuantumCircuit(2)
    circuit.rzz(Parameter("θ"), 0, 1)
    with pytest.raises(ValueError, match="unbound parameters"):
        absorb_swaps(circuit)


def test_routed_circuit_keeps_its_layout():
    circuit = synth_qft_full(5, do_swaps=False)
    edges = CouplingMap.from_line(5)
    routed = transpile(circuit, coupling_map=edges, basis_gates=["u", "cp", "swap"], seed_transpiler=3)
    result = absorb_swaps(routed)
    assert Operator.from_circuit(result).equiv(Operator(circuit))
    allowed = {tuple(sorted(edge)) for edge in edges.get_edges()}
    assert set(pairs(result)) <= allowed
    assert len(pairs(result)) < len(pairs(rebase_to_canonical(routed))) < len(pairs(routed))
