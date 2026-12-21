import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import HGate, RYGate, RZGate, UnitaryGate, XGate, ZGate, iSwapGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.synthesis import synth_qft_full
from qiskit.transpiler import CouplingMap, PassManager
from qiskit.transpiler.passes import Optimize1qGatesDecomposition

from cartanq.basics import CanonicalGate
from cartanq.transforms.mapping import absorb_swaps
from cartanq.transforms.optimize import MergeCommuting, MergeLocals, merge_commuting, merge_locals
from cartanq.transforms.rebase import rebase_to_canonical
from cartanq.utils import qc2mat


def pairs(circuit):
    """Sorted qubit pairs of the two-qubit gates, in order."""
    return [
        tuple(sorted(circuit.find_bit(q).index for q in i.qubits))
        for i in circuit.data
        if len(i.qubits) == 2 and i.operation.name != "barrier"
    ]


def error(circuit, reference):
    return np.abs(qc2mat(circuit) - qc2mat(reference)).max()


def test_neighbors_merge():
    circuit = QuantumCircuit(2, global_phase=0.4)
    circuit.cx(0, 1)
    circuit.ry(0.3, 1)
    circuit.append(UnitaryGate(random_unitary(4, seed=2)), [1, 0])
    result = merge_commuting(circuit)
    assert pairs(result) == [(0, 1)]
    assert error(result, circuit) < 1e-12


def test_a_gate_moves_past_gates_that_commute():
    for later_moves in (True, False):
        # The rotations on (1, 2) and (0, 3) have the axis of the first gate on the shared qubit,
        # not that of the generic gate, or the other way round: only one of the two can move.
        circuit = QuantumCircuit(4)
        gates = [lambda: circuit.rzz(0.7, 0, 1), lambda: circuit.rzz(0.5, 1, 2)]
        gates += [lambda: circuit.rzz(0.3, 0, 3), lambda: circuit.ryy(0.4, 0, 1)]
        for gate in gates if later_moves else gates[::-1]:
            gate()
        assert len(pairs(rebase_to_canonical(circuit))) == 4
        result = merge_commuting(circuit)
        assert sorted(pairs(result)) == [(0, 1), (0, 3), (1, 2)]
        assert error(result, circuit) < 1e-12


def test_two_gates_meet_between_the_gates_that_part_them():
    # Z on qubit 1 lets the first gate pass, X on qubit 0 the last one: neither passes both.
    circuit = QuantumCircuit(4)
    circuit.rzz(0.7, 0, 1)
    circuit.rzz(0.5, 1, 2)
    circuit.rxx(0.3, 0, 3)
    circuit.rxx(0.4, 0, 1)
    result = merge_commuting(circuit)
    assert pairs(result) == [(1, 2), (0, 1), (0, 3)]
    assert error(result, circuit) < 1e-12

    circuit = QuantumCircuit(4)
    circuit.rzz(0.7, 0, 1)
    circuit.rxx(0.3, 0, 3)  # the other order: now each stands in the way of the gate next to it
    circuit.rzz(0.5, 1, 2)
    circuit.rxx(0.4, 0, 1)
    assert len(pairs(merge_commuting(circuit))) == 3  # as gates on disjoint qubits have no order
    circuit.rxx(0.3, 1, 3)
    circuit.rzz(0.7, 0, 1)
    assert len(pairs(merge_commuting(circuit))) == 5


def test_single_qubit_gates_only_turn_the_axes():
    locals_ = ((ZGate(), 2), (RZGate(0.4), 2), (XGate(), 2), (HGate(), 3), (RYGate(0.4), 3))
    for local, count in locals_:
        circuit = QuantumCircuit(3)
        circuit.cp(0.7, 0, 1)
        circuit.append(local, [1])
        circuit.cp(0.5, 1, 2)
        circuit.append(local.inverse(), [1])
        circuit.ry(0.9, 0)
        circuit.cp(0.2, 0, 1)
        result = merge_commuting(circuit)
        assert len(pairs(result)) == count, local.name
        assert error(result, circuit) < 1e-12
    circuit = QuantumCircuit(3)  # turned on one side only, the gate still lets the other one pass
    circuit.cp(0.7, 0, 1)
    circuit.h(1)
    circuit.cp(0.5, 1, 2)
    circuit.cp(0.2, 0, 1)
    result = merge_commuting(circuit)
    assert pairs(result) == [(0, 1), (1, 2)]
    assert error(result, circuit) < 1e-12
    circuit = QuantumCircuit(3)  # the Hadamard gates turn Z into X and back
    circuit.cx(0, 1)
    circuit.h(1)
    circuit.cz(2, 1)
    circuit.h(1)
    circuit.cx(0, 1)
    result = merge_commuting(circuit)
    assert pairs(result) == [(1, 2)]
    assert error(result, circuit) < 1e-12


def test_gates_that_are_not_rotations_stay():
    circuit = QuantumCircuit(3)
    circuit.rzz(0.7, 0, 1)
    circuit.append(CanonicalGate(0.4, 0.3, 0.0), [1, 2])
    circuit.rzz(0.5, 0, 1)
    assert len(pairs(merge_commuting(circuit))) == 3


def test_includes_what_absorb_swaps_merges():
    circuit = synth_qft_full(6, do_swaps=False)
    edges = CouplingMap.from_line(6)
    routed = transpile(
        circuit, coupling_map=edges, basis_gates=["u", "cp", "swap"], seed_transpiler=3
    )
    result = merge_commuting(routed)
    absorbed, adjacent = absorb_swaps(routed), rebase_to_canonical(routed)
    assert len(pairs(result)) <= len(pairs(absorbed)) < len(pairs(adjacent))
    assert Operator.from_circuit(result).equiv(Operator(circuit))
    assert set(pairs(result)) <= {tuple(sorted(edge)) for edge in edges.get_edges()}


def test_random_circuits():
    rng = np.random.default_rng(11)
    saved = 0
    for _ in range(60):
        n = int(rng.integers(3, 6))
        circuit = QuantumCircuit(n, global_phase=rng.uniform(0, 6))
        for _ in range(int(rng.integers(5, 30))):
            a, b = (int(q) for q in rng.permutation(n)[:2])
            kind = rng.integers(9)
            if kind < 3:
                circuit.cp(rng.choice([np.pi / 2, np.pi / 4, 0.3, 1e-5]), a, b)
            elif kind == 3:
                circuit.cx(a, b)
            elif kind == 4:
                circuit.swap(a, b)
            elif kind == 5:
                circuit.rxx(0.4, a, b)
            elif kind == 6:
                circuit.h(a)
            elif kind == 7:
                circuit.rz(rng.uniform(0, 6), a)
            else:
                circuit.append(UnitaryGate(random_unitary(4, seed=rng)), [a, b])
        result = merge_commuting(circuit)
        absorbed = absorb_swaps(circuit)
        assert error(result, circuit) < 1e-11
        assert len(pairs(result)) <= len(pairs(absorbed))
        assert set(pairs(result)) <= set(pairs(circuit))
        assert set(result.count_ops()) <= {"u", "can"}
        saved += len(pairs(absorbed)) - len(pairs(result))
    assert saved > 0


def test_nothing_moves_past_other_operations():
    circuit = QuantumCircuit(3, 1)
    circuit.cp(0.7, 0, 1)
    circuit.barrier(1)
    circuit.cp(0.2, 0, 1)
    circuit.measure(1, 0)
    circuit.cp(0.3, 0, 1)
    circuit.ccx(0, 1, 2)
    circuit.cp(0.4, 0, 1)
    result = PassManager([MergeCommuting()]).run(circuit)
    names = [i.operation.name for i in result.data]
    assert names == ["unitary", "barrier", "unitary", "measure", "unitary", "ccx", "unitary"]


def test_rejects_unbound_parameters():
    circuit = QuantumCircuit(2)
    circuit.rzz(Parameter("θ"), 0, 1)
    with pytest.raises(ValueError, match="unbound parameters"):
        merge_commuting(circuit)


def locals_(circuit):
    """Number of single-qubit gates."""
    return sum(len(i.qubits) == 1 and i.operation.name != "barrier" for i in circuit.data)


def two_qubit_gates(circuit):
    """For every qubit its two-qubit gates in order: name, parameters and qubits."""
    wires = [[] for _ in circuit.qubits]
    for i in circuit.data:
        if len(i.qubits) == 2:
            qubits = tuple(circuit.find_bit(q).index for q in i.qubits)
            params = i.operation.params
            key = tuple(np.round(np.asarray(params[0] if i.operation.name == "unitary" else params,
                                            dtype=complex).ravel(), 9))
            for q in qubits:
                wires[q].append((i.operation.name, key, qubits))
    return wires


def test_rotations_about_the_axis_of_a_gate_pass():
    for name, local in (("rxx", "rx"), ("rzz", "rz"), ("cp", "rz"), ("ryy", "ry")):
        circuit = QuantumCircuit(2)
        getattr(circuit, local)(0.3, 0)
        getattr(circuit, local)(1.1, 1)
        getattr(circuit, name)(0.7, 0, 1)
        getattr(circuit, local)(-0.3, 0)
        getattr(circuit, local)(-1.1, 1)
        result = merge_locals(circuit)
        assert locals_(result) == 0, name
        assert error(result, circuit) < 1e-12
    circuit = QuantumCircuit(2)  # another axis does not
    circuit.rz(0.3, 0)
    circuit.rxx(0.7, 0, 1)
    circuit.rz(-0.3, 0)
    assert locals_(merge_locals(circuit)) == 2


def test_pauli_gates_pass_cx_as_other_pauli_gates():
    circuit = QuantumCircuit(2)
    circuit.z(1)
    circuit.x(0)
    circuit.cx(0, 1)
    circuit.z(0)
    circuit.z(1)
    circuit.x(0)
    circuit.x(1)
    result = merge_locals(circuit)
    assert dict(result.count_ops()) == {"cx": 1}
    assert error(result, circuit) < 1e-12


def test_gates_change_the_qubit_at_swap_and_iswap():
    circuit = QuantumCircuit(2)
    circuit.h(0)
    circuit.rz(0.4, 1)
    circuit.swap(0, 1)
    circuit.rz(-0.4, 0)
    circuit.h(1)
    circuit.rz(0.9, 1)
    circuit.iswap(0, 1)
    circuit.rz(-0.9, 0)
    result = merge_locals(circuit)
    assert dict(result.count_ops()) == {"swap": 1, "iswap": 1}
    assert error(result, circuit) < 1e-12
    circuit = QuantumCircuit(2)  # at an iSWAP only rotations about Z
    circuit.rx(0.9, 1)
    circuit.append(iSwapGate(), [0, 1])
    circuit.rx(-0.9, 0)
    assert locals_(merge_locals(circuit)) == 2


def test_only_pauli_pairs_pass_a_generic_gate():
    gate = CanonicalGate(0.4, 0.25, 0.1)
    for pauli in "xyz":
        circuit = QuantumCircuit(2)
        getattr(circuit, pauli)([0, 1])
        circuit.append(gate, [0, 1])
        getattr(circuit, pauli)([0, 1])
        result = merge_locals(circuit)
        assert dict(result.count_ops()) == {"can": 1}
        assert error(result, circuit) < 1e-12
    for local in ("x", "h", "s"):
        circuit = QuantumCircuit(2)
        getattr(circuit, local)(0)
        circuit.append(gate, [0, 1])
        getattr(circuit, local)(0)
        assert locals_(merge_locals(circuit)) == 2, local


def test_single_qubit_gates_behind_canonical_synthesis():
    circuit = QuantumCircuit(4)  # only the Hadamard gates around the CX gates are in the way
    circuit.h([1, 2])
    circuit.cx(2, 3)
    circuit.cx(1, 2)
    circuit.cx(0, 1)
    circuit.h(range(4))
    rebased = rebase_to_canonical(circuit)
    result = merge_locals(rebased)
    assert (locals_(rebased), locals_(result)) == (10, 6)
    assert two_qubit_gates(result) == two_qubit_gates(rebased)
    assert error(result, circuit) < 1e-12


def test_merge_locals_on_random_circuits():
    rng = np.random.default_rng(5)
    saved = 0
    for _ in range(60):
        n = int(rng.integers(2, 6))
        circuit = QuantumCircuit(n, global_phase=rng.uniform(0, 6))
        for _ in range(int(rng.integers(4, 30))):
            a, b = (int(q) for q in rng.permutation(n)[:2])
            kind = rng.integers(11)
            if kind < 2:
                circuit.cx(a, b)
            elif kind == 2:
                circuit.cp(rng.choice([np.pi / 2, np.pi / 4, 0.3]), a, b)
            elif kind == 3:
                circuit.swap(a, b)
            elif kind == 4:
                circuit.iswap(a, b)
            elif kind == 5:
                circuit.rxx(0.4, a, b)
            elif kind == 6:
                circuit.h(a)
            elif kind == 7:
                circuit.rz(rng.uniform(0, 6), a)
            elif kind == 8:
                circuit.rx(rng.uniform(0, 6), a)
            elif kind == 9:
                getattr(circuit, str(rng.choice(["x", "z", "s", "t"])))(a)
            else:
                circuit.append(UnitaryGate(random_unitary(4, seed=rng)), [a, b])
        for base in (circuit, rebase_to_canonical(circuit), merge_commuting(circuit)):
            merged = PassManager([Optimize1qGatesDecomposition(basis=["u"])]).run(base)
            result = merge_locals(base)
            assert error(result, circuit) < 1e-11
            assert two_qubit_gates(result) == two_qubit_gates(base)
            assert locals_(result) <= locals_(merged)
            saved += locals_(merged) - locals_(result)
    assert saved > 0


def test_single_qubit_gates_do_not_pass_other_operations():
    theta = Parameter("θ")
    circuit = QuantumCircuit(3, 1)
    circuit.rx(0.3, 0)
    circuit.barrier(0)
    circuit.rxx(0.7, 0, 1)
    circuit.rx(theta, 0)
    circuit.rxx(0.2, 0, 1)
    circuit.rx(-0.3, 0)
    circuit.measure(0, 0)
    circuit.rx(0.5, 1)
    circuit.ccx(0, 1, 2)
    circuit.rx(-0.5, 1)
    result = PassManager([MergeLocals()]).run(circuit)
    on_first = [i for i in result.data if result.qubits[0] in i.qubits]
    names = [i.operation.name for i in on_first]
    assert names == ["unitary", "barrier", "rxx", "rx", "rxx", "unitary", "measure", "ccx"]
    assert result.count_ops()["unitary"] == 4
