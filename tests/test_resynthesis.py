"""Resynthesis of the blocks of gates on three qubits of a circuit."""

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, CZGate, RZZGate
from qiskit.quantum_info import Operator, random_unitary
from qiskit.transpiler import CouplingMap, PassManager, passes
from qiskit.transpiler.exceptions import TranspilerError

from cartanq.gates import BGate, CanonicalGate, SQiSWGate
from cartanq.transforms.optimize import ResynthesizeBlocks, resynthesize_blocks
from cartanq.transforms.rebase import (
    BSynthesis,
    CXSynthesis,
    CZSynthesis,
    GenericTwoQubitSynthesis,
    SQiSWSynthesis,
    rebase,
    rebase_to_b,
    rebase_to_canonical,
    rebase_to_cx,
    rebase_to_cz,
    rebase_to_sqisw,
)
from cartanq.utils import circuit_cost


def gates(circuit):
    """The number of two-qubit gates."""
    return sum(len(instruction.qubits) == 2 for instruction in circuit.data)


def pairs(circuit):
    """The pairs of qubits with a two-qubit gate."""
    return {
        tuple(sorted(circuit.find_bit(qubit).index for qubit in instruction.qubits))
        for instruction in circuit.data
        if len(instruction.qubits) == 2
    }


def error(circuit, other):
    return np.abs(Operator(circuit).data - Operator(other).data).max()


def two_toffolis():
    circuit = QuantumCircuit(3)
    circuit.ccx(0, 1, 2)
    circuit.ccx(1, 2, 0)
    return circuit


def test_blocks_become_cheaper_circuits():
    circuit = two_toffolis()
    assert gates(rebase_to_canonical(circuit)) == 10
    result = resynthesize_blocks(circuit)
    assert set(result.count_ops()) == {"can", "u"}
    assert gates(result) == 5
    assert error(result, circuit) < 1e-10


def test_blocks_inside_a_larger_circuit():
    circuit = QuantumCircuit(5, 1, global_phase=0.3)
    circuit.h(0)
    circuit.cx(0, 2)
    circuit.ccx(4, 1, 3)  # qubits out of order
    circuit.ccx(1, 3, 4)
    circuit.cx(0, 2)
    circuit.barrier()
    circuit.ccx(1, 0, 2)
    circuit.ccx(0, 2, 1)
    circuit.cx(3, 4)
    measured = circuit.copy()
    measured.measure(4, 0)
    result = resynthesize_blocks(measured)
    assert result.count_ops()["measure"] == 1 and result.count_ops()["barrier"] == 1
    result.remove_final_measurements()
    assert gates(result) < gates(rebase_to_canonical(circuit)) - 8
    assert error(result, circuit) < 1e-10


def test_a_block_without_a_cheaper_circuit_stays():
    circuit = QuantumCircuit(4)
    circuit.cx(0, 1)
    circuit.h(1)
    circuit.cx(1, 2)
    circuit.rz(0.3, 2)
    circuit.cx(2, 3)
    circuit.cx(1, 2)
    assert resynthesize_blocks(circuit) == rebase_to_canonical(circuit)


@pytest.mark.parametrize(
    ("gate", "synthesis", "rebase_to_gate", "fewer"),
    [
        (CXGate(), CXSynthesis, rebase_to_cx, 7),
        (CZGate(), CZSynthesis, rebase_to_cz, 7),
        (SQiSWGate(), SQiSWSynthesis, rebase_to_sqisw, 10),
        (BGate(), BSynthesis, rebase_to_b, 10),
    ],
)
def test_gate_sets_with_a_synthesis_of_their_own(gate, synthesis, rebase_to_gate, fewer):
    circuit = two_toffolis()
    assert isinstance(ResynthesizeBlocks([gate]).synthesis, synthesis)  # GULPS is not needed
    result = resynthesize_blocks(circuit, [gate])
    assert set(result.count_ops()) == {gate.name, "u"}
    assert result.count_ops()[gate.name] <= fewer < rebase_to_gate(circuit).count_ops()[gate.name]
    assert error(result, circuit) < 1e-10


def test_other_gate_sets():
    pytest.importorskip("gulps")
    circuit = two_toffolis()
    gate_set, costs = [RZZGate(np.pi / 2), SQiSWGate()], [1.0, 0.6]
    assert isinstance(ResynthesizeBlocks(gate_set, costs).synthesis, GenericTwoQubitSynthesis)
    result = resynthesize_blocks(circuit, gate_set, costs)
    assert set(result.count_ops()) <= {"rzz", "sqisw", "u"}

    def cost(circuit):
        counts = circuit.count_ops()
        return counts.get("rzz", 0) + 0.6 * counts.get("sqisw", 0)

    assert cost(result) < cost(rebase(circuit, gate_set, costs))
    assert error(result, circuit) < 1e-10


def test_no_pair_of_qubits_gets_its_first_gate():
    # eight generic gates on the pairs (1, 2) and (2, 3) of four qubits: the circuit of a line
    circuit = QuantumCircuit(4)
    for k in range(8):
        circuit.unitary(random_unitary(4, seed=k), [1, 2] if k % 2 else [2, 3])
    result = resynthesize_blocks(circuit)
    assert pairs(result) == {(1, 2), (2, 3)}
    assert gates(result) < 8
    assert error(result, circuit) < 1e-10
    # with a device that connects the three qubits, the third pair is available
    triangle = CouplingMap([(0, 1), (1, 2), (2, 3), (1, 3)])
    free = resynthesize_blocks(circuit, coupling_map=triangle)
    assert pairs(free) <= {(1, 2), (2, 3), (1, 3)}
    assert gates(free) <= gates(result)
    assert error(free, circuit) < 1e-10
    # and with a line, the device says the same as the circuit
    line = resynthesize_blocks(circuit, coupling_map=CouplingMap.from_line(4))
    assert pairs(line) == {(1, 2), (2, 3)}


def test_cost_decides_what_is_cheaper():
    circuit = two_toffolis()
    rebased = rebase_to_canonical(circuit)
    # nothing is cheaper than gates that are free
    assert resynthesize_blocks(circuit, cost=lambda v: np.zeros(len(v))) == rebased

    def first_coordinate(coordinates):
        return coordinates[..., 0]

    result = resynthesize_blocks(circuit, cost=first_coordinate)
    assert circuit_cost(result, first_coordinate)[0] < circuit_cost(rebased, first_coordinate)[0]
    assert error(result, circuit) < 1e-10


def test_tolerance():
    circuit = QuantumCircuit(3)
    circuit.cx(0, 1)
    circuit.cp(1e-4, 1, 2)
    circuit.cx(0, 1)
    exact = resynthesize_blocks(circuit)
    assert gates(exact) == 3
    assert error(exact, circuit) < 1e-10
    loose = resynthesize_blocks(circuit, tol=1e-6)  # the gates are the identity that closely
    assert gates(loose) == 0
    assert 1e-6 < error(loose, circuit) < 1e-3


def test_pass_synthesizes_equal_blocks_once():
    circuit = QuantumCircuit(6)
    for qubits in ([0, 1, 2], [3, 4, 5]):
        circuit.compose(two_toffolis(), qubits, inplace=True)
    synthesis = ResynthesizeBlocks()
    collect = passes.CollectMultiQBlocks(max_block_size=3)
    result = PassManager([passes.Unroll3qOrMore(), collect, synthesis]).run(circuit)
    assert len(synthesis._synthesized) == 1
    assert result.count_ops()["can"] == 10
    assert error(result, circuit) < 1e-10


def test_rejects_invalid_input():
    with pytest.raises(TranspilerError, match="CollectMultiQBlocks"):
        PassManager([ResynthesizeBlocks()]).run(two_toffolis())
    with pytest.raises(ValueError, match="costs"):
        ResynthesizeBlocks([CXGate()], [0.0])
    with pytest.raises(ValueError, match="free parameters"):
        resynthesize_blocks(two_toffolis(), [RZZGate(Parameter("t"))])


def test_a_free_canonical_gate_is_the_default():
    circuit = two_toffolis()
    free = CanonicalGate(Parameter("x"), Parameter("y"), Parameter("z"))
    assert resynthesize_blocks(circuit, [free]) == resynthesize_blocks(circuit)
