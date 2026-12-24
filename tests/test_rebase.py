import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit import Parameter
from qiskit.circuit.library import (
    CXGate,
    CZGate,
    RZGate,
    RZZGate,
    SXGate,
    UGate,
    XGate,
    iSwapGate,
)
from qiskit.circuit.random import random_circuit, random_clifford_circuit
from qiskit.quantum_info import Operator
from qiskit.synthesis import synth_qft_full
from qiskit.transpiler import CouplingMap, InstructionProperties, PassManager, Target, passes
from qiskit.transpiler.exceptions import TranspilerError

from cartanq.gates import BGate, CanonicalGate, SQiSWGate
from cartanq.synthesis import SynthesisCost
from cartanq.transforms import rebase
from cartanq.transforms._common import StableAngles
from cartanq.transforms.mapping import map_to_target
from cartanq.transforms.optimize import logical_optimize
from cartanq.utils import circuit_cost

#: A target with the same gates on all qubits: a circuit need not be mapped for it.
ANYWHERE = Target.from_configuration(["u", "sqisw"], custom_name_mapping={"sqisw": SQiSWGate()})
REBASES = {
    "canonical": (rebase.rebase_to_canonical, {"u", "can"}),
    "cx": (rebase.rebase_to_cx, {"u", "cx"}),
    "cz": (rebase.rebase_to_cz, {"u", "cz"}),
    "sqisw": (rebase.rebase_to_sqisw, {"u", "sqisw"}),
    "b": (rebase.rebase_to_b, {"u", "b"}),
    "zzphase": (rebase.rebase_to_zzphase, {"u", "rzz"}),
    "custom": (
        lambda circuit: rebase.rebase(circuit, [iSwapGate().power(0.5), iSwapGate()], [0.75, 1.5]),
        {"u", "xx_plus_yy", "iswap"},
    ),
    "target": (lambda circuit: rebase.rebase_to_target(circuit, ANYWHERE), {"u", "sqisw"}),
    # logical_optimize may leave SWAP gates at the end, see test_logical_optimize_exchanges_qubits_only_if_allowed
    "tk2": (lambda circuit: logical_optimize(circuit, synthesize_tk2=True), {"u", "can", "swap"}),
    "optimize": (logical_optimize, {"u", "cx", "swap"}),
}


@pytest.fixture(params=REBASES)
def transform(request):
    if request.param == "custom":
        pytest.importorskip("gulps")
    if request.param in ("tk2", "optimize"):
        pytest.importorskip("pytket")
    return REBASES[request.param]


def assert_equal(a, b, atol=1e-10):
    """The circuits have the same matrix, including the global phase."""
    assert np.allclose(Operator(a).data, Operator(b).data, rtol=0, atol=atol)


def example():
    """Several registers, our own gates, both orientations, a three-qubit gate, a global phase."""
    a, b = QuantumRegister(1, "a"), QuantumRegister(3, "b")
    qc = QuantumCircuit(b, a, global_phase=0.7)
    qc.h(0)
    qc.cx(a[0], b[1])
    qc.append(CanonicalGate(0.4, 0.3, -0.2), [b[2], a[0]])
    qc.t(b[1])
    qc.append(SQiSWGate(), [1, 2])
    qc.append(BGate(), [3, 0])
    qc.cx(b[0], b[1])
    qc.ccx(0, 1, 3)
    qc.swap(2, 3)
    return qc


def test_keeps_the_layout_of_a_routed_circuit(transform):
    circuit = synth_qft_full(5, do_swaps=False)
    routed = transpile(
        circuit,
        coupling_map=CouplingMap.from_line(5),
        basis_gates=["u", "cp", "swap"],
        seed_transpiler=3,
    )
    assert routed.layout.routing_permutation() != list(range(5))
    assert Operator.from_circuit(transform[0](routed)).equiv(Operator(circuit))


def test_keeps_the_unitary(transform):
    rebase_circuit, basis = transform
    for qc in (example(), *(random_circuit(4, 8, max_operands=3, seed=s) for s in range(3))):
        result = rebase_circuit(qc)
        assert set(result.count_ops()) <= basis
        assert_equal(result, qc)


def test_without_two_qubit_gates(transform):
    qc = QuantumCircuit(3, global_phase=0.3)
    qc.h(0)
    qc.t(2)
    assert_equal(transform[0](qc), qc)


def test_cancelling_gates_disappear(transform):
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cx(0, 1)
    assert len(transform[0](qc).data) == 0


def test_keeps_measurements_and_barriers(transform):
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.cx(1, 2)
    qc.measure([0, 1, 2], [2, 0, 1])
    rebase_circuit, basis = transform
    result = rebase_circuit(qc)
    assert set(result.count_ops()) <= basis | {"measure", "barrier"}
    measured = {
        result.find_bit(i.qubits[0]).index: result.find_bit(i.clbits[0]).index
        for i in result.data
        if i.operation.name == "measure"
    }
    assert measured == {0: 2, 1: 0, 2: 1}


def test_rejects_unbound_parameters(transform):
    qc = QuantumCircuit(2)
    qc.rzz(Parameter("t"), 0, 1)
    with pytest.raises(ValueError, match="unbound parameters"):
        transform[0](qc)


@pytest.mark.parametrize(
    "parameters, expected",
    [
        ((0.5, 0.2, -0.1), (0.5, 0.2, 0.1)),
        ((0.9, -0.3, 1.2), (0.3, 0.2, 0.1)),
        ((0.3, 0.2, -0.1), (0.3, 0.2, -0.1)),
    ],
)
def test_canonical_synthesis_moves_gates_into_the_weyl_chamber(parameters, expected):
    qc = QuantumCircuit(2)
    qc.append(CanonicalGate(*parameters), [0, 1])
    qc.append(CanonicalGate(0.4, 0, 0), [0, 1])
    result = PassManager(rebase.CanonicalSynthesis()).run(qc)
    gates = [i.operation.params for i in result.data if i.operation.name == "can"]
    assert np.allclose(gates, [expected, (0.4, 0, 0)], atol=1e-12)  # not merged
    assert_equal(result, qc)
    if parameters == expected:
        assert "u" not in result.count_ops()


@pytest.mark.parametrize("source", ["canonical", "tk2"])
@pytest.mark.parametrize("isa, gates", [("cx", {"cx"}), ("stab", {"cx", "iswap"})])
def test_clifford_circuits(isa, gates, source):
    """Both ways to canonical gates leave Clifford single-qubit gates in a Clifford circuit."""
    if source == "tk2":
        pytest.importorskip("pytket")
    for seed in range(6):
        qc = random_clifford_circuit(4, 30, seed=seed)
        canonical = REBASES[source][0](qc)
        result = rebase.rebase_to_clifford(canonical, isa)
        assert set(result.count_ops()) <= gates | {"sx", "s", "sdg", "z"}
        assert_equal(result, qc)
        if isa == "stab":  # one gate per canonical gate, two for SWAP
            swaps = sum(i.operation.name == "can" and np.allclose(i.operation.params, 0.5) for i in canonical.data)
            ops = result.count_ops()
            assert ops.get("cx", 0) + ops.get("iswap", 0) == canonical.count_ops()["can"] + swaps


@pytest.mark.parametrize("isa", ["cx", "stab"])
@pytest.mark.parametrize("parameters", [(0.5, 0, 0), (0.5, 0.5, 0), (0.5, 0.5, 0.5)])
def test_clifford_canonical_gates(isa, parameters):
    qc = QuantumCircuit(2)
    qc.append(CanonicalGate(*parameters), [1, 0])
    assert_equal(rebase.rebase_to_clifford(qc, isa), qc, atol=1e-12)


def test_clifford_synthesis_rejects_other_gates():
    qc = QuantumCircuit(2)
    qc.append(CanonicalGate(0.4, 0, 0), [0, 1])
    with pytest.raises(ValueError, match="equivalent to CX, iSWAP or SWAP"):
        rebase.rebase_to_clifford(qc)
    qc = QuantumCircuit(1)
    qc.t(0)
    with pytest.raises(ValueError, match="not a Clifford gate"):
        rebase.rebase_to_clifford(qc)
    with pytest.raises(ValueError, match="unknown instruction set"):
        rebase.rebase_to_clifford(qc, "iswap")


def test_logical_optimize_exchanges_qubits_only_if_allowed():
    pytest.importorskip("pytket")
    for qc in (example(), *(random_circuit(4, 8, max_operands=3, seed=s) for s in range(3))):
        for synthesize_tk2, two_qubit_gate in ((False, "cx"), (True, "can")):
            result = logical_optimize(qc, synthesize_tk2=synthesize_tk2, allow_swaps=False)
            assert set(result.count_ops()) <= {"u", two_qubit_gate}
            assert_equal(result, qc)
            # by default, what remains of the exchanges are SWAP gates with no other gate behind them
            swapped = set()
            for gate in logical_optimize(qc, synthesize_tk2=synthesize_tk2).data:
                if gate.operation.name == "swap":
                    swapped.update(gate.qubits)
                else:
                    assert swapped.isdisjoint(gate.qubits)


def test_tket_circuits_are_accepted_and_not_modified():
    pytket = pytest.importorskip("pytket")
    circuit = pytket.Circuit(2).H(0).CX(0, 1).Rz(0.3, 1).CX(0, 1)
    before = circuit.copy()
    for synthesize_tk2, two_qubit_gate in ((False, pytket.OpType.CX), (True, pytket.OpType.TK2)):
        result = logical_optimize(circuit, synthesize_tk2=synthesize_tk2)
        assert isinstance(result, pytket.Circuit)
        assert {c.op.type for c in result if c.op.n_qubits == 2} == {two_qubit_gate}
        assert np.allclose(result.get_unitary(), circuit.get_unitary(), atol=1e-10)
    assert circuit == before
    with pytest.raises(TypeError, match="Qiskit or TKET"):
        logical_optimize("circuit")


ABC = [Parameter(name) for name in "abc"]
RZZ = {f"rzz_{k}": (RZZGate(np.pi / n), cost) for k, (n, cost) in enumerate([(6, 1 / 3), (4, 1 / 2), (2, 1.0)])}
#: Two-qubit gates of a device by their names in its target, with their durations.
TARGET_GATES = {
    "cx": {"cx": (CXGate(), 1.0)},
    "cz": {"cz": (CZGate(), 1.0)},
    "sqisw": {"sqisw": (SQiSWGate(), 0.75)},
    "b": {"berkeley": (BGate(), 1.0)},
    "stab": {"cx": (CXGate(), 1.0), "iswap": (iSwapGate(), 1.5)},
    "zzphase": RZZ,
    "het": {**RZZ, "sqisw": (SQiSWGate(), 0.75), "iswap": (iSwapGate(), 1.5)},
    "can": {"can_0": (CanonicalGate(*ABC), None)},
}
OWN_SYNTHESIS = {"cx", "cz", "sqisw", "b", "can"}  # the other gate sets need GULPS


def make_target(gates, edges, single=(UGate(*ABC),)):
    """A device with the two-qubit gates ``name: (gate, duration)`` on all ``edges``."""
    size = max(max(edge) for edge in edges) + 1
    target = Target(num_qubits=size)
    for gate in single:
        target.add_instruction(gate, {(qubit,): None for qubit in range(size)})
    for name, (gate, duration) in gates.items():
        properties = InstructionProperties(duration=duration)
        target.add_instruction(gate, dict.fromkeys(edges, properties), name=name)
    return target


def in_basis(circuit, target):
    """Whether Qiskit finds every gate of the circuit in the target, on its qubits."""
    manager = PassManager([passes.GatesInBasis(target=target)])
    manager.run(circuit)
    return manager.property_set["all_gates_in_basis"]


def two_qubit_gates(circuit):
    """Names and qubits of the two-qubit gates."""
    return [
        (i.operation.name, tuple(circuit.find_bit(qubit).index for qubit in i.qubits))
        for i in circuit.data
        if len(i.qubits) == 2
    ]


@pytest.mark.parametrize("name", TARGET_GATES)
def test_rebase_to_target_after_mapping(name):
    if name not in OWN_SYNTHESIS:
        pytest.importorskip("gulps")
    gates = TARGET_GATES[name]
    target = make_target(gates, CouplingMap.from_line(5).get_edges())
    circuit = synth_qft_full(5, do_swaps=False)
    cost = SynthesisCost([CXGate()], [1.0]) if name == "can" else None  # no durations to go by
    mapped = map_to_target(circuit, target, cost=cost, seed=0, layout_trials=5)
    result = rebase.rebase_to_target(mapped, target)
    assert in_basis(result, target)
    assert Operator.from_circuit(result).equiv(Operator(circuit))
    if name != "can":  # the blocks cost what SynthesisCost says without synthesizing them
        spent = sum(gates[gate][1] for gate, _ in two_qubit_gates(result))
        expected = SynthesisCost.from_target(target, (0, 1))
        blocks = rebase.rebase_to_canonical(mapped)
        assert spent == pytest.approx(circuit_cost(blocks, expected)[0])


@pytest.mark.parametrize("cx, sqisw", [((0, 1), (2, 1)), ((1, 0), (1, 2))])
def test_rebase_to_target_follows_pairs_and_directions(cx, sqisw):
    target = Target(num_qubits=3)
    target.add_instruction(UGate(*ABC), {(qubit,): None for qubit in range(3)})
    target.add_instruction(CXGate(), {cx: None})  # unlike √iSWAP, CX changes with its direction
    target.add_instruction(SQiSWGate(), {sqisw: None})
    circuit = QuantumCircuit(3, global_phase=0.4)
    circuit.cx(0, 1)
    circuit.rzz(0.3, 1, 2)
    circuit.append(CanonicalGate(0.4, 0.3, -0.2), [1, 0])
    circuit.h(1)
    circuit.swap(2, 1)
    circuit.cx(1, 0)
    result = rebase.rebase_to_target(circuit, target)
    assert set(two_qubit_gates(result)) == {("cx", cx), ("sqisw", sqisw)}
    assert set(result.count_ops()) == {"u", "cx", "sqisw"}
    assert in_basis(result, target)
    assert_equal(result, circuit)


def test_rebase_to_target_uses_the_single_qubit_gates_of_the_target():
    circuit = QuantumCircuit(2, global_phase=0.2)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.t(1)
    circuit.append(CanonicalGate(0.4, 0.3, -0.2), [1, 0])
    gates, edges = TARGET_GATES["sqisw"], [(0, 1), (1, 0)]
    native = make_target(gates, edges, single=(RZGate(ABC[0]), SXGate(), XGate()))
    result = rebase.rebase_to_target(circuit, native)
    assert {"rz", "sx", "sqisw"} <= set(result.count_ops()) <= {"rz", "sx", "x", "sqisw"}
    assert in_basis(result, native)
    assert_equal(result, circuit)
    bare = make_target(gates, edges, single=())  # Qiskit's pass fails on such a target
    result = rebase.rebase_to_target(circuit, bare)
    assert set(result.count_ops()) == {"u", "sqisw"}
    assert_equal(result, circuit)


def test_rebase_to_target_rejects_pairs_without_usable_gates():
    circuit = QuantumCircuit(3)
    circuit.cx(0, 2)
    target = make_target(TARGET_GATES["sqisw"], [(0, 1), (1, 2)])
    with pytest.raises(TranspilerError, match=r"on qubits \(0, 2\).*mapped first"):
        rebase.rebase_to_target(circuit, target)
    for gate in (RZZGate(ABC[0]), CanonicalGate(ABC[0], ABC[1], 0)):  # not every gate in one
        target = make_target({"partial": (gate, None)}, [(0, 2)])
        with pytest.raises(TranspilerError, match="neither"):
            rebase.rebase_to_target(circuit, target)


def test_single_qubit_gates_get_stable_angles():
    """What a gate does not determine is fixed by convention, not by round-off."""
    qc = QuantumCircuit(2, global_phase=0.2)
    qc.u(0.0, 0.4, 0.5, 0)  # only phi + lam matters
    qc.u(np.pi, 0.4, 0.5, 1)  # only phi - lam matters
    qc.cx(0, 1)
    qc.u(1.3e-16, -2.4, 2.4, 0)  # the identity; Qiskit keeps such a gate
    qc.u(1.0, -np.pi, 4.0, 1)
    theta = Parameter("theta")
    qc.u(theta, 0.0, 7.0, 0)
    result = PassManager([StableAngles()]).run(qc)
    assert result.count_ops() == {"u": 4, "cx": 1}
    first, second = (
        [i.operation.params for i in result.data if i.operation.name == "u" and i.qubits[0] == qubit]
        for qubit in result.qubits
    )
    assert first[0] == pytest.approx([0.0, 0.0, 0.9])
    assert first[1] == [theta, 0.0, 7.0]
    assert second[0] == pytest.approx([np.pi, -0.1, 0.0])
    assert second[1] == pytest.approx([1.0, np.pi, 4.0 - 2 * np.pi])
    bound = {theta: 0.6}
    assert_equal(result.assign_parameters(bound), qc.assign_parameters(bound))


def test_rebase_leaves_no_trivial_single_qubit_gates(transform):
    qc = QuantumCircuit(3)
    for a, b in ((0, 1), (1, 2), (0, 1), (0, 2)):
        qc.swap(a, b)
        qc.cz(a, b)
        qc.iswap(a, b)
    for instruction in transform[0](qc).data:
        if instruction.operation.name == "u":
            matrix = instruction.operation.to_matrix()
            assert not np.allclose(matrix, matrix[0, 0] * np.eye(2), atol=1e-9)


def test_rebase_takes_the_fewest_gates_without_costs():
    pytest.importorskip("gulps")
    qc = QuantumCircuit(2)
    qc.iswap(0, 1)
    result = rebase.rebase(qc, [iSwapGate().power(0.5), iSwapGate()])
    assert result.num_nonlocal_gates() == 1
    assert_equal(result, qc)
