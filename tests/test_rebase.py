import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.library import iSwapGate
from qiskit.circuit.random import random_circuit, random_clifford_circuit
from qiskit.quantum_info import Operator

from cartanq.basics import BGate, CanonicalGate, SQiSWGate
from cartanq.transforms import rebase

REBASES = {
    "canonical": (rebase.rebase_to_canonical, {"u", "can"}),
    "sqisw": (rebase.rebase_to_sqisw, {"u", "sqisw"}),
    "b": (rebase.rebase_to_b, {"u", "b"}),
    "zzphase": (rebase.rebase_to_zzphase, {"u", "rzz"}),
    "custom": (
        lambda qc: rebase.rebase_to_custom(qc, [iSwapGate().power(0.5), iSwapGate()], [0.75, 1.5]),
        {"u", "xx_plus_yy", "iswap"},
    ),
    "tk2": (rebase.rebase_to_tk2, {"u", "can"}),
    "optimize": (rebase.logical_optimize, {"u", "cx"}),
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
def test_normalize_canonical(parameters, expected):
    qc = QuantumCircuit(2)
    qc.append(CanonicalGate(*parameters), [0, 1])
    qc.append(CanonicalGate(0.4, 0, 0), [0, 1])
    result = rebase.normalize_canonical(qc)
    gates = [i.operation.params for i in result.data if i.operation.name == "can"]
    assert np.allclose(gates, [expected, (0.4, 0, 0)], atol=1e-12)  # not merged
    assert_equal(result, qc)
    if parameters == expected:
        assert "u" not in result.count_ops()


@pytest.mark.parametrize("isa, gates", [("cx", {"cx"}), ("stab", {"cx", "iswap"})])
def test_clifford_circuits(isa, gates):
    pytest.importorskip("pytket")
    for seed in range(6):
        qc = random_clifford_circuit(4, 30, seed=seed)
        canonical = rebase.rebase_to_tk2(qc)
        result = rebase.synthesize_clifford_circuit(canonical, isa)
        assert set(result.count_ops()) <= gates | {"sx", "s", "sdg", "z"}
        assert_equal(result, qc)
        if isa == "stab":  # one gate per canonical gate, two for SWAP
            swaps = sum(
                i.operation.name == "can" and np.allclose(i.operation.params, 0.5)
                for i in canonical.data
            )
            ops = result.count_ops()
            assert ops.get("cx", 0) + ops.get("iswap", 0) == canonical.count_ops()["can"] + swaps


@pytest.mark.parametrize("isa", ["cx", "stab"])
@pytest.mark.parametrize("parameters", [(0.5, 0, 0), (0.5, 0.5, 0), (0.5, 0.5, 0.5)])
def test_clifford_canonical_gates(isa, parameters):
    qc = QuantumCircuit(2)
    qc.append(CanonicalGate(*parameters), [1, 0])
    assert_equal(rebase.synthesize_clifford_circuit(qc, isa), qc, atol=1e-12)


def test_clifford_synthesis_rejects_other_gates():
    qc = QuantumCircuit(2)
    qc.append(CanonicalGate(0.4, 0, 0), [0, 1])
    with pytest.raises(ValueError, match="equivalent to CX, iSWAP or SWAP"):
        rebase.synthesize_clifford_circuit(qc)
    qc = QuantumCircuit(1)
    qc.t(0)
    with pytest.raises(ValueError, match="not a Clifford gate"):
        rebase.synthesize_clifford_circuit(qc)
    with pytest.raises(ValueError, match="unknown instruction set"):
        rebase.synthesize_clifford_circuit(qc, "iswap")


def test_conversion_to_tket_and_back():
    pytket = pytest.importorskip("pytket")
    qc = example()
    circuit = rebase.qiskit_to_tket(qc)
    # TKET orders the tensor factors the other way round.
    assert np.allclose(circuit.get_unitary(), Operator(qc.reverse_bits()).data, atol=1e-10)
    assert circuit.n_gates_of_type(pytket.OpType.TK2) == 1
    back = rebase.tket_to_qiskit(circuit)
    assert_equal(back, qc)
    assert back.count_ops()["can"] == 1


@pytest.mark.parametrize("names, control, target", [(("a", "b"), 0, 3), (("z", "c"), 2, 1)])
def test_tket_circuit_with_several_registers(names, control, target):
    pytket = pytest.importorskip("pytket")
    circuit = pytket.Circuit()
    first, second = (circuit.add_q_register(name, 2) for name in names)
    bits = [circuit.add_c_register(name, 2) for name in ("m", "n")]
    circuit.H(first[0]).CX(first[0], second[1])
    qc = rebase.tket_to_qiskit(circuit)
    # TKET sorts the registers by name, whatever the order in which they were added.
    (cx,) = [i for i in qc.data if i.operation.name == "cx"]
    assert [qc.find_bit(q).index for q in cx.qubits] == [control, target]
    assert np.allclose(Operator(qc.reverse_bits()).data, circuit.get_unitary(), atol=1e-10)

    circuit.Measure(first[0], bits[1][1])
    (measure,) = [i for i in rebase.tket_to_qiskit(circuit).data if i.operation.name == "measure"]
    assert qc.find_bit(measure.qubits[0]).index == control
    assert qc.find_bit(measure.clbits[0]).index == 3


def test_tket_circuits_are_accepted_and_not_modified():
    pytket = pytest.importorskip("pytket")
    circuit = pytket.Circuit(2).H(0).CX(0, 1).Rz(0.3, 1).CX(0, 1)
    before = circuit.copy()
    for function in (rebase.rebase_to_tk2, rebase.logical_optimize):
        result = function(circuit)
        assert isinstance(result, pytket.Circuit)
        assert np.allclose(result.get_unitary(), circuit.get_unitary(), atol=1e-10)
    assert circuit == before
    with pytest.raises(TypeError, match="Qiskit or TKET"):
        rebase.rebase_to_tk2("circuit")
