import copy
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm2, qasm3
from qiskit.circuit import Parameter
from qiskit.circuit.library import CXGate, CZGate, HGate, RGate, SGate, SwapGate, UGate, iSwapGate
from qiskit.quantum_info import Operator
from qiskit.synthesis import synth_qft_full
from qiskit.transpiler import CouplingMap, PassManager, Target
from qiskit.transpiler.exceptions import TranspilerError

import cartanq
from cartanq.gates import AshNGate, CanonicalGate
from cartanq.linalg import I2, SWAP, X, Y, Z, random_unitary
from cartanq.pulse import pmw_pulses
from cartanq.pulse.pmw import _pulses_up_to_rotation
from cartanq.transforms.lowering import AshNLowering, PMWLowering, _passing, lower_to_ashn
from cartanq.transforms.mapping import map_to_target
from conftest import round_off

HALF_PI = math.pi / 2
XY = cartanq.xy_coupling(1.0)
#: A coupling with single-qubit terms that is not the same on its two qubits.
LOPSIDED = np.kron(X, X) + 0.4 * np.kron(Y, Y) + 0.3 * np.kron(X, Z) + 0.2 * np.kron(Z, I2)


def some_circuit(rng):
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cp(0.7, 2, 1)
    qc.unitary(random_unitary(4, rng), [2, 0])
    qc.rz(0.3, 1)
    qc.swap(1, 2)
    qc.unitary(random_unitary(4, rng), [0, 1])
    qc.ry(1.1, 2)
    return qc


def same(a, b):
    """Whether two circuits are the same unitary, global phase included."""
    return np.allclose(Operator(a).data, Operator(b).data, atol=1e-8)


def product(pulses):
    matrix = np.eye(2, dtype=complex)
    for angle, phase in pulses:
        matrix = RGate(angle, phase).to_matrix() @ matrix
    return matrix


def count(circuit, name="r"):
    return circuit.count_ops().get(name, 0)


def lower_single(circuit, **options):
    return PassManager([PMWLowering(**options)]).run(circuit)


def rz_gates_are_changes_of_the_frame(circuit):
    """Whether only barriers and measurements are behind every ``rz`` gate on its qubit."""
    last = {}
    for position, gate in enumerate(circuit.data):
        if gate.operation.name not in ("barrier", "measure"):
            last.update(dict.fromkeys(gate.qubits, position))
    return all(
        last[gate.qubits[0]] == position
        for position, gate in enumerate(circuit.data)
        if gate.operation.name == "rz"
    )


# --- AshNGate ------------------------------------------------------------------------------


@pytest.mark.parametrize("coupling", [XY, (1.0, 0.6, -0.3), LOPSIDED], ids=["XY", "generic", "lopsided"])
def test_ashn_gate_is_the_evolution_of_its_pulse(coupling, rng):
    target = random_unitary(4, rng)
    pulse = cartanq.AshN(coupling).implement(target)
    gate = AshNGate(pulse)
    assert (gate.name, gate.num_qubits) == ("ashn", 2)
    assert gate.params == [pulse.tau]

    # The first qubit of the gate is the first tensor factor of the pulse, in either order.
    for qubits in ([0, 1], [1, 0]):
        qc = QuantumCircuit(2, global_phase=np.angle(pulse.global_phase))
        qc.unitary(pulse.b1, qubits[0])
        qc.unitary(pulse.b2, qubits[1])
        qc.append(gate, qubits)
        qc.unitary(pulse.a1, qubits[0])
        qc.unitary(pulse.a2, qubits[1])
        expected = target if qubits == [1, 0] else SWAP @ target @ SWAP
        assert np.allclose(Operator(qc).data, expected, atol=1e-8)

    bare = QuantumCircuit(2)
    bare.append(gate, [0, 1])
    assert np.allclose(Operator(bare).data, SWAP @ pulse.evolution() @ SWAP)
    assert np.allclose(Operator(bare.decompose()).data, Operator(bare).data)


def test_ashn_gates_are_equal_if_their_pulses_are(rng):
    scheme = cartanq.AshN(XY)
    target = random_unitary(4, rng)
    gate = AshNGate(scheme.implement(target))
    assert gate == AshNGate(scheme.implement(target))
    assert gate != AshNGate(scheme.implement(random_unitary(4, rng)))
    assert gate != AshNGate(cartanq.AshN((1.0, 0.6, -0.3)).implement(target))
    assert gate != CanonicalGate(0.5, 0, 0)

    qc = QuantumCircuit(2)
    qc.append(gate, [0, 1])
    assert copy.deepcopy(qc) == qc
    assert qc.copy().data[0].operation.pulse is gate.pulse


def test_drawings_show_tau_only():
    scheme = cartanq.AshN(XY)
    cx = AshNGate(scheme.implement(cartanq.canonical_unitary(math.pi / 4, 0, 0)))
    swap = AshNGate(scheme.implement(SWAP))
    qc = QuantumCircuit(2)
    qc.append(cx, [0, 1])
    qc.append(swap, [1, 0])

    text = str(qc.draw("text"))
    assert "Ashn(π/2)" in text and "Ashn(3π/4)" in text
    assert "0.96825" not in text and "1.0541" not in text
    latex = qc.draw("latex_source")
    assert r"\mathrm{Ashn}\,(\mathrm{\frac{\pi}{2}})" in latex and "0.9682" not in latex

    # tau is the only parameter, so OpenQASM calls the gates with it alone.
    for gate in (cx, swap, *(instruction.operation for instruction in qc.data)):
        assert gate.params == [gate.pulse.tau]
    assert "(pi/2) q[0],q[1];" in qasm2.dumps(qc)
    assert "(pi/2) q[0], q[1];" in qasm3.dumps(qc)


# --- single-qubit gates as microwave pulses ------------------------------------------------


def test_three_pulses_make_any_single_qubit_gate(rng):
    for _ in range(300):
        unitary = random_unitary(2, rng)
        pulses, phase = pmw_pulses(unitary)
        assert [angle for angle, _ in pulses] == [HALF_PI, math.pi, HALF_PI]
        assert np.allclose(np.exp(1j * phase) * product(pulses), unitary, atol=1e-12)

        pulses, phase = pmw_pulses(unitary, pi_pulse=False)
        assert [angle for angle, _ in pulses] == [HALF_PI] * 4
        assert np.allclose(np.exp(1j * phase) * product(pulses), unitary, atol=1e-12)


@pytest.mark.parametrize(
    "unitary, angles",
    [
        (np.eye(2), []),
        (np.exp(0.4j) * np.eye(2), []),
        (X, [math.pi]),
        (1j * Y, [math.pi]),
        (RGate(math.pi, 0.7).to_matrix(), [math.pi]),
        (RGate(HALF_PI, -2.9).to_matrix(), [HALF_PI]),
        (Z, [math.pi, math.pi]),
        (SGate().to_matrix(), [math.pi, math.pi]),
        (UGate(0, 0.2, 0.5).to_matrix(), [math.pi, math.pi]),
        (HGate().to_matrix(), [HALF_PI, math.pi]),
        (UGate(HALF_PI, 0.4, 1.1).to_matrix(), [HALF_PI, math.pi]),
        (UGate(0.9, 0.4, 0.5).to_matrix(), [HALF_PI, HALF_PI]),
        (UGate(0.9, -0.4, -0.5).to_matrix(), [HALF_PI, HALF_PI]),
        (UGate(2.5, 3.0, -0.5).to_matrix(), [HALF_PI, HALF_PI]),
        (RGate(HALF_PI, 1.3).to_matrix() @ RGate(HALF_PI, -0.4).to_matrix(), [HALF_PI, HALF_PI]),
        (RGate(math.pi, 1.3).to_matrix() @ RGate(HALF_PI, -0.4).to_matrix(), [HALF_PI, math.pi]),
        (RGate(HALF_PI, 1.3).to_matrix() @ RGate(math.pi, -0.4).to_matrix(), [HALF_PI, math.pi]),
        (UGate(0.9, 0.4, 0.6).to_matrix(), [HALF_PI, math.pi, HALF_PI]),
    ],
)
def test_gates_that_need_fewer_pulses(unitary, angles):
    pulses, phase = pmw_pulses(unitary)
    assert [angle for angle, _ in pulses] == angles
    assert np.allclose(np.exp(1j * phase) * product(pulses), unitary, atol=1e-12)
    # Phases of π pulses lie in (-π/2, π/2], those of π/2 pulses in (-π, π].
    for angle, pulse_phase in pulses:
        assert -math.pi / angle * HALF_PI < pulse_phase <= math.pi / angle * HALF_PI

    halves, phase = pmw_pulses(unitary, pi_pulse=False)
    assert [angle for angle, _ in halves] == [HALF_PI] * sum(2 if a > 2 else 1 for a in angles)
    assert np.allclose(np.exp(1j * phase) * product(halves), unitary, atol=1e-12)


@pytest.mark.parametrize("pi_pulse", [True, False])
def test_two_quarter_turns_make_any_gate_up_to_a_rotation(pi_pulse, rng):
    for axis in (Z, X, None):
        for _ in range(50):
            unitary = random_unitary(2, rng)
            if axis is None:
                direction = rng.normal(size=3)
                generator = sum(c * pauli for c, pauli in zip(direction / np.linalg.norm(direction), (X, Y, Z)))
            else:
                generator = axis
            ways = _pulses_up_to_rotation(unitary, generator, pi_pulse)
            assert ways[0][0] == 0.0 and ways[0][1] == pmw_pulses(unitary, pi_pulse)[0]
            assert min(len(pulses) for _, pulses, _ in ways) == 2
            for angle, pulses, phase in ways:
                rotation = math.cos(angle / 2) * I2 + 1j * math.sin(angle / 2) * generator
                assert np.allclose(np.exp(1j * phase) * rotation @ product(pulses), unitary, atol=1e-9)
                if len(pulses) == 2:
                    assert [pulse_angle for pulse_angle, _ in pulses] == [HALF_PI, HALF_PI]


@pytest.mark.parametrize(
    ("unitary", "generator", "fewest"),
    [
        (I2, Z, (0, 0)),
        (RGate(0.4, 0.0).to_matrix(), X, (0, 0)),  # a rotation about the axis itself
        (RGate(0.4, 0.7).to_matrix(), math.cos(0.7) * X + math.sin(0.7) * Y, (0, 0)),
        (UGate(0.0, 0.3, 0.0).to_matrix(), Z, (0, 0)),
        (HGate().to_matrix(), Z, (1, 1)),
        (SGate().to_matrix(), X, (1, 2)),  # a half turn, which is two pulses without π pulses
        (RGate(0.4, 0.0).to_matrix(), Z, (2, 2)),
    ],
)
def test_gates_that_need_fewer_pulses_up_to_a_rotation(unitary, generator, fewest):
    for pi_pulse, expected in zip((True, False), fewest):
        ways = _pulses_up_to_rotation(np.asarray(unitary, dtype=complex), generator, pi_pulse)
        assert min(len(pulses) for _, pulses, _ in ways) == expected
        for angle, pulses, phase in ways:
            rotation = math.cos(angle / 2) * I2 + 1j * math.sin(angle / 2) * generator
            assert np.allclose(np.exp(1j * phase) * rotation @ product(pulses), unitary, atol=1e-9)


def test_rotations_that_two_qubit_gates_let_pass(rng):
    def passing(gate):  # with the first qubit of the gate as the first tensor factor
        return _passing(SWAP @ Operator(gate).data @ SWAP)

    for gate, expected in [
        (CZGate(), [(Z, 0, Z), (Z, 1, Z)]),
        (CXGate(), [(Z, 0, Z), (X, 1, X)]),
        (iSwapGate(), [(Z, 1, Z), (Z, 0, Z)]),
        (CanonicalGate.from_weyl(0.3, 0.0, 0.0), [(X, 0, X), (X, 1, X)]),
        (CanonicalGate.from_weyl(math.pi / 4, math.pi / 4, 0.2), [(Z, 1, Z), (Z, 0, Z)]),
    ]:
        for found, (generator, other, image) in zip(passing(gate), expected):
            assert found[0] == "axis" and found[2] == other
            assert np.allclose(found[1], generator) and np.allclose(found[3], image)

    for qubit, found in enumerate(passing(SwapGate())):
        kind, other, move = found
        assert (kind, other) == ("all", 1 - qubit)
        unitary = random_unitary(2, rng)
        assert np.allclose(move(unitary), unitary)

    for gate in (iSwapGate().power(0.5), CanonicalGate.from_weyl(0.5, 0.3, 0.1)):
        assert passing(gate) == [None, None]
    assert _passing(random_unitary(4, rng)) == [None, None]

    # Behind any single-qubit gates the axis is another one, and so is what it becomes.
    locals_ = [random_unitary(2, rng) for _ in range(4)]
    gate = np.kron(locals_[0], locals_[1]) @ Operator(CZGate()).data @ np.kron(locals_[2], locals_[3])
    for qubit, (kind, generator, other, image) in enumerate(_passing(gate)):
        assert (kind, other) == ("axis", qubit)
        before = np.kron(generator, I2) if qubit == 0 else np.kron(I2, generator)
        behind = np.kron(image, I2) if qubit == 0 else np.kron(I2, image)
        assert np.allclose(gate @ before, behind @ gate)


def test_pmw_lowering_merges_runs_of_gates():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.t(0)
    qc.rx(0.4, 0)
    qc.s(1)
    qc.cx(0, 1)
    qc.ry(0.3, 1)
    qc.x(0)
    qc.x(0)
    plain = lower_single(qc, virtual_z=False)
    assert same(plain, qc)
    assert dict(plain.count_ops()) == {"r": 3 + 2 + 3, "cx": 1}
    assert lower_single(plain, virtual_z=False) == plain

    halves = lower_single(qc, virtual_z=False, pi_pulse=False)
    assert same(halves, qc)
    assert {gate.operation.params[0] for gate in halves.data if gate.operation.name == "r"} == {HALF_PI}
    assert count(halves) == 4 + 4 + 4

    # The control of a CX lets rotations about Z pass and its target those about X, and what is
    # left at the end of a qubit is a rotation about Z.
    result = lower_single(qc)
    assert same(result, qc)
    assert dict(result.count_ops()) == {"r": 2 + 1 + 2, "cx": 1, "rz": 2}
    assert rz_gates_are_changes_of_the_frame(result)
    assert lower_single(result) == result

    halves = lower_single(qc, pi_pulse=False)
    assert same(halves, qc)
    assert {gate.operation.params[0] for gate in halves.data if gate.operation.name == "r"} == {HALF_PI}
    assert dict(halves.count_ops()) == {"r": 2 + 2 + 2, "cx": 1, "rz": 2}


def test_pmw_lowering_keeps_gates_with_unbound_parameters():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(Parameter("t"), 0)
    qc.h(0)
    assert dict(lower_single(qc, virtual_z=False).count_ops()) == {"r": 4, "rz": 1}
    # The gate with the parameter lets nothing pass; the end of the qubit does.
    result = lower_single(qc)
    assert [gate.operation.name for gate in result.data] == ["r", "r", "rz", "r", "rz"]
    assert result.data[2].operation.is_parameterized()


def test_rotations_about_z_stay_at_the_end_and_in_front_of_measurements():
    qc = QuantumCircuit(3, 1)
    qc.rz(0.3, 0)
    qc.unitary(UGate(0.9, 0.4, 0.6).to_matrix(), 1)
    qc.h(2)
    qc.barrier(2)
    qc.measure(2, 0)
    result = lower_single(qc)
    assert same(result.remove_final_measurements(inplace=False), qc.remove_final_measurements(inplace=False))
    names = {index: [] for index in range(3)}
    for gate in result.data:
        names[result.find_bit(gate.qubits[0]).index].append(gate.operation.name)
    assert names == {0: ["rz"], 1: ["r", "r", "rz"], 2: ["r", "rz", "barrier", "measure"]}

    # A barrier with gates behind it lets nothing pass.
    qc = QuantumCircuit(1)
    qc.unitary(UGate(0.9, 0.4, 0.6).to_matrix(), 0)
    qc.barrier()
    qc.h(0)
    result = lower_single(qc)
    assert [gate.operation.name for gate in result.data] == ["r", "r", "r", "barrier", "r", "rz"]


def test_gates_pass_a_swap_as_a_whole(rng):
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.swap(0, 1)
    qc.h(1)
    assert dict(lower_single(qc).count_ops()) == {"swap": 1}
    assert dict(lower_single(qc, virtual_z=False).count_ops()) == {"r": 4, "swap": 1}

    qc = QuantumCircuit(3)
    qc.unitary(random_unitary(2, rng), 0)
    qc.swap(0, 1)
    qc.swap(1, 2)
    qc.unitary(random_unitary(2, rng), 2)
    result = lower_single(qc)
    assert same(result, qc)
    assert dict(result.count_ops()) == {"swap": 2, "r": 2, "rz": 1}
    assert [gate.operation.name for gate in result.data][:2] == ["swap", "swap"]


def test_pulse_counts_of_one_budget_are_not_reused_for_another(monkeypatch):
    """How far a rotation can be moved is part of what the gates behind an operation take."""
    monkeypatch.setattr(PMWLowering, "_HOPS", 2)  # a small budget keeps the circuit short
    qc = QuantumCircuit(2)
    qc.sx(0)
    for _ in range(3):
        qc.swap(0, 1)
    qc.h(1)
    qc.cz(0, 1)
    qc.h(1)
    qc.swap(0, 1)
    qc.cz(0, 1)
    qc.h(0)
    qc.swap(0, 1)
    result = lower_single(qc)
    assert same(result, qc)
    assert count(result) == 3  # 4 if the counts of another budget are taken


@pytest.mark.parametrize("pi_pulse", [True, False])
def test_rotations_left_over_save_pulses(pi_pulse, rng):
    for gate in ("cz", "cx", "iswap", "swap"):
        qc = QuantumCircuit(4)
        for layer in range(6):
            for qubit in range(4):
                if rng.random() < 0.7:
                    qc.unitary(random_unitary(2, rng), qubit)
            for qubit in range(layer % 2, 3, 2):
                getattr(qc, gate)(qubit, qubit + 1)
        plain = lower_single(qc, pi_pulse=pi_pulse, virtual_z=False)
        result = lower_single(qc, pi_pulse=pi_pulse)
        assert same(result, qc)
        assert count(plain, "rz") == 0
        assert rz_gates_are_changes_of_the_frame(result)
        assert count(result) < count(plain)
        if not pi_pulse:
            assert {g.operation.params[0] for g in result.data if g.operation.name == "r"} == {HALF_PI}


def test_gates_that_let_nothing_pass_take_the_same_pulses(rng):
    qc = QuantumCircuit(3)
    for qubits in ([0, 1], [1, 2], [0, 2]):
        for qubit in range(3):
            qc.unitary(random_unitary(2, rng), qubit)
        qc.unitary(random_unitary(4, rng), qubits)
    qc.reset(1)  # behind the last gate on that qubit
    plain, result = lower_single(qc, virtual_z=False), lower_single(qc)
    assert plain == result
    assert dict(result.count_ops()) == {"r": 7 * 3, "unitary": 3, "reset": 1}  # seven runs of gates


# --- circuits ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "coupling",
    [XY, cartanq.xx_coupling(1.0), (1.0, 0.6, -0.3), cartanq.AshN((1.0, 1.0, 0.5)), LOPSIDED],
    ids=["XY", "XX", "generic", "scheme", "lopsided"],
)
def test_lowered_circuit_is_the_same_unitary(coupling, rng):
    qc = some_circuit(rng)
    gates = lower_to_ashn(qc, coupling, pmw_decompose=False)
    assert same(gates, qc)
    assert set(gates.count_ops()) == {"u", "ashn"}
    assert gates.count_ops()["ashn"] == 5
    ashn = [gate for gate in gates.data if gate.operation.name == "ashn"]

    for options in ({}, {"virtual_z": False}):
        pulses = lower_to_ashn(qc, coupling, **options)
        assert same(pulses, qc)
        assert set(pulses.count_ops()) == ({"r", "ashn"} if options else {"r", "ashn", "rz"})
        assert [gate for gate in pulses.data if gate.operation.name == "ashn"] == ashn
        assert rz_gates_are_changes_of_the_frame(pulses)
        angles = {gate.operation.params[0] for gate in pulses.data if gate.operation.name == "r"}
        assert angles <= {HALF_PI, math.pi}
        # At most three microwave pulses on a qubit between two AshN pulses.
        run = dict.fromkeys(range(3), 0)
        for gate in pulses.data:
            for qubit in gate.qubits:
                index = pulses.find_bit(qubit).index
                run[index] = run[index] + 1 if gate.operation.name == "r" else 0
                assert run[index] <= 3
    assert count(pulses) >= count(lower_to_ashn(qc, coupling))

    halves = lower_to_ashn(qc, coupling, pi_pulse=False)
    assert same(halves, qc)
    assert {gate.operation.params[0] for gate in halves.data if gate.operation.name == "r"} == {HALF_PI}


def test_every_pair_of_qubits_can_have_its_own_coupling(rng):
    qc = some_circuit(rng)
    couplings = {(0, 1): XY, (2, 1): LOPSIDED, (0, 2): (1.0, 0.5, 0.0)}
    result = lower_to_ashn(qc, couplings)
    assert same(result, qc)
    for gate in result.data:
        if gate.operation.name == "ashn":
            first, second = (result.find_bit(qubit).index for qubit in gate.qubits)
            assert first < second
            expected = couplings.get((first, second))
            if expected is None:
                expected = SWAP @ couplings[second, first] @ SWAP
            assert np.allclose(gate.operation.pulse.coupling, cartanq.AshN(expected).coupling)

    with pytest.raises(TranspilerError, match=r"no coupling is given for the qubits \(1, 2\)"):
        lower_to_ashn(qc, {(0, 1): XY, (0, 2): XY})


def test_pulses_take_the_shortest_time():
    scheme = cartanq.AshN(XY)
    gates = [CanonicalGate.from_weyl(0.7, 0.3, 0.1), CanonicalGate.from_weyl(0.4, 0.4, -0.2)]
    qc = QuantumCircuit(3)
    qc.append(gates[0], [0, 1])
    qc.h(1)
    qc.append(gates[1], [2, 1])
    result = lower_to_ashn(qc, scheme)
    found = [gate.operation.pulse.tau for gate in result.data if gate.operation.name == "ashn"]
    assert np.allclose(found, [scheme.duration(Operator(gate).data) for gate in gates])


def test_gates_without_interaction_need_no_pulse():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    qc.cx(0, 1)
    qc.h(0)
    qc.cz(0, 1)
    qc.t(1)
    qc.cz(0, 1)
    result = lower_to_ashn(qc, XY)
    assert same(result, qc)
    assert set(result.count_ops()) == {"r", "rz"}
    assert set(lower_to_ashn(qc, XY, virtual_z=False).count_ops()) == {"r"}
    assert set(lower_to_ashn(qc, XY, pmw_decompose=False).count_ops()) == {"u"}


def test_mapped_circuit_stays_mapped():
    circuit = synth_qft_full(4)
    coupling_map = CouplingMap.from_line(4)
    mapped = map_to_target(circuit, Target.from_configuration(["u", "cx"], coupling_map=coupling_map), seed=1)
    result = lower_to_ashn(mapped, XY)
    assert result.layout is mapped.layout
    assert Operator.from_circuit(result).equiv(Operator(circuit))
    # Every pulse for the gates of this circuit lets a rotation pass.
    plain = lower_to_ashn(mapped, XY, virtual_z=False)
    assert Operator.from_circuit(plain).equiv(Operator(circuit))
    assert count(result) < 0.75 * count(plain)
    edges = {tuple(sorted(edge)) for edge in coupling_map.get_edges()}
    for gate in result.data:
        if gate.operation.name == "ashn":
            assert tuple(sorted(result.find_bit(qubit).index for qubit in gate.qubits)) in edges


def test_measurements_and_barriers_stay():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    plain = lower_to_ashn(qc, XY, virtual_z=False)
    assert dict(plain.count_ops()) == {"r": 3, "ashn": 1, "barrier": 1, "measure": 2}
    assert [gate.operation.name for gate in plain.data][-3:] == ["barrier", "measure", "measure"]

    result = lower_to_ashn(qc, XY)
    assert dict(result.count_ops()) == {"r": 2, "rz": 1, "ashn": 1, "barrier": 1, "measure": 2}
    assert [gate.operation.name for gate in result.data][-3:] == ["barrier", "measure", "measure"]
    assert rz_gates_are_changes_of_the_frame(result)


def test_gates_on_three_qubits_are_unrolled():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    result = lower_to_ashn(qc, XY)
    assert same(result, qc)
    assert set(result.count_ops()) == {"r", "rz", "ashn"}
    assert set(lower_to_ashn(qc, XY, pmw_decompose=False).count_ops()) == {"u", "ashn"}


def test_pass_keeps_the_pulses_of_a_circuit(rng):
    qc = some_circuit(rng)
    once = PassManager([AshNLowering(cartanq.AshN(XY))]).run(qc)
    assert same(once, qc)
    assert dict(once.count_ops()) == {"h": 1, "rz": 1, "ry": 1, "unitary": 20, "ashn": 5}
    assert PassManager([AshNLowering((0.5, 0.5, 0.0))]).run(once) == once


def test_gates_equal_up_to_round_off_share_a_pulse(rng):
    unitary = random_unitary(4, rng)
    qc = QuantumCircuit(3)
    for _ in range(4):
        qc.unitary(round_off(unitary, rng), [0, 1])
        qc.unitary(round_off(unitary, rng), [2, 1])
    lowering = AshNLowering(cartanq.AshN(XY))
    assert same(PassManager([lowering]).run(qc), qc)
    assert len(lowering._pulses) == 2  # one for each order of the two qubits


def test_unbound_parameters_are_refused():
    qc = QuantumCircuit(2)
    qc.rzz(Parameter("t"), 0, 1)
    with pytest.raises(ValueError, match="cannot lower gate 'rzz' with unbound parameters"):
        lower_to_ashn(qc, XY)
