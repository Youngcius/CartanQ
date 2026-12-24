import numpy as np
import pytest
from qiskit.circuit.library import CXGate, CZGate, RZZGate, iSwapGate
from qiskit.quantum_info import Operator

import cartanq
import gates_ref
from cartanq.gates import CanonicalGate
from cartanq.linalg import random_unitary
from cartanq.synthesis import (
    SynthesisCost,
    synthesize_2q,
    synthesize_2q_to_b,
    synthesize_2q_to_canonical,
    synthesize_2q_to_cx,
    synthesize_2q_to_cz,
    synthesize_2q_to_sqisw,
    synthesize_2q_to_zzphase,
)
from cartanq.synthesis.su4syn import _layers
from conftest import round_off

Q = np.pi / 4
SYNTHESES = {
    "cx": (synthesize_2q_to_cx, {"u", "cx"}),
    "cz": (synthesize_2q_to_cz, {"u", "cz"}),
    "sqisw": (synthesize_2q_to_sqisw, {"u", "sqisw"}),
    "b": (synthesize_2q_to_b, {"u", "b"}),
    "canonical": (synthesize_2q_to_canonical, {"u", "can"}),
    "zzphase": (synthesize_2q_to_zzphase, {"u", "rzz"}),
}


def dressed(coordinates, rng):
    """A random gate with the given Weyl coordinates."""
    a1, a2, b1, b2 = (random_unitary(2, rng) for _ in range(4))
    return np.kron(a1, a2) @ cartanq.canonical_unitary(*coordinates) @ np.kron(b1, b2)


def error(circuit, unitary):
    """Entrywise error, sensitive to the global phase and to the order of the qubits."""
    return np.abs(Operator(circuit.reverse_bits()).data - unitary).max()


def random_chamber_point(rng):
    while True:
        x, y, z = rng.uniform(0, Q), rng.uniform(0, Q), rng.uniform(-Q, Q)
        if x >= y >= abs(z):
            return x, y, z


@pytest.mark.parametrize("name", SYNTHESES)
def test_random_unitaries(name, rng):
    synthesize, basis = SYNTHESES[name]
    for _ in range(30):
        unitary = random_unitary(4, rng)
        circuit = synthesize(unitary)
        assert set(circuit.count_ops()) <= basis
        assert error(circuit, unitary) < 1e-12


@pytest.mark.parametrize("name", SYNTHESES)
@pytest.mark.parametrize("gate_name", [*gates_ref.WEYL_COORDINATES, "identity"])
def test_named_gates(name, gate_name, rng):
    coordinates = gates_ref.WEYL_COORDINATES.get(gate_name, (0, 0, 0))
    for unitary in (cartanq.canonical_unitary(*coordinates), dressed(coordinates, rng)):
        assert error(SYNTHESES[name][0](unitary), unitary) < 1e-12


@pytest.mark.parametrize("name", SYNTHESES)
def test_boundary_of_the_weyl_chamber(name, rng):
    # Formulas with arccos or arcsin of a number close to 1 lose half of the digits here.
    for _ in range(4):
        x, y, z = random_chamber_point(rng)
        for coordinates in (
            (x, y, 0.0), (x, 0.0, 0.0), (x, x, z), (x, y, y), (x, y, -y), (Q, y, abs(z)),
            (Q, Q, abs(z)), (x, x, x), (x, x, -x), (min(Q, y + abs(z)), y, z),
        ):  # fmt: skip
            unitary = dressed(coordinates, rng)
            assert error(SYNTHESES[name][0](unitary), unitary) < 1e-12, coordinates


@pytest.mark.parametrize("name", ["cx", "cz", "sqisw", "b", "canonical"])
def test_close_to_the_boundary_of_the_weyl_chamber(name, rng):
    for exponent in range(2, 16):
        d = 10.0**-exponent
        x, y, z = random_chamber_point(rng)
        for coordinates in (
            (x, y, d), (x, y, -d), (Q - d, y, -abs(z)), (y + abs(z) - d, y, z),
            (d, d / 2, -d / 3), (Q / 2 + d, Q / 2, d / 2), (Q, Q / 2 + d, d), (Q, Q - d, Q - 2 * d),
        ):  # fmt: skip
            unitary = dressed(coordinates, rng)
            assert error(SYNTHESES[name][0](unitary), unitary) < 1e-11, coordinates


def test_number_of_cx_gates(rng):
    cost = SynthesisCost([CXGate()], [1.0])

    def count(coordinates):
        circuit = synthesize_2q_to_cx(dressed(coordinates, rng))
        controls = [circuit.find_bit(i.qubits[0]).index for i in circuit.data if len(i.qubits) == 2]
        assert controls == [0] * int(cost(coordinates))
        return len(controls)

    assert count((0, 0, 0)) == 0
    assert count(gates_ref.WEYL_COORDINATES["CNOT"]) == 1
    for name, expected in (("iSWAP", 2), ("SQiSW", 2), ("B", 2), ("SWAP", 3), ("QFT", 3)):
        assert count(gates_ref.WEYL_COORDINATES[name]) == expected, name
    for _ in range(20):
        x, y, z = random_chamber_point(rng)
        assert count((x, y, z)) == 3
        assert count((x, y, 0)) == 2
    # The count follows the coordinates down to the tolerance; Qiskit's TwoQubitBasisDecomposer
    # leaves out the third gate up to z of about 1e-8.
    assert [count((0.6, 0.3, z)) for z in (1e-13, 1e-11, 1e-9, -1e-9)] == [2, 3, 3, 3]


def test_cz_circuits_have_as_many_gates_as_cx_circuits(rng):
    cost = SynthesisCost([CZGate()], [1.0])
    points = [(0, 0, 0), (0.6, 0.3, 0), (0.6, 0.3, 1e-11), *gates_ref.WEYL_COORDINATES.values()]
    points += [random_chamber_point(rng) for _ in range(20)]
    for coordinates in points:
        unitary = dressed(coordinates, rng)
        count = synthesize_2q_to_cz(unitary).count_ops().get("cz", 0)
        assert count == cost(coordinates), coordinates
        assert count == synthesize_2q_to_cx(unitary).count_ops().get("cx", 0)


def test_number_of_sqisw_gates(rng):
    def count(v):
        return synthesize_2q_to_sqisw(dressed(v, rng)).num_nonlocal_gates()

    assert count((0, 0, 0)) == 0
    assert count(gates_ref.WEYL_COORDINATES["SQiSW"]) == 1
    for name, expected in (("CNOT", 2), ("iSWAP", 2), ("B", 2), ("ECP", 2), ("SWAP", 3), ("QFT", 3)):
        assert count(gates_ref.WEYL_COORDINATES[name]) == expected, name
    for _ in range(40):
        x, y, z = random_chamber_point(rng)
        assert count((x, y, z)) == (2 if x >= y + abs(z) else 3)


def test_number_of_b_gates(rng):
    def count(v):
        return synthesize_2q_to_b(dressed(v, rng)).num_nonlocal_gates()

    assert count((0, 0, 0)) == 0
    assert count(gates_ref.WEYL_COORDINATES["B"]) == 1
    for name in ("CNOT", "iSWAP", "SWAP", "SQiSW"):
        assert count(gates_ref.WEYL_COORDINATES[name]) == 2
    assert all(count(random_chamber_point(rng)) == 2 for _ in range(10))


def test_canonical_circuit_has_the_weyl_coordinates_in_units_of_half_pi(rng):
    for _ in range(10):
        unitary = dressed(random_chamber_point(rng), rng)
        (gate,) = [i.operation for i in synthesize_2q_to_canonical(unitary) if i.operation.name == "can"]
        assert np.allclose(np.pi / 2 * np.array(gate.params), cartanq.weyl_coordinates(unitary), atol=1e-12)
    assert synthesize_2q_to_canonical(dressed((0, 0, 0), rng)).num_nonlocal_gates() == 0


def test_zzphase_sequences(rng):
    def angles(u):
        return sorted(
            round(i.operation.params[0] / np.pi, 6) for i in synthesize_2q_to_zzphase(u) if i.operation.name == "rzz"
        )

    assert angles(dressed((Q, 0, 0), rng)) == [0.5]
    assert angles(dressed((Q / 2, 0, 0), rng)) == [0.25]
    assert angles(dressed((Q / 3, 0, 0), rng)) == [round(1 / 6, 6)]
    assert angles(dressed((Q, Q, Q), rng)) == [0.5, 0.5, 0.5]


def test_zzphase_where_qiskit_alone_is_off_by_a_percent(rng):
    # Two coordinates that agree up to round-off: XXDecomposer is off by up to 7.6e-3 for some.
    for t in np.linspace(0.02, 0.99, 25):
        for sign in (1, -1):
            unitary = dressed((t * Q, t * Q, sign * t * Q), rng)
            assert error(synthesize_2q_to_zzphase(unitary), unitary) < 1e-12


def test_refine_repairs_perturbed_layers(rng):
    unitary = random_unitary(4, rng)
    layers, gates = _layers.split_circuit(synthesize_2q_to_sqisw(unitary))
    noisy = _layers._rotate(layers, 1e-2 * rng.normal(size=6 * len(layers)))
    assert error(_layers.layered_circuit(unitary, noisy, gates), unitary) > 1e-3
    refined = _layers.refine(unitary, noisy, gates)
    assert error(_layers.layered_circuit(unitary, refined, gates), unitary) < 1e-12


def test_custom_gate_set(rng):
    pytest.importorskip("gulps")
    gate_set, costs = [iSwapGate().power(0.5), CXGate()], [0.75, 1.0]
    targets = [random_unitary(4, rng) for _ in range(5)]
    targets += [dressed(v, rng) for v in gates_ref.WEYL_COORDINATES.values()]
    for unitary in targets:
        circuit = synthesize_2q(unitary, gate_set, costs)
        assert error(circuit, unitary) < 1e-11
    # CX is not symmetric: both orientations have to come out right.
    for unitary in (gates_ref.CNOT, gates_ref.SWAP @ gates_ref.CNOT @ gates_ref.SWAP):
        circuit = synthesize_2q(unitary, gate_set, costs)
        assert circuit.num_nonlocal_gates() == 1
        assert error(circuit, unitary) < 1e-12


def test_custom_gate_set_has_the_fewest_gates_by_default(rng):
    pytest.importorskip("gulps")
    for coordinates, count in (((Q, 0, 0), 1), ((Q, Q, 0), 2), ((Q, Q, Q), 3)):
        unitary = dressed(coordinates, rng)
        circuit = synthesize_2q(unitary, [CXGate()])
        assert circuit.num_nonlocal_gates() == count
        assert error(circuit, unitary) < 1e-11
    # One iSWAP gate, not two √iSWAP gates, which cost as much at their durations.
    circuit = synthesize_2q(dressed((Q, Q, 0), rng), [iSwapGate().power(0.5), iSwapGate()])
    assert circuit.count_ops()["iswap"] == circuit.num_nonlocal_gates() == 1
    with pytest.raises(ValueError, match="nonzero length"):
        synthesize_2q(unitary, [CXGate()], [1.0, 2.0])


def test_custom_gate_set_keeps_the_gates_it_was_given(rng):
    pytest.importorskip("gulps")
    gate_set = [RZZGate(np.pi / 6), CXGate(), CanonicalGate(0.5, 0.3, 0.1)]
    costs, names = [0.3, 1.0, 1.1], ["zz6", "cnot", "mine"]
    used = set()
    for _ in range(20):
        unitary = random_unitary(4, rng)
        plain = synthesize_2q(unitary, gate_set, costs)
        named = synthesize_2q(unitary, gate_set, costs, names)
        assert max(error(plain, unitary), error(named, unitary)) < 1e-12
        kinds = [i.operation.name for i in plain.data if len(i.qubits) == 2]
        renamed = dict(zip(["rzz", "cx", "can"], names))
        assert [i.operation.name for i in named.data if len(i.qubits) == 2] == [renamed[kind] for kind in kinds]
        assert set(named.count_ops()) <= {"u", *names}
        used |= set(kinds)
    assert len(used) > 1


def test_custom_gate_set_ignores_accumulated_round_off(rng):
    pytest.importorskip("gulps")
    unitary = dressed((Q, 0, 0), rng)
    for _ in range(100):
        local = np.kron(random_unitary(2, rng), random_unitary(2, rng))
        unitary = local.conj().T @ gates_ref.CNOT @ gates_ref.CNOT @ local @ unitary
    circuit = synthesize_2q(unitary, [CXGate()], [1.0])
    assert circuit.num_nonlocal_gates() == 1
    assert error(circuit, unitary) < 1e-12


@pytest.mark.parametrize("name", SYNTHESES)
def test_rejects_non_unitary_matrices(name):
    with pytest.raises(ValueError, match="not unitary"):
        SYNTHESES[name][0](2 * np.eye(4))


@pytest.mark.parametrize("name", ["canonical", "cx", "cz"])
@pytest.mark.parametrize("gate_name", [*gates_ref.WEYL_COORDINATES, "identity"])
def test_round_off_does_not_change_the_circuit(name, gate_name, rng):
    """Named gates are on the boundary of the Weyl chamber, where the circuit is one of many."""
    coordinates = gates_ref.WEYL_COORDINATES.get(gate_name, (0, 0, 0))
    synthesize = SYNTHESES[name][0]
    for unitary in (cartanq.canonical_unitary(*coordinates), dressed(coordinates, rng)):
        expected = synthesize(unitary)
        for _ in range(5):
            assert synthesize(round_off(unitary, rng)) == expected
