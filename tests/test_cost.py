import sys

import numpy as np
import pytest
from qiskit.circuit.library import CXGate, CZGate, RZZGate, SwapGate, UnitaryGate, iSwapGate

import cartanq
import gates_ref
from cartanq.gates import BGate, CanonicalGate, SQiSWGate
from cartanq.linalg import random_unitary
from cartanq.synthesis import (
    SynthesisCost,
    synthesize_2q,
    synthesize_2q_to_b,
    synthesize_2q_to_sqisw,
    synthesize_2q_to_zzphase,
)

Q = np.pi / 4
RZZ_SET = [RZZGate(np.pi / 6), RZZGate(np.pi / 4), RZZGate(np.pi / 2)]
CLOSED_FORMS = {
    "cx": ([CXGate()], [1.0]),
    "iswap": ([iSwapGate()], [1.5]),
    "sqisw": ([SQiSWGate()], [0.75]),
    "b": ([BGate()], [1.2]),
    "equal": ([CXGate(), iSwapGate()], [1.0, 1.0]),
    "cheap cx": ([CXGate(), iSwapGate()], [1.0, 2.5]),
    "cheap iswap": ([CXGate(), iSwapGate()], [2.0, 0.6]),
}


def dressed(coordinates, rng):
    a1, a2, b1, b2 = (random_unitary(2, rng) for _ in range(4))
    return np.kron(a1, a2) @ cartanq.canonical_unitary(*coordinates) @ np.kron(b1, b2)


def grid(steps=12):
    """Chamber points on a grid that contains its faces, edges and corners."""
    n = np.arange(steps + 1)
    points = [(a, b, c) for a in n for b in n[: a + 1] for c in range(-b, b + 1)]
    return Q / steps * np.array(points)


@pytest.fixture(scope="module")
def targets():
    rng = np.random.default_rng(20251106)
    return [random_unitary(4, rng) for _ in range(40)] + [dressed(v, rng) for v in grid(4)]


def spent(circuit, cost):
    """Summed cost of the two-qubit gates of a circuit."""
    return sum(cost(i.operation) for i in circuit.data if len(i.qubits) == 2)


def test_matches_the_synthesized_circuits(targets):
    cases = [
        ([SQiSWGate()], [0.75], synthesize_2q_to_sqisw, lambda gate: 0.75),
        ([BGate()], [1.2], synthesize_2q_to_b, lambda gate: 1.2),
    ]
    for gate_set, costs, synthesize, cost in cases:
        expected = [spent(synthesize(unitary), cost) for unitary in targets]
        assert np.allclose(SynthesisCost(gate_set, costs)(np.array(targets)), expected)


def test_matches_the_synthesized_circuits_with_gulps(targets):
    pytest.importorskip("gulps")
    costs = [gate.params[0] * 2 / np.pi for gate in RZZ_SET]
    model = SynthesisCost(RZZ_SET, costs)
    for unitary in targets:
        circuit = synthesize_2q_to_zzphase(unitary)
        assert model(unitary) == pytest.approx(spent(circuit, lambda gate: gate.params[0] * 2 / np.pi))
    # A gate set that is not closed under complex conjugation: the sign of z matters.
    gate_set, costs = [CanonicalGate(0.5, 0.3, 0.1), CanonicalGate(0.3, 0.2, -0.2)], [1.0, 0.8]
    model = SynthesisCost(gate_set, costs)
    for unitary in targets:
        circuit = synthesize_2q(unitary, gate_set, costs, ["1.0", "0.8"])
        assert model(unitary) == pytest.approx(spent(circuit, lambda gate: float(gate.name)))
    assert model(gate_set[1].to_matrix()) == 0.8
    assert model(gate_set[1].to_matrix().conj()) > 0.8


@pytest.mark.parametrize("name", CLOSED_FORMS)
def test_closed_forms_match_gulps(name, rng):
    decomposition = pytest.importorskip("gulps.decomposition")
    gate_set, costs = CLOSED_FORMS[name]
    gates = [UnitaryGate(gate.to_matrix()) for gate in gate_set]
    points = np.concatenate([grid(), [cartanq.weyl_coordinates(random_unitary(4, rng)) for _ in range(200)]])
    unitaries = [cartanq.canonical_unitary(*v) for v in points]
    expected = [cost for cost, _ in decomposition.GulpsDecomposer(gates, costs).select(unitaries)]
    assert np.allclose(SynthesisCost(gate_set, costs)(points), expected)


def test_closed_forms_do_not_need_gulps(monkeypatch):
    monkeypatch.setitem(sys.modules, "gulps", None)
    monkeypatch.setitem(sys.modules, "gulps.decomposition", None)
    for gate_set, costs in CLOSED_FORMS.values():
        assert SynthesisCost(gate_set, costs)(np.eye(4)) == 0
    with pytest.raises(ImportError, match=r"GULPS 0\.4"):
        SynthesisCost(RZZ_SET, [1.0, 1.0, 1.0])


def test_equivalent_gates_count_as_one_class():
    model = SynthesisCost([CXGate(), CZGate()], [1.0, 0.5])
    assert model(gates_ref.CNOT) == 0.5
    assert model(SwapGate().to_matrix()) == 1.5


def test_shapes_and_coordinates_outside_the_chamber():
    model = SynthesisCost([CXGate()], [1.0])
    assert isinstance(model(gates_ref.CNOT), float)
    assert isinstance(model((Q, 0, 0)), float)
    assert model([[0, 0, 0], [Q, 0, 0], [Q, Q, Q]]).tolist() == [0, 1, 3]
    assert model(np.array([[gates_ref.CNOT, np.eye(4)]])).tolist() == [[1, 0]]
    assert model((0, 0, -3 * Q)) == 1
    assert model(np.zeros((0, 3))).shape == (0,)


def test_rejects_invalid_gate_sets():
    for gate_set, costs in (([], []), ([CXGate()], [1.0, 2.0])):
        with pytest.raises(ValueError, match="nonzero length"):
            SynthesisCost(gate_set, costs)
    for cost in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="finite and nonnegative"):
            SynthesisCost([CXGate()], [cost])


def test_gates_cost_one_each_by_default():
    assert SynthesisCost([CXGate(), iSwapGate()]).costs == [1.0, 1.0]
    count = SynthesisCost([CXGate()])
    assert [count(v) for v in ((0, 0, 0), (Q, 0, 0), (Q, Q, 0), (Q, Q, Q))] == [0, 1, 2, 3]
    with pytest.raises(ValueError, match="nonzero length"):
        SynthesisCost([])
