import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import Operator

import cartanq
import gates_ref
from cartanq.gates import BGate, CanonicalGate, SQiSWGate

MATRICES = {
    "CNOT": gates_ref.CNOT,
    "CZ": gates_ref.CZ,
    "CV": gates_ref.CV,
    "iSWAP": gates_ref.ISWAP,
    "SQiSW": gates_ref.SQISW,
    "SWAP": gates_ref.SWAP,
    "SQSW": gates_ref.SQSW,
    "QTSW": gates_ref.QTSW,
    "B": gates_ref.B,
    "ECP": gates_ref.ECP,
    "QFT": gates_ref.QFT2,
}


def test_every_named_coordinate_has_a_matrix():
    assert set(MATRICES) == set(gates_ref.WEYL_COORDINATES)


@pytest.mark.parametrize("name", sorted(MATRICES))
def test_named_gate_is_unitary_with_the_tabulated_weyl_coordinate(name):
    gate = MATRICES[name]
    assert np.allclose(gate.conj().T @ gate, np.eye(4), atol=1e-14)
    assert np.allclose(cartanq.weyl_coordinates(gate), gates_ref.WEYL_COORDINATES[name], atol=1e-12)
    assert cartanq.in_weyl_chamber(gates_ref.WEYL_COORDINATES[name])


def test_roots_of_gates():
    assert np.allclose(gates_ref.SQISW @ gates_ref.SQISW, gates_ref.ISWAP)
    assert np.allclose(gates_ref.SQSW @ gates_ref.SQSW, gates_ref.SWAP)
    assert np.allclose(np.linalg.matrix_power(gates_ref.QTSW, 4), gates_ref.SWAP)
    assert np.allclose(gates_ref.CV @ gates_ref.CV, gates_ref.CNOT)


def test_fractional_gate():
    half_cnot = gates_ref.fractional_gate("CNOT", 0.5)
    assert np.allclose(cartanq.weyl_coordinates(half_cnot), gates_ref.WEYL_COORDINATES["CV"], atol=1e-12)
    assert np.allclose(
        cartanq.weyl_coordinates(gates_ref.fractional_gate("SWAP", 0.25)),
        gates_ref.WEYL_COORDINATES["QTSW"],
        atol=1e-12,
    )
    assert np.allclose(gates_ref.fractional_gate("B", 0.0), np.eye(4))


# The Qiskit gates of cartanq.gates
PARAMETERS = [(0.5, 0.0, 0.0), (0.5, 0.25, 0.0), (0.43, 0.21, -0.1), (-0.7, 1.3, 0.2)]


@pytest.mark.parametrize("t", PARAMETERS)
def test_canonical_gate_takes_weyl_coordinates_in_units_of_half_pi(t):
    radians = np.pi / 2 * np.array(t)
    expected = cartanq.canonical_unitary(*radians)
    assert np.allclose(CanonicalGate(*t), expected, atol=1e-14)
    assert np.allclose(CanonicalGate.from_weyl(*radians), expected, atol=1e-14)
    assert np.allclose(CanonicalGate.from_weyl(*radians).params, t, atol=1e-14)
    assert np.allclose(CanonicalGate(*t).weyl_coordinates, radians, atol=1e-14)


def test_canonical_gate_as_an_array_of_a_given_type():
    gate = CanonicalGate(0.43, 0.21, -0.1)
    single = np.asarray(gate, dtype=np.complex64)
    assert single.dtype == np.complex64
    assert np.allclose(single, np.asarray(gate), atol=1e-7)
    assert gate.to_matrix().dtype == complex


@pytest.mark.parametrize("t", PARAMETERS)
def test_canonical_gate_definition_equals_its_matrix_including_the_phase(t):
    gate = CanonicalGate(*t)
    assert np.allclose(Operator(gate.definition).data, gate, atol=1e-12)


def test_controlled_canonical_gate():
    gate = CanonicalGate(0.4, 0.2, 0.1)
    circuit = QuantumCircuit(3)
    circuit.append(gate.control(1), [0, 1, 2])
    expected = np.eye(8, dtype=complex)
    expected[1::2, 1::2] = np.asarray(gate)  # qubit 0, the control, is the last tensor factor
    assert np.allclose(Operator(circuit.decompose(reps=6)).data, expected, atol=1e-10)


def test_canonical_gate_with_unbound_parameters():
    tx, ty = Parameter("tx"), Parameter("ty")
    gate = CanonicalGate(tx, ty, 0.1)
    with pytest.raises(TypeError):
        _ = gate.schmidt_rank
    circuit = QuantumCircuit(2)
    circuit.append(gate, [0, 1])
    bound = circuit.assign_parameters({tx: 0.4, ty: 0.2})
    for candidate in (bound, bound.decompose(), circuit.decompose().assign_parameters({tx: 0.4, ty: 0.2})):
        assert np.allclose(Operator(candidate).data, CanonicalGate(0.4, 0.2, 0.1), atol=1e-12)


def test_universal_canonical_gate():
    a, b, c = Parameter("a"), Parameter("b"), Parameter("c")
    assert CanonicalGate(a, b, c).is_universal
    # A value, a parameter that occurs twice and an expression do not leave every gate.
    for parameters in ((0.5, 0.2, 0.1), (a, b, 0.1), (a, a, b), (2 * a, b, c)):
        assert not CanonicalGate(*parameters).is_universal


def schmidt_rank(matrix):
    """The rank of a two-qubit matrix as a map from the operators on one qubit to those on the other."""
    return np.linalg.matrix_rank(matrix.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4), tol=1e-9)


def test_schmidt_rank():
    ranks = {
        (0, 0, 0): 1,
        (1, 0, 0): 1,  # -i XX
        (0.3, 0, 0): 2,
        (0, 0, -0.3): 2,  # a rotation about any one axis
        (1, 0.5, 0): 2,  # -i XX times a rotation
        (0.3, 1e-14, -1e-14): 2,
        (0.3, 0.1, 0): 4,
        (0.3, 0, 0.1): 4,
        (0.5, 0.5, 0.5): 4,
        **dict.fromkeys(PARAMETERS[1:], 4),
    }
    for t, rank in ranks.items():
        gate = CanonicalGate(*t)
        assert gate.schmidt_rank == rank == schmidt_rank(np.asarray(gate))


def test_inverse_of_canonical_gate():
    gate = CanonicalGate(0.43, 0.21, -0.1)
    assert np.allclose(np.asarray(gate.inverse()) @ np.asarray(gate), np.eye(4), atol=1e-14)


def test_fixed_gates():
    assert np.allclose(SQiSWGate(), gates_ref.SQISW, atol=1e-14)
    assert np.allclose(BGate(), gates_ref.B.conj(), atol=1e-14)  # Can(-1/2, -1/4, 0), locally equivalent to B
    assert np.allclose(cartanq.weyl_coordinates(np.asarray(BGate())), gates_ref.WEYL_COORDINATES["B"], atol=1e-12)
    for gate in (SQiSWGate(), BGate()):
        assert np.allclose(Operator(gate.definition).data, gate, atol=1e-12)
