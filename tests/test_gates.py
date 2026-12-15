import numpy as np
import pytest

import cartanq
from cartanq import gates

MATRICES = {
    "CNOT": gates.CNOT,
    "CZ": gates.CZ,
    "CV": gates.CV,
    "iSWAP": gates.ISWAP,
    "SQiSW": gates.SQISW,
    "SWAP": gates.SWAP,
    "SQSW": gates.SQSW,
    "QTSW": gates.QTSW,
    "B": gates.B,
    "ECP": gates.ECP,
    "QFT": gates.QFT2,
}


def test_every_named_coordinate_has_a_matrix():
    assert set(MATRICES) == set(gates.WEYL_COORDINATES)


@pytest.mark.parametrize("name", sorted(MATRICES))
def test_named_gate_is_unitary_with_the_tabulated_weyl_coordinate(name):
    gate = MATRICES[name]
    assert np.allclose(gate.conj().T @ gate, np.eye(4), atol=1e-14)
    assert np.allclose(cartanq.weyl_coordinates(gate), gates.WEYL_COORDINATES[name], atol=1e-12)
    assert cartanq.in_weyl_chamber(gates.WEYL_COORDINATES[name])


def test_roots_of_gates():
    assert np.allclose(gates.SQISW @ gates.SQISW, gates.ISWAP)
    assert np.allclose(gates.SQSW @ gates.SQSW, gates.SWAP)
    assert np.allclose(np.linalg.matrix_power(gates.QTSW, 4), gates.SWAP)
    assert np.allclose(gates.CV @ gates.CV, gates.CNOT)


def test_fractional_gate():
    half_cnot = gates.fractional_gate("CNOT", 0.5)
    assert np.allclose(cartanq.weyl_coordinates(half_cnot), gates.WEYL_COORDINATES["CV"], atol=1e-12)
    assert np.allclose(
        cartanq.weyl_coordinates(gates.fractional_gate("SWAP", 0.25)),
        gates.WEYL_COORDINATES["QTSW"],
        atol=1e-12,
    )
    assert np.allclose(gates.fractional_gate("B", 0.0), np.eye(4))
