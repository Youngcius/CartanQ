"""Coupling maps of common topologies."""

import pytest

pytest.importorskip("qiskit")

from cartanq import utils

GENERATORS = {
    "full": utils.full_coupling_map,
    "chain": utils.chain_coupling_map,
    "heavy_hex": utils.heavy_hex_coupling_map,
    "square": utils.square_coupling_map,
}


def edges(coupling_map):
    return sorted({tuple(sorted(edge)) for edge in coupling_map.get_edges()})


@pytest.mark.parametrize("generate", GENERATORS.values(), ids=GENERATORS)
def test_size_connectivity_and_reproducibility(generate):
    for size in (1, 2, 3, 4, 7, 11, 19, 20, 27):
        device = generate(size)
        assert device.size() == size
        assert device.is_connected()
        assert device.is_symmetric
        assert all(edges(generate(size)) == edges(device) for _ in range(5))
    with pytest.raises(ValueError, match="at least one qubit"):
        generate(0)


def test_edges():
    assert edges(utils.chain_coupling_map(4)) == [(0, 1), (1, 2), (2, 3)]
    assert edges(utils.square_coupling_map(5)) == [(0, 1), (0, 3), (1, 2), (1, 4), (3, 4)]
    assert len(edges(utils.full_coupling_map(6))) == 15


def test_heavy_hexagon_has_degree_three_at_most():
    for size in range(1, 40):
        pairs = edges(utils.heavy_hex_coupling_map(size))
        assert max([sum(q in pair for pair in pairs) for q in range(size)]) <= 3
