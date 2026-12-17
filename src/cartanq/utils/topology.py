"""Coupling maps of common device topologies with any number of qubits, as Qiskit ``CouplingMap``.

All of them are bidirectional and connected, and the same size always gives the same device. The
names and the numbering of the qubits are those of the ``phoenix`` compiler.

Qiskit is imported inside the functions, because ``import cartanq`` loads this module but not Qiskit.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from qiskit.transpiler import CouplingMap

__all__ = [
    "gene_all2all_coupling_map",
    "gene_chain_coupling_map",
    "gene_hhex_coupling_map",
    "gene_square_coupling_map",
]


def gene_all2all_coupling_map(size: int) -> CouplingMap:
    """Every qubit is coupled to every other one."""
    return _coupling_map_class(size).from_full(size)


def gene_chain_coupling_map(size: int) -> CouplingMap:
    """A line of qubits."""
    return _coupling_map_class(size).from_line(size)


def gene_square_coupling_map(size: int) -> CouplingMap:
    """The first ``size`` qubits, row by row, of the squarest grid that has so many."""
    coupling_map_class = _coupling_map_class(size)
    rows = math.isqrt(size)
    return coupling_map_class.from_grid(rows, math.ceil(size / rows)).reduce(range(size))


def gene_hhex_coupling_map(size: int) -> CouplingMap:
    """The ``size`` qubits closest to a corner of a heavy-hexagon lattice."""
    coupling_map_class = _coupling_map_class(size)
    distance = 3
    while (lattice := coupling_map_class.from_heavy_hex(distance)).size() < size:
        distance += 2  # the code distance is odd
    qubits = [0]
    for qubit in qubits:  # breadth-first: the list grows on the way
        # sorted, because the order of neighbors() differs from call to call
        qubits += [q for q in sorted(set(lattice.neighbors(qubit))) if q not in qubits]
    return lattice.reduce(sorted(qubits[:size]))


def _coupling_map_class(size: int) -> type[CouplingMap]:
    from qiskit.transpiler import CouplingMap

    if size < 1:
        raise ValueError(f"a device needs at least one qubit, got {size}")
    return CouplingMap
