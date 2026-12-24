"""Rewrite Clifford circuits of canonical and ``u`` gates with CX, iSWAP and named Clifford gates."""

from __future__ import annotations

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate
from qiskit.circuit.library import CXGate, RZGate, SdgGate, SGate, ZGate, iSwapGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit
from qiskit.quantum_info import Operator
from qiskit.transpiler import TransformationPass, passes

from ...gates import CanonicalGate
from .isa import _run_passes

__all__ = ["CliffordSynthesis", "synthesize_clifford_circuit"]


def _template(coordinates: tuple[float, float, float], isa: str) -> QuantumCircuit:
    """The canonical gate with the given coordinates as a circuit over the instruction set."""
    qc = QuantumCircuit(2)
    if coordinates == (0.5, 0.0, 0.0):  # exp(-i π/4 XX)
        qc.h([0, 1])
        qc.s([0, 1])
        qc.h(1)
        qc.cx(0, 1)
        qc.h(0)
    elif coordinates == (0.5, 0.5, 0.0):  # the inverse of iSWAP
        if isa == "stab":
            qc.z(0)
            qc.iswap(0, 1)
            qc.z(0)
        else:
            qc.h(0)
            qc.cx(0, 1)
            qc.cx(1, 0)
            qc.h(1)
            qc.sdg([0, 1])
    else:  # SWAP
        qc.cx(0, 1)
        if isa == "stab":
            qc.sdg(0)
            qc.h(1)
            qc.sdg(1)
            qc.iswap(0, 1)
            qc.h(0)
        else:
            qc.cx(1, 0)
            qc.cx(0, 1)
    overlap = np.vdot(Operator(qc).data, CanonicalGate(*coordinates).to_matrix())
    qc.global_phase = np.angle(overlap)
    return qc


_COORDINATES = ((0.5, 0.0, 0.0), (0.5, 0.5, 0.0), (0.5, 0.5, 0.5))
_TEMPLATES = {isa: [(np.array(c), _template(c, isa)) for c in _COORDINATES] for isa in ("cx", "stab")}
_NATIVE = {"cx": CXGate, "stab": (CXGate, iSwapGate)}
#: diag(1, i^k) for k = 1, 2, 3
_PHASE_GATES = {1: SGate, 2: ZGate, 3: SdgGate}


class CliffordSynthesis(TransformationPass):
    """The transformation behind :func:`synthesize_clifford_circuit`."""

    def __init__(self, isa: str = "cx"):
        super().__init__()
        if isa not in _TEMPLATES:
            raise ValueError(f"unknown instruction set '{isa}', expected 'cx' or 'stab'")
        self.isa = isa

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        for node in dag.op_nodes(Gate):
            if node.num_qubits > 1 and not isinstance(node.op, _NATIVE[self.isa]):
                template = circuit_to_dag(self._template_for(node.op))
                dag.substitute_node_with_dag(node, template, template.qubits)
        dag = passes.Optimize1qGatesDecomposition(basis=["rz", "sx"]).run(dag)
        for node in dag.op_nodes(RZGate):
            angle = float(node.op.params[0])
            k = round(angle / (np.pi / 2))
            if abs(angle - k * np.pi / 2) > 1e-8:
                raise ValueError(
                    f"RZ({angle:.6g}) is not a Clifford gate. The single-qubit gates must be "
                    "Clifford one by one, as in the output of rebase_to_canonical for a Clifford "
                    "circuit."
                )
            dag.global_phase -= k * np.pi / 4  # RZ(kπ/2) = exp(-i kπ/4) diag(1, i^k)
            if k % 4:
                dag.substitute_node(node, _PHASE_GATES[k % 4]())
            else:
                dag.remove_op_node(node)
        return dag

    def _template_for(self, gate: Gate) -> QuantumCircuit:
        if isinstance(gate, CanonicalGate) and not gate.is_parameterized():
            for coordinates, template in _TEMPLATES[self.isa]:
                if np.allclose(gate.params, coordinates, rtol=0, atol=1e-8):
                    return template
        raise ValueError(
            f"expected canonical gates equivalent to CX, iSWAP or SWAP, got {gate.name}"
            f"({', '.join(map(str, gate.params))})"
        )


def synthesize_clifford_circuit(circuit: QuantumCircuit, isa: str = "cx") -> QuantumCircuit:
    """Rewrite a Clifford circuit of canonical and ``u`` gates with named Clifford gates.

    Parameters
    ----------
    circuit:
        A circuit whose canonical gates are Can(0.5, 0, 0), Can(0.5, 0.5, 0) or Can(0.5, 0.5, 0.5)
        and whose single-qubit gates are all Clifford, such as the output of
        :func:`~cartanq.transforms.rebase.rebase_to_canonical` for a Clifford circuit, or of
        :func:`~cartanq.transforms.optimize.logical_optimize` with ``synthesize_tk2=True``.
    isa:
        ``"cx"`` for CX only, or ``"stab"`` to use both CX and iSWAP. The single-qubit gates are
        ``sx``, ``s``, ``sdg`` and ``z``.
    """
    return _run_passes(circuit, CliffordSynthesis(isa))
