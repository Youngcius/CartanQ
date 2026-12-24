"""From gates to pulses.

Under the coupling of a device, an AshN pulse (arXiv:2511.06746) makes a two-qubit gate up to
single-qubit gates in the shortest time possible. :class:`AshNLowering` replaces every two-qubit
gate of a circuit by the evolution of its pulse, an :class:`~cartanq.gates.AshNGate`, between
these single-qubit gates. :class:`PMWLowering` replaces single-qubit gates by microwave pulses
with a phase, ``RGate`` s with the angles π/2 and π (:mod:`cartanq.pulse.pmw`), and leaves
rotations about Z only where they are changes of the frame.

:func:`lower_to_ashn` does both for a circuit. The result is a Qiskit circuit and the same unitary.
With ``pmw_decompose=False`` the single-qubit gates stay ``u`` gates. For the sequence
Z·X90·Z·X90·Z with virtual Z gates, run Qiskit's
``Optimize1qGatesDecomposition(basis=["rz", "sx", "x"])`` on that; its ``rz`` gates are then
changes of the frame, which the evolution of an AshN pulse in general does not let pass.
"""

from __future__ import annotations

import cmath
import contextlib
from collections.abc import Mapping

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Barrier, Gate, Measure
from qiskit.circuit.library import RGate, RZGate
from qiskit.converters import circuit_to_dag
from qiskit.dagcircuit import DAGCircuit, DAGOpNode
from qiskit.exceptions import QiskitError
from qiskit.quantum_info import Operator
from qiskit.transpiler import TransformationPass, passes
from qiskit.transpiler.exceptions import TranspilerError

from ..gates import AshNGate
from ..linalg import I2, PAULIS, SWAP, Z, _matrix_key
from ..pulse.ashn import AshN, AshNPulse
from ..pulse.pmw import _about, _pulses_up_to_rotation, pmw_pulses
from ..pulse.solver import DEFAULT_MAX_DRIVE_ANGLE
from .rebase.isa import _run_passes, _single_qubit_passes

__all__ = ["AshNLowering", "PMWLowering", "lower_to_ashn"]

_PASSING_ATOL = 1e-9  # on what a rotation leaves on both qubits behind a two-qubit gate


def _scheme(coupling) -> AshN:
    return coupling if isinstance(coupling, AshN) else AshN(coupling)


class AshNLowering(TransformationPass):
    """Replace two-qubit gates by AshN pulses and the single-qubit gates around them.

    A gate becomes the :class:`~cartanq.gates.AshNGate` of its pulse, with ``unitary`` gates on
    both qubits before and after it. The pulse is for the gate itself, without gate mirroring,
    which would exchange the two qubits for the rest of the circuit. A gate that is a product of
    single-qubit gates needs no pulse. Gates that are :class:`~cartanq.gates.AshNGate` s
    already stay.

    Parameters
    ----------
    coupling:
        The coupling of the device: an :class:`~cartanq.AshN` scheme, or the coefficients
        ``(a, b, c)`` of ``a XX + b YY + c ZZ``, for all pairs of qubits. The first tensor factor
        of its Hamiltonian is the qubit with the lower index, which is the first qubit of the
        :class:`~cartanq.gates.AshNGate`. A dictionary gives the coupling of every pair of
        qubits ``(p, q)`` by itself, with ``p`` as the first tensor factor. A matrix has to be
        in an :class:`~cartanq.AshN` scheme, since Qiskit compares the arguments of a pass.
    max_drive_angle:
        Bound on the drive of a pulse, see :func:`cartanq.pulse.solve_pulse`.

    Raises
    ------
    cartanq.pulse.SingularTargetError
        If a gate has no pulse within ``max_drive_angle``.
    """

    def __init__(self, coupling, *, max_drive_angle: float = DEFAULT_MAX_DRIVE_ANGLE):
        super().__init__()
        self.max_drive_angle = max_drive_angle
        if isinstance(coupling, Mapping):
            self._schemes: AshN | dict[tuple[int, int], AshN] = {}
            for (p, q), value in coupling.items():
                scheme = _scheme(value)
                if p > q:
                    scheme = AshN(SWAP @ scheme.coupling @ SWAP)
                self._schemes[min(p, q), max(p, q)] = scheme
        else:
            self._schemes = _scheme(coupling)
        self._pulses: dict[tuple, AshNPulse] = {}

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        for node in dag.op_nodes(Gate):
            if node.num_qubits != 2 or isinstance(node.op, AshNGate):
                continue
            if node.op.is_parameterized():
                raise ValueError(f"cannot lower gate '{node.op.name}' with unbound parameters")
            first, second = (dag.find_bit(qubit).index for qubit in node.qargs)
            # Qiskit: the first tensor factor is the second qubit of a gate. Here it is to be the
            # qubit with the lower index, which is qubit 0 of the circuit below.
            unitary = Operator(node.op).data
            if first < second:
                unitary = SWAP @ unitary @ SWAP
            pulse = self._pulse((min(first, second), max(first, second)), unitary)
            block = QuantumCircuit(2, global_phase=cmath.phase(pulse.global_phase))
            block.unitary(pulse.b1, 0)
            block.unitary(pulse.b2, 1)
            if pulse.tau > 0:
                block.append(AshNGate(pulse), [0, 1])
            block.unitary(pulse.a1, 0)
            block.unitary(pulse.a2, 1)
            block = circuit_to_dag(block)
            wires = block.qubits if first < second else block.qubits[::-1]
            dag.substitute_node_with_dag(node, block, wires)
        return dag

    def _pulse(self, pair: tuple[int, int], unitary: np.ndarray) -> AshNPulse:
        """The pulse for a unitary whose first tensor factor is the first qubit of ``pair``.

        Unitaries that are equal up to round-off share one pulse.
        """
        scheme = self._schemes
        key = _matrix_key(unitary)
        if isinstance(scheme, dict):
            if pair not in scheme:
                raise TranspilerError(f"no coupling is given for the qubits {pair}")
            scheme, key = scheme[pair], (pair, key)
        if key not in self._pulses:
            self._pulses[key] = scheme.implement(unitary, max_drive_angle=self.max_drive_angle)
        return self._pulses[key]


def _on(matrix: np.ndarray, qubit: int) -> np.ndarray:
    """A single-qubit operator on the first (0) or second qubit of two."""
    return np.kron(matrix, I2) if qubit == 0 else np.kron(I2, matrix)


def _part(operator: np.ndarray, qubit: int) -> np.ndarray:
    """The single-qubit operator ``A`` of ``A ⊗ I`` (``qubit = 0``) or ``I ⊗ A``."""
    return np.einsum("ikjk->ij" if qubit == 0 else "kikj->ij", operator.reshape(2, 2, 2, 2)) / 2


def _passing(unitary: np.ndarray) -> list[tuple | None]:
    """The rotations that a two-qubit gate lets pass, for each of its qubits.

    A rotation on one qubit passes if it is a rotation on one qubit behind the gate as well. For a
    gate ``G`` whose first qubit is the first tensor factor, the entry of a qubit is

    * ``("axis", N, other, M)`` if the rotations about one axis pass: ``G N = M G`` with the
      generator ``N`` on the qubit and ``M`` on the qubit ``other``. These are the gates with the
      Weyl coordinates ``(x, 0, 0)`` and ``(π/4, π/4, z)``;
    * ``("all", other, move)`` if all gates pass, as through a SWAP: ``G K = move(K) G``;
    * ``None`` if none does.
    """
    found: list[tuple | None] = []
    for qubit in (0, 1):
        images = [unitary @ _on(pauli, qubit) @ unitary.conj().T for pauli in PAULIS]
        # What a rotation axis leaves on both qubits: the axes that leave nothing pass.
        both = np.array(
            [[np.vdot(np.kron(a, b), image).real / 4 for a in PAULIS for b in PAULIS] for image in images]
        )
        _, weights, axes = np.linalg.svd(both.T)
        passing = int(np.sum(weights < _PASSING_ATOL))
        if passing not in (1, 3):
            found.append(None)
            continue
        axis = axes[-1] * np.sign(axes[-1][np.argmax(np.abs(axes[-1]))])
        image = sum(component * matrix for component, matrix in zip(axis, images))
        other = max((0, 1), key=lambda index: np.linalg.norm(_part(image, index)))
        if passing == 3:

            def move(gate, qubit=qubit, other=other):
                return _part(unitary @ _on(gate, qubit) @ unitary.conj().T, other)

            found.append(("all", other, move))
        else:
            generator = sum(component * pauli for component, pauli in zip(axis, PAULIS))
            found.append(("axis", generator, other, _part(image, other)))
    return found


def _single_qubit_matrix(node: DAGOpNode) -> np.ndarray | None:
    """The matrix of a single-qubit gate without unbound parameters, else ``None``."""
    op = node.op
    if not isinstance(op, Gate) or op.num_qubits != 1 or node.cargs or op.is_parameterized():
        return None
    try:
        return np.asarray(op.to_matrix(), dtype=complex)
    except QiskitError:
        return None


class _Surroundings:
    """What is behind the operations of a circuit on each qubit."""

    def __init__(self, dag: DAGCircuit):
        self._order = {qubit: list(dag.nodes_on_wire(qubit, only_ops=True)) for qubit in dag.qubits}
        self._place = {
            (node._node_id, qubit): position
            for qubit, nodes in self._order.items()
            for position, node in enumerate(nodes)
        }
        self._passing: dict[int, list | None] = {}
        self.counts: dict[tuple, int] = {}  # of pulses, for PMWLowering

    def _next(self, node: DAGOpNode, qubit) -> DAGOpNode | None:
        nodes, position = self._order[qubit], self._place[node._node_id, qubit] + 1
        return nodes[position] if position < len(nodes) else None

    def run_behind(self, node: DAGOpNode, qubit) -> tuple[np.ndarray, DAGOpNode | None]:
        """The single-qubit gates behind an operation on a qubit, as a matrix, and what ends them."""
        matrix = I2
        while (node := self._next(node, qubit)) is not None:
            single = _single_qubit_matrix(node)
            if single is None:
                break
            matrix = single @ matrix
        return matrix, node

    def leftover(self, node: DAGOpNode | None, qubit) -> tuple:
        """What the gates on a qubit in front of an operation may leave over.

        ``node`` is ``None`` at the end of the circuit. ``("z",)``: a rotation about Z, in front of
        a measurement and at the end, also if only barriers are in between. ``("axis", N, other,
        M)`` and ``("all", other, move)``: what the two-qubit gate lets pass, see :func:`_passing`,
        with the qubit ``other`` of the circuit. ``("none",)`` otherwise.
        """
        if node is None or isinstance(node.op, Measure):
            return ("z",)
        if isinstance(node.op, Barrier):
            behind = self._next(node, qubit)
            if behind is None or isinstance(behind.op, (Barrier, Measure)):
                return self.leftover(behind, qubit)
            return ("none",)
        if node._node_id not in self._passing:
            self._passing[node._node_id] = None
            op = node.op
            if isinstance(op, Gate) and op.num_qubits == 2 and not node.cargs and not op.is_parameterized():
                # Qiskit: the first tensor factor is the second qubit of a gate.
                with contextlib.suppress(QiskitError):
                    self._passing[node._node_id] = _passing(SWAP @ Operator(op).data @ SWAP)
        passing = self._passing[node._node_id]
        found = passing[node.qargs.index(qubit)] if passing else None
        if found is None:
            return ("none",)
        if found[0] == "all":
            return ("all", node.qargs[found[1]], found[2])
        return ("axis", found[1], node.qargs[found[2]], found[3])


class PMWLowering(TransformationPass):
    """Replace single-qubit gates by microwave pulses with a phase.

    Gates that follow each other on a qubit are multiplied first. The pulses are ``RGate`` s with
    the angles π/2 and π, those of :func:`~cartanq.pulse.pmw_pulses`: at most three for such a run
    of gates, or four without π pulses. Gates with unbound parameters stay.

    With ``virtual_z`` a run takes two π/2 pulses at most where it may leave a rotation over
    (arXiv:2608.24084):

    * a rotation about Z at the end of a qubit and in front of a measurement. It stays as an
      ``rz`` gate, which is a change of the frame and no pulse;
    * a rotation about the axis that the two-qubit gate behind the run lets pass. It becomes part
      of the gates behind that gate. Gates with the Weyl coordinates ``(x, 0, 0)`` and
      ``(π/4, π/4, z)`` have such an axis, CZ and iSWAP among them, and all gates pass a SWAP.

    A rotation is moved through a two-qubit gate only if that does not take more pulses, counted
    over the next runs of gates behind it.

    Parameters
    ----------
    pi_pulse:
        Whether π pulses are available, see :func:`~cartanq.pulse.pmw_pulses`.
    virtual_z:
        Whether rotations may be left over. If not, the result has no ``rz`` gate, and every run
        takes the pulses of :func:`~cartanq.pulse.pmw_pulses`.
    """

    #: How many runs of gates behind a run are looked at before a rotation is moved there, and
    #: through how many gates a gate that passes as a whole is followed.
    _DEPTH, _HOPS = 2, 16

    def __init__(self, pi_pulse: bool = True, virtual_z: bool = True):
        super().__init__()
        self.pi_pulse = pi_pulse
        self.virtual_z = virtual_z

    def run(self, dag: DAGCircuit) -> DAGCircuit:
        result = dag.copy_empty_like()
        surroundings = _Surroundings(dag) if self.virtual_z else None
        waiting: dict = {}  # the gates on a qubit that are not lowered yet, as a matrix
        for node in dag.topological_op_nodes():
            single = _single_qubit_matrix(node)
            if single is not None:
                qubit = node.qargs[0]
                waiting[qubit] = single @ waiting[qubit] if qubit in waiting else single
                continue
            moved: dict = {}
            for qubit in node.qargs:
                if qubit in waiting:
                    moved.update(self._lower(result, surroundings, qubit, waiting.pop(qubit), node))
            result.apply_operation_back(node.op, node.qargs, node.cargs, check=False)
            waiting.update(moved)
        for qubit in dag.qubits:
            if qubit in waiting:
                self._lower(result, surroundings, qubit, waiting.pop(qubit), None)
        return result

    def _lower(self, result: DAGCircuit, surroundings, qubit, unitary: np.ndarray, node) -> dict:
        """Append the pulses for the gates in front of ``node``; return what moves behind it."""
        plan = self._plan(surroundings, unitary, node, qubit, self._DEPTH, self._HOPS)
        _, pulses, phase, angle, moved = plan
        for pulse_angle, pulse_phase in pulses:
            result.apply_operation_back(RGate(pulse_angle, pulse_phase), [qubit], check=False)
        result.global_phase += phase
        if angle:
            result.apply_operation_back(RZGate(angle), [qubit], check=False)
        return dict([moved]) if moved else {}

    def _plan(self, surroundings, unitary: np.ndarray, node, qubit, depth: int, hops: int) -> tuple:
        """The way with the fewest pulses for the gates on a qubit in front of ``node``.

        Returns the number of pulses, the pulses, their phase, the angle of an ``rz`` gate behind
        them, and the qubit and the gate that move behind ``node`` or ``None``. The number counts
        the pulses that the next run of gates takes more because of what moves there as well, and
        so on for ``depth`` further runs and ``hops`` gates that a gate passes without a pulse.
        """
        plain, phase = pmw_pulses(unitary, self.pi_pulse)
        leftover = surroundings.leftover(node, qubit) if surroundings and plain else ("none",)
        if leftover[0] == "none":
            return len(plain), plain, phase, 0.0, None
        if leftover[0] == "z":
            ways = _pulses_up_to_rotation(unitary, Z, self.pi_pulse)
            angle, pulses, phase = min(ways, key=lambda way: (len(way[1]), round(abs(way[0]), 9)))
            return len(pulses), pulses, phase, -angle, None
        if leftover[0] == "all":
            _, other, move = leftover
            options = [([], 0.0, move(unitary)), (plain, phase, None)]
        else:
            _, generator, other, image = leftover
            ways = _pulses_up_to_rotation(unitary, generator, self.pi_pulse)
            ways.sort(key=lambda way: (len(way[1]), round(abs(way[0]), 9)))
            options = [(pulses, phase, _about(image, -angle) if angle else None) for angle, pulses, phase in ways]

        best = None
        for pulses, phase, moved in options:
            if best is not None and len(pulses) >= best[0]:
                break  # what moves hardly ever saves pulses behind the gate
            count = len(pulses)
            if moved is not None:
                further = (depth - 1, hops) if pulses else (depth, hops - 1)
                if min(further) >= 0:
                    count += self._more(surroundings, moved, node, other, *further)
            if best is None or count < best[0]:
                best = (count, pulses, phase, 0.0, (other, moved) if moved is not None else None)
        return best

    def _more(self, surroundings, gate: np.ndarray, node, qubit, depth: int, hops: int) -> int:
        """How many more pulses the gates behind ``node`` take with ``gate`` in front of them."""
        behind, end = surroundings.run_behind(node, qubit)
        key = (node._node_id, qubit, depth)
        if key not in surroundings.counts:
            surroundings.counts[key] = self._plan(surroundings, behind, end, qubit, depth, hops)[0]
        with_gate = self._plan(surroundings, behind @ gate, end, qubit, depth, hops)[0]
        return with_gate - surroundings.counts[key]


def _lowering_passes(coupling, max_drive_angle: float) -> list:
    """One gate per block of gates on two qubits, as in a rebase, and its AshN pulse."""
    if isinstance(coupling, Mapping):
        coupling = {pair: _scheme(value) for pair, value in coupling.items()}
    else:
        coupling = _scheme(coupling)
    return [
        passes.Unroll3qOrMore(),
        passes.Collect2qBlocks(),
        passes.ConsolidateBlocks(force_consolidate=True),
        AshNLowering(coupling, max_drive_angle=max_drive_angle),
    ]


def lower_to_ashn(
    circuit: QuantumCircuit,
    coupling,
    *,
    pmw_decompose: bool = True,
    pi_pulse: bool = True,
    virtual_z: bool = True,
    max_drive_angle: float = DEFAULT_MAX_DRIVE_ANGLE,
) -> QuantumCircuit:
    """Replace the gates of a circuit by pulses: AshN pulses and microwave pulses.

    The result has one :class:`~cartanq.gates.AshNGate` per block of gates on two qubits and, for
    the single-qubit gates, ``RGate`` s with the angles π/2 and π: microwave pulses with a phase,
    see :class:`PMWLowering`. Rotations about Z stay only at the end of a qubit and in front of
    measurements, as ``rz`` gates, where they are changes of the frame. The result is the same
    unitary, global phase included, and acts on the same pairs of qubits, so that a mapped circuit
    stays mapped. Gates on three or more qubits are unrolled first. Measurements, barriers and
    resets stay where they are.

    Parameters
    ----------
    circuit:
        The circuit.
    coupling:
        The coupling of the device, see :class:`AshNLowering`; a 4x4 Hermitian matrix as well.
    pmw_decompose:
        Whether the single-qubit gates become microwave pulses. If not, they stay ``u`` gates,
        which a device does not play as they are.
    pi_pulse, virtual_z:
        Those of :class:`PMWLowering`.
    max_drive_angle:
        That of :class:`AshNLowering`.
    """
    single_qubit = [PMWLowering(pi_pulse, virtual_z)] if pmw_decompose else _single_qubit_passes()
    return _run_passes(circuit, *_lowering_passes(coupling, max_drive_angle), *single_qubit)
