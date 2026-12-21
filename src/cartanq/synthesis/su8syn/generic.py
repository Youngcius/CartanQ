"""Synthesis of three-qubit unitaries over any two-qubit gates, by search and numerical fit.

Circuits grow by one two-qubit gate at a time, each followed by free single-qubit gates, and are
fitted to the unitary until one reaches it: the A* search of QSearch (Davis et al., QCE 2020),
which commits to a prefix from time to time as LEAP does (Smith et al., ACM TQC 2023). Three qubits
are few enough to leave out what BQSKit needs for larger unitaries, and with the gates of an SU(4)
instruction set a generic unitary takes six gates, the least possible (arXiv:2511.06746).
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Iterable

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Gate, Parameter
from qiskit.transpiler import CouplingMap

from ...basics.gates import CanonicalGate
from ._fit import Ansatz, fit, gate_model, to_circuit

__all__ = ["three_qubit_unitary_to_circuit"]

_ALL_PAIRS = ((0, 1), (0, 2), (1, 2))
_GREED = 10.0  # weight of the distance against the cost of the gates, as in BQSKit
_TEMPLATE_STARTS = 20


def three_qubit_unitary_to_circuit(
    unitary: np.ndarray,
    gate_set: list[Gate] | None = None,
    costs: list[float] | None = None,
    *,
    template: QuantumCircuit | Iterable[tuple[int, int]] | None = None,
    coupling_map: CouplingMap | Iterable[tuple[int, int]] | None = None,
    tol: float | None = 1e-10,
    max_gates: int = 30,
    window: int | None = 5,
    starts: int | None = None,
    seed: int | None = 0,
) -> QuantumCircuit:
    """Synthesize a three-qubit unitary into two-qubit gates of ``gate_set`` and ``u`` gates.

    The arrangement of the two-qubit gates is searched for, with as low a cost as the search
    finds, or given as ``template``. The single-qubit gates and the free parameters of the
    two-qubit gates are fitted numerically, until rounding errors of about 1e-15 remain.

    Parameters
    ----------
    unitary:
        An 8x8 unitary matrix whose first tensor factor is qubit 0 of the circuit, so that
        ``cartanq.utils.qc2mat(circuit)`` is ``unitary``, global phase included.
    gate_set:
        The two-qubit gates available, with or without free parameters. By default a
        ``CanonicalGate`` with three free parameters, i.e. any two-qubit gate; the circuit then
        has its coordinates in the Weyl chamber.
    costs:
        Costs of the gates, all positive; the search minimizes their sum. By default 1 each.
    template:
        The two-qubit gates and their qubits as a circuit, whose single-qubit gates are ignored,
        or pairs of qubits for the only gate of ``gate_set``. Every gate has parameters of its
        own. Nothing is searched for then, and ``costs``, ``coupling_map``, ``max_gates`` and
        ``window`` are without effect.
    coupling_map:
        The pairs of qubits that two-qubit gates may act on; directions are ignored. By default
        all three.
    tol:
        Infidelity ``1 - |Tr(U† V)| / 8`` up to which a circuit counts as the unitary. With a
        template, None returns the best fit however far it is.
    max_gates:
        The most two-qubit gates that the search tries.
    window:
        Once the best circuit so far is this many gates longer than at the last commitment, the
        search commits to it and forgets all others. None never commits: fewer gates at times,
        but a time that grows exponentially with their number.
    starts:
        Number of starting points for the fit of one arrangement; the first that succeeds ends
        it. By default 1 in a search, where the fit continues that of the shorter circuit, and
        20 for a template.
    seed:
        Seed of the starting points; None for different ones at every call.

    Raises
    ------
    ValueError
        If no circuit within the limits reaches the unitary to ``tol``.

    Examples
    --------
    >>> from qiskit.circuit.library import CCXGate, CXGate
    >>> from qiskit.quantum_info import Operator
    >>> toffoli = Operator(CCXGate()).data
    >>> three_qubit_unitary_to_circuit(toffoli).count_ops()["can"]
    5
    >>> three_qubit_unitary_to_circuit(toffoli, [CXGate()]).count_ops()["cx"]
    6
    """
    target = np.asarray(unitary, dtype=complex)
    if target.shape != (8, 8):
        raise ValueError(f"expected an 8x8 matrix, got shape {target.shape}")
    if not np.allclose(target.conj().T @ target, np.eye(8), atol=1e-8, rtol=0):
        raise ValueError("matrix is not unitary")
    if gate_set is None:
        gate_set = [CanonicalGate(*(Parameter(name) for name in ("tx", "ty", "tz")))]
    rng = np.random.default_rng(seed)

    if template is not None:
        layers = _template_layers(template, gate_set)
        ansatz, error = _fit_template(target, layers, tol, starts or _TEMPLATE_STARTS, rng)
        limits = "the template does not reach"
    else:
        costs = [1.0] * len(gate_set) if costs is None else [float(cost) for cost in costs]
        if len(costs) != len(gate_set) or not gate_set:
            raise ValueError("gate_set and costs must have the same, nonzero length")
        if tol is None or not all(np.isfinite(cost) and cost > 0 for cost in costs):
            raise ValueError("a search needs a tolerance, and costs that are finite and positive")
        models = [(gate_model(gate), cost) for gate, cost in zip(gate_set, costs, strict=True)]
        pairs = _pairs(coupling_map)
        ansatz, error = _search(target, models, pairs, tol, max_gates, window, starts or 1, rng)
        limits = f"no circuit of at most {max_gates} two-qubit gates on the pairs {pairs} reaches"
    if tol is not None and _infidelity(error) > tol:
        raise ValueError(
            f"{limits} the unitary to an infidelity of {tol:g}: "
            f"the best has {_infidelity(error):.3g}"
        )
    return to_circuit(target, ansatz)


def _infidelity(error: float) -> float:
    """``1 - |Tr(U† V)| / 8`` from the Frobenius distance for the best global phase."""
    return error**2 / 16


def _pairs(coupling_map) -> list[tuple[int, int]]:
    if coupling_map is None:
        return list(_ALL_PAIRS)
    edges = coupling_map.get_edges() if isinstance(coupling_map, CouplingMap) else coupling_map
    pairs = sorted({(min(edge), max(edge)) for edge in edges})
    if not pairs or not set(pairs) <= set(_ALL_PAIRS):
        raise ValueError(f"expected pairs of the qubits 0, 1 and 2, got {pairs}")
    return pairs


def _template_layers(template, gate_set: list[Gate]) -> list[tuple]:
    """The pairs ``(gate model, qubits)`` of a template."""
    if isinstance(template, QuantumCircuit):
        if template.num_qubits != 3:
            raise ValueError(f"expected a template on three qubits, got {template.num_qubits}")
        placed = []
        for instruction in template.data:
            qubits = tuple(template.find_bit(qubit).index for qubit in instruction.qubits)
            if not isinstance(instruction.operation, Gate) or len(qubits) > 2:
                raise ValueError(f"a template cannot contain '{instruction.operation.name}'")
            if len(qubits) == 2:
                placed.append((instruction.operation, qubits))
    elif len(gate_set) == 1:
        placed = [(gate_set[0], (int(a), int(b))) for a, b in template]
        if not all(set(qubits) in map(set, _ALL_PAIRS) for _, qubits in placed):
            raise ValueError("expected pairs of the qubits 0, 1 and 2")
    else:
        raise ValueError("pairs of qubits say which gate only if gate_set has one: pass a circuit")
    models: dict[int, object] = {}  # gates that are the same object share their model
    return [(models.setdefault(id(gate), gate_model(gate)), qubits) for gate, qubits in placed]


def _fit_template(target, layers, tol, starts: int, rng) -> tuple[Ansatz, float]:
    """The best fit of an arrangement from up to ``starts`` random points."""
    best = None
    for _ in range(starts):
        ansatz, error = fit(target, Ansatz.random(layers, rng))
        if best is None or error < best[1]:
            best = (ansatz, error)
        if _infidelity(error) <= (tol or 0.0) or error < 1e-12:
            break
    return best


def _search(
    target, models, pairs, tol: float, max_gates: int, window: int | None, starts: int, rng
) -> tuple[Ansatz, float]:
    """The cheapest circuit found that reaches ``target``, else the closest one."""
    unit = min(cost for _, cost in models)
    counter = itertools.count()  # breaks ties in the frontier
    best = _fit_template(target, (), tol, max(starts, 4), rng)
    frontier = [(0.0, next(counter), 0.0, best[0])]
    committed = 0  # number of gates at the last commitment
    while frontier and _infidelity(best[1]) > tol:
        _, _, spent, node = heapq.heappop(frontier)
        for (model, cost), qubits in itertools.product(models, pairs):
            if model.universal and node.layers and node.layers[-1] == (model, qubits):
                continue  # two such gates on the same pair are one
            child, error = fit(target, node.extended(model, qubits, rng))
            if starts > 1 and _infidelity(error) > tol:
                other = _fit_template(target, child.layers, tol, starts - 1, rng)
                child, error = min((child, error), other, key=lambda found: found[1])
            if _infidelity(error) <= tol:
                return _shortened(target, (child, error), tol, max(starts, 2), rng)
            size = len(child.layers)
            if error < best[1]:
                best = (child, error)
                if window is not None and size >= committed + window:
                    committed = size
                    frontier.clear()
            if size < max_gates:
                fidelity = 1 - _infidelity(error)
                estimate = spent + cost + _GREED * unit * np.sqrt(max(0.0, 1 - fidelity**2))
                heapq.heappush(frontier, (estimate, next(counter), spent + cost, child))
    return best


def _shortened(target, found: tuple[Ansatz, float], tol: float, starts: int, rng):
    """A circuit without the gates that the rest can do without.

    The fit of a circuit that just reaches the unitary fails from many starting points, so that
    the search sometimes passes the shortest circuit and finds one with a gate too many.
    """
    position = len(found[0].layers) - 1
    while position >= 0:
        layers = found[0].layers[:position] + found[0].layers[position + 1 :]
        shorter = _fit_template(target, layers, tol, starts, rng)
        if _infidelity(shorter[1]) <= tol:
            found = shorter
        position = min(position, len(found[0].layers)) - 1
    return found
