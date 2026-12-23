"""Cost of two-qubit gates over a given gate set, without synthesizing them."""

from __future__ import annotations

import numpy as np
from qiskit.circuit import Gate
from qiskit.quantum_info import Operator
from qiskit.transpiler import Target

from ..utils.weyl import _as_coordinates, canonicalize_coordinates, weyl_coordinates
from .su4syn.generic import _gulps_decomposer

__all__ = ["SynthesisCost"]

_ATOL = 1e-12  # on Weyl coordinates, as in the synthesis functions
#: Gates for which the reach of every sequence is known in closed form.
_KNOWN = {
    "cx": np.pi / 4 * np.array([1, 0, 0]),
    "iswap": np.pi / 4 * np.array([1, 1, 0]),
    "sqisw": np.pi / 8 * np.array([1, 1, 0]),
    "b": np.pi / 8 * np.array([2, 1, 0]),
}


class SynthesisCost:
    """Total cost of the cheapest sequence over ``gate_set`` that realizes a two-qubit gate.

    Single-qubit gates are free. An instance is called with a unitary of shape ``(..., 4, 4)`` or
    Weyl coordinates of shape ``(..., 3)`` in radians, like :meth:`cartanq.AshN.duration`, which is
    the cost of a canonical gate under a coupling Hamiltonian.

    Sets of gates equivalent to {CX}, {iSWAP}, {CX, iSWAP}, {√iSWAP} or {B} are evaluated in closed
    form. Every other set needs the optional package gulps.

    Parameters
    ----------
    gate_set, costs:
        The two-qubit gates available and their costs, for example durations or infidelities.

    Examples
    --------
    >>> from qiskit.circuit.library import CXGate, SwapGate
    >>> SynthesisCost([CXGate()], [1.0])(SwapGate().to_matrix())
    3.0
    """

    def __init__(self, gate_set: list[Gate], costs: list[float]):
        if len(gate_set) != len(costs) or not gate_set:
            raise ValueError("gate_set and costs must have the same, nonzero length")
        if not all(np.isfinite(cost) and cost >= 0 for cost in costs):
            raise ValueError("costs must be finite and nonnegative")
        self.gate_set = list(gate_set)
        self.costs = [float(cost) for cost in costs]
        self._known = self._cheapest_known()
        self._decomposer = None
        if set(self._known) not in ({"cx"}, {"iswap"}, {"cx", "iswap"}, {"sqisw"}, {"b"}):
            self._decomposer = _gulps_decomposer(self.gate_set, self.costs)

    @classmethod
    def from_target(cls, target: Target, qubits: tuple[int, int]) -> SynthesisCost:
        """Cost with the two-qubit gates that a Qiskit ``Target`` has on a pair of qubits.

        Gates count with their durations or, if the target does not give all of them, once each.
        Directions are ignored, and so are gates with free parameters.
        """
        gates = _target_gates(target, qubits)
        if not gates:
            raise ValueError(
                f"the target has no two-qubit gate without parameters on qubits {qubits}: pass the cost of the gates"
            )
        return cls([target.operation_from_name(name) for name, _ in gates], [c for _, c in gates])

    def __call__(self, target) -> np.ndarray | float:
        """The cost of unitaries ``(..., 4, 4)`` or Weyl coordinates ``(..., 3)``, in radians."""
        v = canonicalize_coordinates(_as_coordinates(target))
        if self._decomposer is None:
            cost = self._closed_form(v)
        else:
            cost = self._select(v.reshape(-1, 3)).reshape(v.shape[:-1])
        return float(cost) if cost.ndim == 0 else cost

    def _cheapest_known(self) -> dict[str, float]:
        """Lowest cost per known gate; empty if some gate of the set is not among them."""
        known: dict[str, float] = {}
        for gate, cost in zip(self.gate_set, self.costs):
            v = weyl_coordinates(Operator(gate).data)
            name = next((n for n, w in _KNOWN.items() if np.abs(v - w).max() <= _ATOL), None)
            if name is None:
                return {}
            known[name] = min(cost, known.get(name, np.inf))
        return known

    def _closed_form(self, v: np.ndarray) -> np.ndarray:
        x, y, z = np.moveaxis(v, -1, 0)
        known = self._known
        # ``longest`` reaches every gate; ``others`` are (gates reached, cost) of shorter sequences
        others = [(x <= _ATOL, 0.0)]
        others += [(np.abs(v - _KNOWN[n]).max(axis=-1) <= _ATOL, c) for n, c in known.items()]
        if "b" in known:
            longest = 2 * known["b"]
        elif "sqisw" in known:
            longest = 3 * known["sqisw"]
            others.append((x >= y + np.abs(z) - _ATOL, 2 * known["sqisw"]))
        else:  # iSWAP is CX followed by SWAP: an odd number of them mirrors what CX gates reach
            cx, iswap = known.get("cx", np.inf), known.get("iswap", np.inf)
            longest = 3 * min(cx, iswap)
            others.append((np.abs(z) <= _ATOL, 2 * min(cx, iswap)))
            others.append((x >= np.pi / 4 - _ATOL, cx + iswap))
        cost = np.full(x.shape, longest)
        for reached, shorter in others:
            cost = np.where(reached, np.minimum(cost, shorter), cost)
        return cost

    def _select(self, v: np.ndarray) -> np.ndarray:
        from gulps.invariants import LocalEquivalenceClass

        # GULPS: exp(+iπ/2 (c1 XX + c2 YY + c3 ZZ)), hence the sign of z
        points = v * [2 / np.pi, 2 / np.pi, -2 / np.pi]
        selection = self._decomposer.select([LocalEquivalenceClass(p) for p in points.tolist()])
        return np.array([cost for cost, _ in selection], dtype=float)


def _target_gates(target: Target, qubits: tuple[int, int]) -> tuple[tuple[str, float], ...]:
    """Names and costs of the gates that :meth:`SynthesisCost.from_target` uses."""
    durations: dict[str, float | None] = {}
    for edge in (tuple(qubits), tuple(qubits)[::-1]):
        if target.qargs is not None and edge not in target.qargs:
            continue
        for name in target.operation_names_for_qargs(edge):
            gate = target.operation_from_name(name)
            if isinstance(gate, Gate) and gate.num_qubits == 2 and not gate.is_parameterized():
                properties = target[name].get(edge)
                known = [durations.get(name), properties and properties.duration]
                durations[name] = min((d for d in known if d is not None), default=None)
    if None in durations.values():
        durations = dict.fromkeys(durations, 1.0)
    return tuple(sorted(durations.items()))
