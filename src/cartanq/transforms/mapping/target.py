"""Mapping of a circuit onto a device, from the passes of Qiskit and Canopus."""

from __future__ import annotations

from collections.abc import Callable

from qiskit import QuantumCircuit
from qiskit.passmanager import ConditionalController
from qiskit.transpiler import CouplingMap, PassManager, Target, passes

from ..rebase.isa import CanonicalSynthesis
from .canopus import _VF2_OPTIONS, CanopusMapping
from .merge import AbsorbSwaps

__all__ = ["map_to_target"]

_PROTECTION = "cartanq.mapping.final_measurements"


def map_to_target(
    qc: QuantumCircuit,
    target: Target | CouplingMap,
    *,
    method: str = "canopus",
    absorb: bool | None = None,
    cost: Callable | None = None,
    seed: int | None = None,
    layout_trials: int = 60,
    trials: int = 5,
    iterations: int = 2,
    depth_driven: bool = False,
) -> QuantumCircuit:
    """Map a circuit onto a device.

    The circuit is first rebased to canonical and ``u`` gates, one two-qubit gate per block. The
    result has these gates on neighboring qubits, and the SWAPs that the mapping inserts: merged
    into the gates, or explicit, see ``absorb``. A function of :mod:`~cartanq.transforms.rebase`
    then turns them into another gate set. ``result.layout`` tells where the qubits are, and
    ``Operator.from_circuit(result)`` takes it into account.

    Parameters
    ----------
    target:
        The device, as a Qiskit ``Target`` or ``CouplingMap``. Directions are ignored.
    method:
        ``"canopus"`` for :class:`CanopusMapping`, ``"sabre"`` for Qiskit's ``SabreLayout``, which
        minimizes the number of SWAPs.
    absorb:
        Whether to merge the SWAPs into the other gates, as :func:`absorb_swaps` does. By default
        with Canopus, which chooses its SWAPs for that, and not with SABRE. The SWAPs are explicit
        in the result otherwise.
    cost, depth_driven:
        See :class:`CanopusSwap`; without effect on SABRE.
    seed, layout_trials, trials, iterations:
        Seed and extent of the search, see :class:`CanopusMapping`. The arguments of
        ``SabreLayout`` are called ``seed``, ``layout_trials``, ``swap_trials`` and
        ``max_iterations``.
    """
    tasks = [
        passes.Unroll3qOrMore(),
        passes.Collect2qBlocks(),
        passes.ConsolidateBlocks(force_consolidate=True),
        CanonicalSynthesis(),
        passes.Optimize1qGatesDecomposition(basis=["u"]),
        # lest a SWAP acts on a qubit that has been measured
        passes.BarrierBeforeFinalMeasurements(label=_PROTECTION),
    ]
    if method == "canopus":
        tasks.append(
            CanopusMapping(
                target,
                cost,
                seed=seed,
                layout_trials=layout_trials,
                trials=trials,
                iterations=iterations,
                depth_driven=depth_driven,
            )
        )
    elif method == "sabre":
        coupling_map = target.build_coupling_map() if isinstance(target, Target) else target
        embedding = [
            passes.FullAncillaAllocation(coupling_map),
            passes.EnlargeWithAncilla(),
            passes.ApplyLayout(),
        ]
        sabre = passes.SabreLayout(
            coupling_map,
            seed=seed,
            max_iterations=iterations,
            swap_trials=trials,
            layout_trials=layout_trials,
        )
        tasks += [  # as in Qiskit's preset pass managers: a layout without SWAPs, or else SABRE
            passes.VF2Layout(coupling_map, seed=seed, **_VF2_OPTIONS),
            ConditionalController(embedding, condition=lambda p: p["layout"] is not None),
            ConditionalController(sabre, condition=lambda p: p["layout"] is None),
        ]
    else:
        raise ValueError(f"unknown method {method!r}; expected 'canopus' or 'sabre'")
    tasks.append(passes.FilterOpNodes(lambda node: getattr(node.op, "label", None) != _PROTECTION))
    if absorb is None:
        absorb = method == "canopus"
    if absorb:
        tasks += [
            AbsorbSwaps(),
            CanonicalSynthesis(),
            passes.Optimize1qGatesDecomposition(basis=["u"]),
        ]
    return PassManager(tasks).run(qc)
