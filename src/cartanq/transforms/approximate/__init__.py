"""Circuits resynthesized numerically: fitted to their unitary instead of constructed from it.

* :class:`ThreeQubitSynthesis`: every gate on three qubits as a circuit of
  :func:`~cartanq.synthesis.three_qubit_unitary_to_circuit`.
"""

from .su8syn import ThreeQubitSynthesis

__all__ = ["ThreeQubitSynthesis"]
