"""Pulse-control schemes.

So far: AshN, time-optimal two-qubit gates under any coupling Hamiltonian
(Algorithm 1 of arXiv:2511.06746). :mod:`~cartanq.pulse.ashn` is the scheme
in the device frame, :mod:`~cartanq.pulse.solver` its pulse-parameter
solver in the canonical frame.
"""

from . import ashn, solver
from .ashn import *  # noqa: F403
from .solver import *  # noqa: F403

__all__ = [*ashn.__all__, *solver.__all__]
