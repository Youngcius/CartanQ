"""Pulse-control schemes.

So far: AshN, time-optimal two-qubit gates under any coupling Hamiltonian
(Algorithm 1 of arXiv:2511.06746). :mod:`~cartanq.pulse.ashn` is the scheme
in the device frame, :mod:`~cartanq.pulse.solver` its pulse-parameter
solver in the canonical frame. And PMW, single-qubit gates as microwave
pulses with a phase (arXiv:2105.02398), in :mod:`~cartanq.pulse.pmw`.
"""

from . import ashn, pmw, solver
from .ashn import *
from .pmw import *
from .solver import *

__all__ = [*ashn.__all__, *pmw.__all__, *solver.__all__]
