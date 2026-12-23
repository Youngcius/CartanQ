"""Two-qubit gates as Qiskit gates: the canonical gate, √iSWAP, B, and the evolution of an AshN pulse."""

import sys
from math import pi

import numpy as np
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit._utils import with_gate_array
from qiskit.circuit.gate import Gate
from qiskit.circuit.library import UnitaryGate, XXPlusYYGate
from qiskit.circuit.parameterexpression import ParameterExpression, ParameterValueType
from qiskit.circuit.singleton import SingletonGate, stdlib_singleton_key

from ..pulse.ashn import AshNPulse
from ..utils.linalg import SWAP, canonical_unitary

half_pi = pi / 2


class CanonicalGate(Gate):
    r"""Canonical representation of any 2-qubit gate.

    **Circuit symbol:**

    .. code-block:: text
          ┌────────────────┐
        ──┤0               ├──
          │  Can(tx,ty,tz) │
        ──┤1               ├──
          └────────────────┘

    .. math::
        \mathrm{Can}(t_x, t_y, t_z) = e^{- i \frac{\pi}{2}(t_x XX + t_y YY + t_z ZZ)}

    The parameters are Weyl coordinates in units of π/2, so the Weyl chamber is
    0.5 ≥ tx ≥ ty ≥ |tz|. The rest of the package (``canonical_unitary``, ``weyl_coordinates``,
    the KAK decomposition) uses radians, (x, y, z) = π/2 · (tx, ty, tz); :meth:`from_weyl` converts.
    """

    def __init__(
        self, tx: ParameterValueType, ty: ParameterValueType, tz: ParameterValueType, label: str | None = None
    ):
        super().__init__("can", 2, [tx, ty, tz], label=label)

    @classmethod
    def from_weyl(cls, x: float, y: float, z: float, label: str | None = None):
        """The gate ``exp(-i (x XX + y YY + z ZZ))`` from Weyl coordinates in radians."""
        return cls(x / half_pi, y / half_pi, z / half_pi, label=label)

    @property
    def is_xx_rot(self) -> bool:
        """Whether ty = tz = 0 (to 1e-8); False while either of them is an unbound parameter."""
        return all(not isinstance(t, ParameterExpression) and abs(t) < 1e-8 for t in self.params[1:])

    def inverse(self, annotated: bool = False):
        return CanonicalGate(-self.params[0], -self.params[1], -self.params[2])

    def _define(self):
        """
        gate can(theta, phi, lam) q0,q1 {
            rxx(theta) q0, q1;
            ryy(phi) q0, q1;
            rzz(lam) q0, q1;
        }

        gate can(theta, phi, lam) q0,q1 {
            u3(1.5*pi, 0.0, 1.5*pi) q1;
            u3(0.5*pi, 1.5*pi, 0.5*pi) q0;
            cx q1, q0;
            u3(1.5*pi, theta + pi, 0.5*pi) q1;
            u3(pi, 0.0, phi + pi) q0;
            cx q1, q0;
            u3(0.5*pi, 0.0, 0.5*pi) q1;
            u3(0.0, 1.5*pi, lam + 0.5*pi) q0;
            cx q1, q0;
        }
        """
        from qiskit.circuit.library import CXGate, UGate

        tx, ty, tz = self.params
        q = QuantumRegister(2, "q")
        # The global phase makes the circuit equal to the matrix, which matters once the gate is controlled.
        qc = QuantumCircuit(q, name=self.name, global_phase=half_pi * (1 - tx - ty - tz))
        # rules = [
        #     (RXXGate(tx * pi), [q[0], q[1]], []),
        #     (RYYGate(ty * pi), [q[0], q[1]], []),
        #     (RZZGate(tz * pi), [q[0], q[1]], []),
        # ]
        rules = [
            (UGate(1.5 * pi, 0.0, 1.5 * pi), [q[1]], []),
            (UGate(0.5 * pi, 1.5 * pi, 0.5 * pi), [q[0]], []),
            (CXGate(), [q[1], q[0]], []),
            (UGate(1.5 * pi, tx * pi + pi, 0.5 * pi), [q[1]], []),
            (UGate(pi, 0.0, ty * pi + pi), [q[0]], []),
            (CXGate(), [q[1], q[0]], []),
            (UGate(0.5 * pi, 0.0, 0.5 * pi), [q[1]], []),
            (UGate(0.0, 1.5 * pi, tz * pi + 0.5 * pi), [q[0]], []),
            (CXGate(), [q[1], q[0]], []),
        ]
        for instr, qargs, cargs in rules:
            qc._append(instr, qargs, cargs)

        self.definition = qc

    def __array__(self, dtype=None, copy=None):
        """Return a numpy.array for the canonical gate."""
        if copy is False:
            raise ValueError("unable to avoid copy while creating an array as requested")
        return canonical_unitary(*(half_pi * float(t) for t in self.params))

    def __eq__(self, other):
        if isinstance(other, CanonicalGate):
            return self._compare_parameters(other)
        return False


@with_gate_array(
    [
        [1, 0, 0, 0],
        [0, 1 / np.sqrt(2), 1j / np.sqrt(2), 0],
        [0, 1j / np.sqrt(2), 1 / np.sqrt(2), 0],
        [0, 0, 0, 1],
    ]
)
class SQiSWGate(SingletonGate):
    r"""The square root of the iSWAP gate (√iSWAP, SQiSW).

    The SqrtISwap gate is given by the following unitary:

    .. math::

        \begin{pmatrix}
        1 & 0 & 0 & 0 \\
        0 & \frac{1}{\sqrt{2}} & \frac{i}{\sqrt{2}} & 0 \\
        0 & \frac{i}{\sqrt{2}} & \frac{1}{\sqrt{2}} & 0 \\
        0 & 0 & 0 & 1 \\
        \end{pmatrix}
    """

    _singleton_lookup_key = stdlib_singleton_key()

    def __init__(self, label: str | None = None):
        super().__init__("sqisw", 2, [], label=label)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.append(XXPlusYYGate(-np.pi / 2), [0, 1])
        self.definition = qc

    def power(self, exponent: float, annotated: bool = False):
        return XXPlusYYGate(-np.pi / 2 * exponent)

    def __eq__(self, other):
        return isinstance(other, SQiSWGate)


@with_gate_array(
    [
        [np.cos(pi / 8), 0, 0, 1j * np.sin(pi / 8)],
        [0, np.cos(3 * pi / 8), 1j * np.sin(3 * pi / 8), 0],
        [0, 1j * np.sin(3 * pi / 8), np.cos(3 * pi / 8), 0],
        [1j * np.sin(pi / 8), 0, 0, np.cos(pi / 8)],
    ]
)
class BGate(SingletonGate):
    r"""B gate.

    A fixed two-qubit entangling gate with canonical coordinates
    :math:`\left(-\frac{1}{2}, -\frac{1}{4}, 0\right)`.

    Matrix representation:

    .. math::

        B = \begin{pmatrix}
                \cos\frac{\pi}{8} & 0 & 0 & i\sin\frac{\pi}{8} \\
                0 & \cos\frac{3\pi}{8} & i\sin\frac{3\pi}{8} & 0 \\
                0 & i\sin\frac{3\pi}{8} & \cos\frac{3\pi}{8} & 0 \\
                i\sin\frac{\pi}{8} & 0 & 0 & \cos\frac{\pi}{8}
            \end{pmatrix}
    """

    _singleton_lookup_key = stdlib_singleton_key()

    def __init__(self, label: str | None = None):
        super().__init__("b", 2, [], label=label)

    def _define(self):
        """Decompose into a canonical gate with parameters (-1/2, -1/4, 0)."""
        qc = QuantumCircuit(2, name=self.name)
        qc.append(CanonicalGate(-0.5, -0.25, 0), [0, 1])
        self.definition = qc

    def power(self, exponent: float, annotated: bool = False):
        return CanonicalGate(-0.5 * exponent, -0.25 * exponent, 0)

    def __eq__(self, other):
        return isinstance(other, BGate)


class AshNGate(Gate):
    r"""What a device does while an AshN pulse is on.

    .. math::
        \mathrm{AshN} = e^{-i \tau (H + h_1 \otimes I + I \otimes h_2)}

    :math:`H` is the coupling of the device, and :math:`\tau` and the local drives :math:`h_1, h_2` are those of an
    :class:`~cartanq.AshNPulse`. The gate is the target of the pulse up to single-qubit gates: ``pulse.b1`` and
    ``pulse.b2`` before it and ``pulse.a1`` and ``pulse.a2`` after it make it the target, see
    :func:`~cartanq.transforms.lowering.lower_to_ashn`.

    The first qubit of the gate is qubit 1 of the pulse, the first tensor factor of its matrices. The parameters of
    the gate are ``tau``, ``omega1``, ``omega2`` and ``delta`` of the pulse, which are in the canonical frame of the
    coupling; ``pulse.h1`` and ``pulse.h2`` are the drives in the frame of the device. A drawing of a circuit shows
    ``tau`` and ``delta`` only, OpenQASM has all four.
    """

    def __init__(self, pulse: AshNPulse, label: str | None = None):
        super().__init__("ashn", 2, [pulse.tau, pulse.omega1, pulse.omega2, pulse.delta], label=label)
        self.pulse = pulse

    @property
    def params(self):
        """``[tau, omega1, omega2, delta]``; the drawers of Qiskit get ``[tau, delta]``."""
        # The drawers print every parameter of a gate and have no option to leave some out, so they are told
        # apart by the module that asks.
        if sys._getframe(1).f_globals.get("__name__", "").startswith("qiskit.visualization."):
            return [self._params[0]]
        return self._params

    @params.setter
    def params(self, parameters):
        Gate.params.fset(self, parameters)

    def _define(self):
        qc = QuantumCircuit(2, name=self.name)
        qc.append(UnitaryGate(np.asarray(self)), [0, 1])
        self.definition = qc

    def __array__(self, dtype=None, copy=None):
        """The matrix in the order of Qiskit, where the first qubit of a gate is the last tensor factor."""
        if copy is False:
            raise ValueError("unable to avoid copy while creating an array as requested")
        return np.asarray(SWAP @ self.pulse.evolution() @ SWAP, dtype=dtype)

    def __eq__(self, other):
        if not isinstance(other, AshNGate):
            return False
        return all(
            np.allclose(getattr(self.pulse, name), getattr(other.pulse, name), rtol=0, atol=1e-10)
            for name in ("tau", "coupling", "h1", "h2")
        )
