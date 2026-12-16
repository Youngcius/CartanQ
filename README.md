# CartanQ

A Cartan-based toolkit for quantum compilation and pulse control: SU(4) circuit synthesis,
canonical-gate qubit routing, and AshN pulse implementation.

So far it contains the synthesis of two-qubit unitaries over several two-qubit gates, the rebase of
whole circuits to these gates (see [Synthesis and rebase](#synthesis-and-rebase)), and the pulse
part: time-optimal pulse control for arbitrary two-qubit gates under an arbitrary coupling
Hamiltonian. The pulse part implements the gate scheme of **Algorithm 1** in

> Z. Yang, D. Ding, Q. Ye, C. Huang, J. Chen, Y. Xie,
> *Reconfigurable Quantum Instruction Set Computers for High Performance Attainable on Hardware*,
> [arXiv:2511.06746](https://arxiv.org/abs/2511.06746).

The paper calls the algorithm *genAshN*, a generalization of the AshN scheme (ASPLOS '24) to
arbitrary couplings. Here it is simply called **AshN**.

Given a two-qubit coupling Hamiltonian `H` and a target `U ∈ U(4)`, the scheme returns constant
single-qubit drives `H1`, `H2`, the shortest possible interaction time `τ`, and single-qubit
corrections such that

```
U = (A1 ⊗ A2) · exp(-i τ (H + H1 ⊗ I + I ⊗ H2)) · (B1 ⊗ B2)
```

The pulse part was written from the text of the paper alone; the paper's artifact code was
not consulted.

## Installation

```bash
pip install -e .                  # numpy, scipy and qiskit
pip install -e ".[tket,gulps]"    # + TKET and GULPS, for the functions that use them
pip install -e ".[test]"          # + pytest, cirq-core, TKET and GULPS
pip install -e ".[notebook]"      # + cirq-core, matplotlib, weylchamber, pylatexenc and Jupyter execution for the examples
```

Python ≥ 3.10. The package itself runs on NumPy 1.24+ and 2.x; the AshN notebook draws its Weyl-chamber
figures with [`weylchamber`](https://github.com/qucontrol/weylchamber), which requires NumPy < 2.
Haar-random gates in the tests and the notebooks come from `cirq.testing.random_unitary`; the
package itself does not import Cirq. Qiskit is needed by `cartanq.basics`,
`cartanq.synthesis` and `cartanq.transforms`. `import cartanq` alone does not load it; these subpackages are
loaded on first use, e.g. by `cartanq.synthesis.two_qubit_unitary_to_b_circuit(U)`.

## Quick start

```python
import numpy as np
from qiskit.circuit.library import CXGate
import cartanq

scheme = cartanq.AshN(cartanq.xy_coupling(g=1.0))     # H = g/2 (XX + YY)
pulse = scheme.implement(CXGate())                    # any 4×4 unitary, or an object that converts to one

pulse.tau                    # 1.5708 = π/(2g), √2 faster than the CZ-based CNOT
pulse.subscheme              # Subscheme.ND
pulse.omega1, pulse.omega2, pulse.delta          # 0.9682, 0.9682, 0.0
pulse.h1, pulse.h2           # drive Hamiltonians on qubit 1 and qubit 2
pulse.a1, pulse.a2, pulse.b1, pulse.b2           # single-qubit corrections
np.allclose(pulse.unitary(), CXGate())           # True
```

Qubit 1 of a pulse is the first tensor factor. Qiskit orders the factors the other way round, so for a
Qiskit gate `a1`, `b1`, `h1` belong to its second qubit (`q[1]`) and `a2`, `b2`, `h2` to its first (`q[0]`).

Any Hermitian 4×4 matrix works as a coupling, including single-qubit terms, which the drives
cancel:

```python
import cirq

H = cartanq.random_hermitian(4, 1)                   # second argument: seed or numpy Generator
U = cirq.testing.random_unitary(4, random_state=2)   # Haar-random target
pulse = cartanq.implement(U, H)
pulse.infidelity()                  # < 1e-14
```

## What is in the package

| Module | Contents |
|---|---|
| `cartanq.pulse.ashn` | `AshN` (the scheme for one device coupling), `AshNPulse` (the result), `implement` |
| `cartanq.pulse.solver` | `solve_pulse`, `gate_duration`, `select_subscheme`: lines 3–32 of Algorithm 1 in the canonical frame |
| `cartanq.utils.weyl` | KAK decomposition `canonical_decompose`, `weyl_coordinates`, `mirror_coordinates` |
| `cartanq.utils.hamiltonian` | `normal_form` of a coupling Hamiltonian, `xy_coupling`, `xx_coupling` |
| `cartanq.utils.linalg` | Pauli matrices, `canonical_unitary`, random Hermitian matrices, fidelity helpers |
| `cartanq.utils.circuit` | `qc2mat`: the matrix of a Qiskit circuit in the qubit order of this package |
| `cartanq.basics.gates` | Qiskit gates `CanonicalGate`, `SQiSWGate`, `BGate`. `CanonicalGate(tx, ty, tz)` takes Weyl coordinates in units of π/2; `CanonicalGate.from_weyl(x, y, z)` takes them in radians, like the rest of the package |
| `cartanq.synthesis` | `two_qubit_unitary_to_{sqisw,b,canonical,zzphase,custom}_circuit`: a 4×4 unitary as a Qiskit circuit over one family of two-qubit gates |
| `cartanq.transforms.rebase` | `rebase_to_{canonical,sqisw,b,zzphase,custom,tk2}` for whole circuits, `normalize_canonical`, `synthesize_clifford_circuit`, `logical_optimize`, conversions between Qiskit and TKET |

Useful calls beyond `implement`:

```python
scheme.duration(U)                       # optimal gate time; accepts batches (..., 4, 4) or (..., 3)
scheme.subscheme(U)                      # ND, EA+ or EA-
scheme.solve(U)                          # control parameters only, in the canonical frame
scheme.implement(U, mirror=True)         # realize SWAP · U instead (gate mirroring)
scheme.implement(U, mirror="auto")       # mirror only near-identity or singular targets
```

## Synthesis and rebase

```python
from qiskit import QuantumCircuit
from cartanq.synthesis import two_qubit_unitary_to_sqisw_circuit
from cartanq.transforms.rebase import rebase_to_canonical, rebase_to_sqisw

two_qubit_unitary_to_sqisw_circuit(U)    # at most three √iSWAP gates, two if x ≥ y + |z|

circuit = QuantumCircuit(3)
circuit.h(0)
circuit.cx(0, 1)
circuit.cx(1, 2)
rebase_to_sqisw(circuit).count_ops()     # {'u': 11, 'sqisw': 4}
rebase_to_canonical(circuit)             # CanonicalGate and u gates
```

The synthesis functions follow the convention below: the first tensor factor of `U` is qubit 0 of the
circuit, so `cartanq.utils.qc2mat(circuit)` equals `U`, global phase included. The rebase functions
take and return ordinary Qiskit circuits.

## Conventions

They follow the main text of the paper.

* Canonical gate `Can(x, y, z) = exp(-i (x XX + y YY + z ZZ))`; Weyl chamber
  `π/4 ≥ x ≥ y ≥ |z|` with `z ≥ 0` when `x = π/4`.
* Coupling normal form `H ≃ a XX + b YY + c ZZ` with `a ≥ b ≥ |c|`; strength `g = a + b + |c|`.
* Drives in the canonical frame: `H1 = (Ω1 + Ω2) X + δ Z`, `H2 = (Ω1 − Ω2) X + δ Z`;
  Rabi amplitudes `A1 = −2 (Ω1 + Ω2)`, `A2 = −2 (Ω1 − Ω2)`.
* Subschemes: **ND** (`δ = 0`), **EA+** (`Ω1 = 0`), **EA−** (`Ω2 = 0`).
* Tensor products are `np.kron(A, B)` with `A` acting on qubit 1.

## How the solver works

* **Duration and subscheme** (lines 3–11) are closed-form: `τ = max(τ0, τ+, τ−)`, minimized over
  the two locally equivalent targets `(x, y, z)` and `(π/2 − x, y, −z)`.
* **ND** (lines 12–15) reduces to two scalar equations `sinc(S τ) = sin(θ) / (k τ)`, solved by
  bracketing.
* **EA±** (lines 16–31) need the root of one complex equation in `(α, β)`. The solver finds
  *all* roots in a window of `β` that provably contains the cheapest one (sign-change and
  local-minimum seeding on a grid, then Newton), and returns the root with the smallest
  `|Ω| + |δ|`, as the paper prescribes. The equation is evaluated in a form without removable
  singularities and without cancellation for short gates.
* **Polishing.** For targets with a degenerate spectrum (e.g. all powers of SWAP) the root is a
  double root and the equation fixes it to ~1e-8 only. Such solutions are refined by minimizing
  the realized Weyl-coordinate error, which restores ~1e-15.

### Two things to know

* **Near-identity gates** need drives growing like `1/τ`. The paper's remedy is gate mirroring
  (`mirror=True` or `"auto"`). The threshold `r = 0.3` used by `"auto"` is a placeholder: the
  paper leaves it to the hardware.
* **Exceptional targets.** For couplings with `a ≠ b`, a thin set of targets on the wall `x = y`
  of the Weyl chamber has no finite time-optimal solution: the EA equation has no root, and the
  drive angle of nearby targets diverges. This is a numerical observation made while building the
  package, not a statement from the paper. `solve_pulse` bounds the drive angle
  `(|Ω| + |δ|) τ` by `max_drive_angle` (default `32π`) and raises `SingularTargetError` beyond it;
  `mirror="auto"` falls back to mirroring in that case.

## Tests

```bash
pytest
```

The suite checks, among other things, the gate durations of Fig. 6(a) and the Haar-averaged
durations of Table 3 of the paper, the closed-form CNOT pulse under XY coupling, the SWAP
solution of Fig. 4, and the full identity of Algorithm 1 for random couplings and Haar-random
targets.

## Example notebooks

[`examples/synthesis_tutorial.ipynb`](examples/synthesis_tutorial.ipynb) synthesizes single two-qubit
unitaries over canonical, √iSWAP, B, discrete RZZ and custom gates, and compares the gate counts.

[`examples/rebase_tutorial.ipynb`](examples/rebase_tutorial.ipynb) rebases whole circuits, compares
gate counts and durations for a quantum Fourier transform, and covers TKET, Clifford circuits and the
use in a Qiskit pass manager.

[`examples/ashn_tutorial.ipynb`](examples/ashn_tutorial.ipynb) walks through Algorithm 1 step by
step and reproduces the hardware-facing results of the paper: durations, the partition of the
Weyl chamber into subschemes (drawn as exact polyhedra in the chamber of the `weylchamber`
package), drive amplitudes of gate families, the trajectory of a gate through the Weyl chamber
during the pulse, the root structure of the EA equation, gate mirroring, and the exceptional
targets described above.
