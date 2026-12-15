# CartanQ

A Cartan-based toolkit for quantum compilation and pulse control: SU(4) circuit synthesis,
canonical-gate qubit routing, and AshN pulse implementation.

So far it contains the pulse part: time-optimal pulse control for arbitrary two-qubit gates under
an arbitrary coupling Hamiltonian. `cartanq` implements the gate scheme of **Algorithm 1** in

> Z. Yang, D. Ding, Q. Ye, C. Huang, J. Chen, Y. Xie,
> *Reconfigurable Quantum Instruction Set Computers for High Performance Attainable on Hardware*,
> [arXiv:2511.06746](https://arxiv.org/abs/2511.06746).

The paper calls the algorithm *genAshN*, a generalisation of the AshN scheme (ASPLOS '24) to
arbitrary couplings. Here it is simply called **AshN**.

Given a two-qubit coupling Hamiltonian `H` and a target `U ∈ U(4)`, the scheme returns constant
single-qubit drives `H1`, `H2`, the shortest possible interaction time `τ`, and single-qubit
corrections such that

```
U = (A1 ⊗ A2) · exp(-i τ (H + H1 ⊗ I + I ⊗ H2)) · (B1 ⊗ B2)
```

The implementation was written from the text of the paper alone; the paper's artifact code was
not consulted.

## Installation

```bash
pip install -e .                  # numpy and scipy only
pip install -e ".[test]"          # + pytest
pip install -e ".[notebook]"      # + matplotlib, weylchamber and Jupyter execution for the example
```

Python ≥ 3.10. The package itself runs on NumPy 1.24+ and 2.x; the notebook draws its Weyl-chamber
figures with [`weylchamber`](https://github.com/qucontrol/weylchamber), which requires NumPy < 2.

## Quick start

```python
import numpy as np
import cartanq

scheme = cartanq.AshN(cartanq.xy_coupling(g=1.0))     # H = g/2 (XX + YY)
pulse = scheme.synthesize(cartanq.gates.CNOT)

pulse.tau                    # 1.5708 = π/(2g), √2 faster than the CZ-based CNOT
pulse.subscheme              # Subscheme.ND
pulse.omega1, pulse.omega2, pulse.delta          # 0.9682, 0.9682, 0.0
pulse.h1, pulse.h2           # drive Hamiltonians on qubit 1 and qubit 2
pulse.a1, pulse.a2, pulse.b1, pulse.b2           # single-qubit corrections
np.allclose(pulse.unitary(), cartanq.gates.CNOT)    # True
```

Any Hermitian 4×4 matrix works as a coupling, including single-qubit terms, which the drives
cancel:

```python
H = cartanq.random_hermitian(4, 1)     # second argument: seed or numpy Generator
U = cartanq.random_unitary(4, 2)
pulse = cartanq.synthesize(U, H)
pulse.infidelity()                  # < 1e-14
```

## What is in the package

| Module | Contents |
|---|---|
| `cartanq.core` | `AshN` (the scheme for one device coupling), `AshNPulse` (the result), `synthesize` |
| `cartanq.solver` | `solve_pulse`, `gate_duration`, `select_subscheme`: lines 3–32 of Algorithm 1 in the canonical frame |
| `cartanq.weyl` | KAK decomposition `canonical_decompose`, `weyl_coordinates`, `mirror_coordinates` |
| `cartanq.hamiltonian` | `normal_form` of a coupling Hamiltonian, `xy_coupling`, `xx_coupling` |
| `cartanq.gates` | Common gates and their Weyl coordinates |
| `cartanq.linalg` | Pauli matrices, `canonical_gate`, random matrices, fidelity helpers |

Useful calls beyond `synthesize`:

```python
scheme.duration(U)                       # optimal gate time; accepts batches (..., 4, 4) or (..., 3)
scheme.subscheme(U)                      # ND, EA+ or EA-
scheme.solve(U)                          # control parameters only, in the canonical frame
scheme.synthesize(U, mirror=True)        # implement SWAP · U instead (gate mirroring)
scheme.synthesize(U, mirror="auto")      # mirror only near-identity or singular targets
```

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

* **Duration and subscheme** (lines 3–11) are closed-form: `τ = max(τ0, τ+, τ−)`, minimised over
  the two locally equivalent targets `(x, y, z)` and `(π/2 − x, y, −z)`.
* **ND** (lines 12–15) reduces to two scalar equations `sinc(S τ) = sin(θ) / (k τ)`, solved by
  bracketing.
* **EA±** (lines 16–31) need the root of one complex equation in `(α, β)`. The solver finds
  *all* roots in a window of `β` that provably contains the cheapest one (sign-change and
  local-minimum seeding on a grid, then Newton), and returns the root with the smallest
  `|Ω| + |δ|`, as the paper prescribes. The equation is evaluated in a form without removable
  singularities and without cancellation for short gates.
* **Polishing.** For targets with a degenerate spectrum (e.g. all powers of SWAP) the root is a
  double root and the equation fixes it to ~1e-8 only. Such solutions are refined by minimising
  the realised Weyl-coordinate error, which restores ~1e-15.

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

## Example notebook

[`examples/ashn_tutorial.ipynb`](examples/ashn_tutorial.ipynb) walks through Algorithm 1 step by
step and reproduces the hardware-facing results of the paper: durations, the partition of the
Weyl chamber into subschemes (drawn as exact polyhedra in the chamber of the `weylchamber`
package), drive amplitudes of gate families, the trajectory of a gate through the Weyl chamber
during the pulse, the root structure of the EA equation, gate mirroring, and the exceptional
targets described above.
