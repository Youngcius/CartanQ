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
pip install -e ".[notebook]"      # + cirq-core, matplotlib, QuTiP, pylatexenc and Jupyter execution for the examples
pip install --no-deps "weylchamber>=0.6"   # for the AshN notebook, see below
```

Python ≥ 3.10. The package itself runs on NumPy 1.24+ and 2.x and on Qiskit 2.0 or later; GULPS 0.4, for custom
gate sets, requires Qiskit 2.6 and NumPy 2. The AshN notebook draws its Weyl-chamber figures with
[`weylchamber`](https://github.com/qucontrol/weylchamber), which declares NumPy < 2 but runs on NumPy 2; install it
with `--no-deps` as above.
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
| `cartanq.utils.hamiltonian` | `normal_form` of a coupling Hamiltonian, `xy_coupling`, `xx_coupling`, `xxz_coupling` |
| `cartanq.utils.linalg` | Pauli matrices, `canonical_unitary`, random Hermitian matrices, fidelity helpers |
| `cartanq.utils.circuit` | `qc2mat`: the matrix of a Qiskit circuit in the qubit order of this package; `qiskit_to_tket`, `tket_to_qiskit` |
| `cartanq.utils.topology` | `gene_{chain,hhex,square,all2all}_coupling_map(size)`: Qiskit coupling maps of common devices with any number of qubits |
| `cartanq.basics.gates` | Qiskit gates `CanonicalGate`, `SQiSWGate`, `BGate`. `CanonicalGate(tx, ty, tz)` takes Weyl coordinates in units of π/2; `CanonicalGate.from_weyl(x, y, z)` takes them in radians, like the rest of the package |
| `cartanq.synthesis` | `two_qubit_unitary_to_{sqisw,b,canonical,zzphase,custom}_circuit`: a 4×4 unitary as a Qiskit circuit over one family of two-qubit gates; `SynthesisCost`: what that costs, without the synthesis |
| `cartanq.transforms.rebase` | `rebase_to_{canonical,sqisw,b,zzphase,custom,tk2}` for whole circuits, `normalize_canonical`, `synthesize_clifford_circuit`, `logical_optimize` |
| `cartanq.transforms.mapping` | `map_to_target`: maps a circuit onto a Qiskit `Target`; the passes `CanopusMapping` and `CanopusSwap` (arXiv:2511.04608), the counterparts of Qiskit's `SabreLayout` and `SabreSwap`; `absorb_swaps`: merges the SWAPs of any routed circuit into its gates |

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

`SynthesisCost` gives the cost of the cheapest sequence over a gate set, for one unitary or Weyl coordinate
or an array of them:

```python
from qiskit.circuit.library import CXGate, iSwapGate
from cartanq.synthesis import SynthesisCost

cost = SynthesisCost([CXGate(), iSwapGate()], [1.0, 1.5])
cost(U)                                  # 3.0 for a generic U
cost([[np.pi/4, 0, 0], [np.pi/4, np.pi/4, 0]])    # array([1. , 1.5])
```

CX, iSWAP, {CX, iSWAP}, √iSWAP and B are evaluated in closed form, other gate sets with GULPS.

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

## Qubit mapping

```python
from qiskit.synthesis import synth_qft_full
from qiskit.transpiler import CouplingMap, Target
from cartanq.transforms.mapping import absorb_swaps, map_to_target

circuit = synth_qft_full(6, do_swaps=False)
target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(6))
mapped = map_to_target(circuit, target, seed=1)          # canonical gates and the inserted SWAPs
merged = absorb_swaps(mapped)                            # or map_to_target(..., absorb=True)
merged.count_ops()["can"]                                # 15, as many as the QFT has itself
```

Canopus chooses SWAPs by what they cost once they are merged with other gates. The cost follows from the
two-qubit gates and durations that the target has on every edge; `cost=cartanq.AshN(H).duration` replaces it by
pulse durations. `mapped.layout` holds the layouts in Qiskit's convention. `method="sabre"` uses Qiskit's
`SabreLayout`, which minimizes the number of SWAPs.

Neither method is the better one for all circuits. On QFT circuits with CX gates Canopus is clearly ahead if SWAPs
merge only with gates directly next to them, and about even with SABRE if they are also merged across commuting
gates, as `absorb_swaps` does; `examples/route_qft.py` shows both.

## Mapping benchmark

[`experiments/bench_mapping.py`](experiments/bench_mapping.py) compares SABRE and Canopus in the setting of
arXiv:2511.04608: 12 QASMBench circuits with 11 to 27 qubits ([`experiments/circuits`](experiments/circuits)),
three topologies, and six instruction sets with their costs in units of one CX gate: CX, RZZ(π/6, π/4, π/2)
(`zzphase`), √iSWAP (`sqisw`), the latter two with their mirror gates (`zzphase_`, `sqisw_`), and RZZ with √iSWAP
and iSWAP (`het`). The circuits are optimized by TKET first. Both methods have the same search
settings, and the seeds are fixed, so repeated runs give the same circuits.

```bash
pip install -e ".[examples,gulps]"
python experiments/bench_mapping.py           # 756 mappings, about 3 minutes on 9 cores; writes results/mapping.csv
python experiments/bench_mapping.py --show    # the tables of that file, also by circuit and with absorb_swaps
```

Routing overhead, SABRE → Canopus: the cost after mapping over that of the unmapped circuit with CX gates, as
geometric mean over the circuits (3 seeds each), with SWAPs merged into gates directly next to them. Lower is better.

| Instruction set | Chain | Heavy hexagon | Square grid |
|---|---|---|---|
| **Total cost** | | | |
| `cx` | 1.90 → 1.96 (+3 %) | 2.21 → 2.15 (−2 %) | 1.64 → 1.49 (−9 %) |
| `zzphase` | 1.65 → 1.75 (+6 %) | 1.96 → 1.97 (+0 %) | 1.34 → 1.26 (−6 %) |
| `sqisw` | 1.75 → 1.79 (+3 %) | 2.02 → 1.92 (−5 %) | 1.63 → 1.44 (−12 %) |
| `zzphase_` | 1.36 → 1.45 (+6 %) | 1.58 → 1.57 (−1 %) | 1.16 → 1.07 (−7 %) |
| `sqisw_` | 1.47 → 1.52 (+4 %) | 1.68 → 1.61 (−4 %) | 1.32 → 1.18 (−10 %) |
| `het` | 1.39 → 1.48 (+7 %) | 1.62 → 1.59 (−2 %) | 1.18 → 1.08 (−9 %) |
| **Critical path** | | | |
| `cx` | 1.99 → 1.84 (−7 %) | 2.64 → 2.37 (−10 %) | 1.81 → 1.59 (−12 %) |
| `zzphase` | 1.75 → 1.66 (−5 %) | 2.37 → 2.12 (−11 %) | 1.52 → 1.32 (−13 %) |
| `sqisw` | 1.84 → 1.67 (−9 %) | 2.42 → 2.04 (−15 %) | 1.78 → 1.53 (−14 %) |
| `zzphase_` | 1.45 → 1.37 (−5 %) | 1.91 → 1.72 (−10 %) | 1.30 → 1.15 (−12 %) |
| `sqisw_` | 1.54 → 1.42 (−7 %) | 2.01 → 1.79 (−11 %) | 1.44 → 1.24 (−14 %) |
| `het` | 1.47 → 1.41 (−4 %) | 1.95 → 1.74 (−11 %) | 1.32 → 1.13 (−15 %) |

Canopus shortens the critical path in all 18 settings, by 10 % on average. It lowers the total cost on the square
grid by 9 %; on chains it raises it by 5 %, and on heavy hexagons it lowers it by 2 %, both less than the spread
between the circuits. A mapping takes one to two seconds with Canopus and less than 0.1 s with SABRE. Five times as
many layouts (`layout_trials=300`, tried with CX only) lower the total cost of both by up to 3 % and hardly change
the comparison.

## Example scripts

Each `examples/rebase_*.py` rebases one circuit to canonical, TK2, √iSWAP, B and ZZPhase gates,
prints the circuits, and tabulates the two-qubit gate count and the AshN pulse duration (total and
critical path) of each. They need pytket and prettytable (`pip install -e ".[examples]"`) and run from any directory:

| Script | Circuit | Coupling |
|---|---|---|
| [`rebase_circuit.py`](examples/rebase_circuit.py) | an OpenQASM 2 file, by default the 17-qubit [`qec9xz_n17.qasm`](examples/circuits/qec9xz_n17.qasm) | XY |
| [`rebase_iswap.py`](examples/rebase_iswap.py) | CX · (H ⊗ H) · CX, locally equivalent to iSWAP | XX |
| [`rebase_qft.py`](examples/rebase_qft.py) | quantum Fourier transform on 4 qubits | XX |
| [`rebase_random_unitary.py`](examples/rebase_random_unitary.py) | a Haar-random two-qubit unitary | XX |

`route_*.py` map a circuit onto a chain, a heavy hexagon or a grid with SABRE and with Canopus and compare the cost of the
results; `qft_scaling.py` counts the gates of mapped QFT circuits. They need prettytable, and GULPS for the
gate sets `zzphase` and `het`:

| Script | Circuit | Device |
|---|---|---|
| [`route_demo.py`](examples/route_demo.py) | a 6-qubit circuit of CX gates | chain with √iSWAP gates |
| [`route_qft.py`](examples/route_qft.py) | quantum Fourier transform on any number of qubits | `--topology`, `--isa` and `--coupling` |
| [`qft_scaling.py`](examples/qft_scaling.py) | quantum Fourier transforms on 4 to 15 qubits | chain with CX gates |
