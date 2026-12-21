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
pip install -e ".[test]"          # + pytest, TKET and GULPS
pip install -e ".[notebook]"      # + matplotlib, QuTiP, pylatexenc and Jupyter execution for the examples
pip install --no-deps "weylchamber>=0.6"   # for the AshN notebook, see below
```

Python ≥ 3.10. The package itself runs on NumPy 1.24+ and 2.x and on Qiskit 2.0 or later; GULPS 0.4, for custom
gate sets, requires Qiskit 2.6 and NumPy 2. The AshN notebook draws its Weyl-chamber figures with
[`weylchamber`](https://github.com/qucontrol/weylchamber), which declares NumPy < 2 but runs on NumPy 2; install it
with `--no-deps` as above.
Qiskit is needed by `cartanq.basics`, `cartanq.synthesis` and `cartanq.transforms`. `import cartanq` alone does not load it; these subpackages are
loaded on first use, e.g. by `cartanq.two_qubit_unitary_to_b_circuit(U)`.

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
H = cartanq.utils.random_hermitian(4, 1)   # second argument: seed or numpy Generator
U = cartanq.utils.random_unitary(4, 2)     # Haar-random target
pulse = cartanq.pulse.implement(U, H)      # the same as cartanq.AshN(H).implement(U)
pulse.infidelity()                         # < 1e-14
```

## What is in the package

The top level has what all parts share: the KAK decomposition and the Weyl chamber (`canonical_decompose`,
`weyl_coordinates`, `mirror_coordinates`, `canonical_unitary`, ...), the normal form of coupling Hamiltonians
(`normalize_hamiltonian`, `xy_coupling`, ...) and `AshN`. The gates of `cartanq.basics` are there as well
(`cartanq.CanonicalGate`, `cartanq.SQiSWGate`, `cartanq.BGate`), and so is every function of `cartanq.synthesis`
and `cartanq.transforms` that takes a matrix or a circuit, e.g. `cartanq.rebase_to_canonical`,
`cartanq.merge_locals` and `cartanq.two_qubit_unitary_to_cx_circuit`; these need Qiskit and are loaded on first
use. The passes behind the functions (`MergeLocals`, `CanopusMapping`, ...), the solver of the AshN scheme and the
helpers of `cartanq.utils` are in the subpackages:

| Module | Contents |
|---|---|
| `cartanq.pulse.ashn` | `AshN` (the scheme for one device coupling), `AshNPulse` (the result), `implement` |
| `cartanq.pulse.solver` | `solve_pulse`, `gate_duration`, `select_subscheme`: lines 3–32 of Algorithm 1 in the canonical frame |
| `cartanq.utils.weyl` | KAK decomposition `canonical_decompose`, `weyl_coordinates`, `mirror_coordinates` |
| `cartanq.utils.linalg` | Pauli matrices, `canonical_unitary`; `normalize_hamiltonian` for the normal form of a coupling Hamiltonian, `xy_coupling`, `xx_coupling`, `xxz_coupling`; Haar-random `random_unitary` and `random_special_unitary`, random Hermitian matrices; fidelity helpers |
| `cartanq.utils.circuit` | `qc2mat`: the matrix of a Qiskit circuit in the qubit order of this package; `circuit_cost`: the cost of a circuit, in total and along its longest path; `qiskit_to_tket`, `tket_to_qiskit` |
| `cartanq.utils.topology` | `gene_{chain,hhex,square,all2all}_coupling_map(size)`: Qiskit coupling maps of common devices with any number of qubits |
| `cartanq.basics.gates` | Qiskit gates `CanonicalGate`, `SQiSWGate`, `BGate`. `CanonicalGate(tx, ty, tz)` takes Weyl coordinates in units of π/2; `CanonicalGate.from_weyl(x, y, z)` takes them in radians, like the rest of the package |
| `cartanq.synthesis` | `two_qubit_unitary_to_{cx,sqisw,b,canonical,zzphase}_circuit`: a 4×4 unitary as a Qiskit circuit over one family of two-qubit gates; `two_qubit_unitary_to_circuit`: over any set of them, with GULPS; `three_qubit_unitary_to_circuit`: an 8×8 unitary over any two-qubit gates, by search and numerical fit; `SynthesisCost`: what a two-qubit gate costs, without the synthesis |
| `cartanq.transforms.rebase` | `rebase_to_{canonical,cx,sqisw,b,zzphase,custom}` for whole circuits, `rebase_to_target`: to the gates that a Qiskit `Target` has on each pair of qubits, `normalize_canonical`, `synthesize_clifford_circuit`; the pass `ThreeQubitSynthesis`: every gate on three qubits of a circuit through `three_qubit_unitary_to_circuit` |
| `cartanq.transforms.mapping` | `map_to_target`: maps a circuit onto a Qiskit `Target`; the passes `CanopusMapping` and `CanopusSwap` (arXiv:2511.04608), the counterparts of Qiskit's `SabreLayout` and `SabreSwap`; `absorb_swaps`: merges the SWAPs of any routed circuit into its gates |
| `cartanq.transforms.optimize` | `merge_commuting`: one canonical gate for the gates on the same pair of qubits, also past gates that commute; `merge_locals`: fewer single-qubit gates, by moving them through the two-qubit gates that let them pass; `resynthesize_blocks`: blocks of gates on three qubits replaced by cheaper circuits on the same pairs of qubits; the passes `MergeCommuting`, `MergeLocals` and `ResynthesizeBlocks`; `logical_optimize`: TKET's optimization of a whole circuit before routing, to CX or, with `synthesize_tk2=True`, to canonical (TK2) gates |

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
from cartanq import rebase_to_canonical, rebase_to_sqisw, two_qubit_unitary_to_sqisw_circuit

two_qubit_unitary_to_sqisw_circuit(U)    # at most three √iSWAP gates, two if x ≥ y + |z|

circuit = QuantumCircuit(3)
circuit.h(0)
circuit.cx(0, 1)
circuit.cx(1, 2)
rebase_to_sqisw(circuit).count_ops()     # {'u': 11, 'sqisw': 4}
rebase_to_canonical(circuit)             # CanonicalGate and u gates
```

`SynthesisCost` gives the cost of the cheapest sequence over a gate set, for one unitary or Weyl coordinate
or an array of them, and `cartanq.utils.circuit_cost` adds it up over the two-qubit gates of a circuit:

```python
from qiskit.circuit.library import CXGate, iSwapGate
from cartanq import SynthesisCost
from cartanq.utils import circuit_cost

cost = SynthesisCost([CXGate(), iSwapGate()], [1.0, 1.5])
cost(U)                                  # 3.0 for a generic U
cost([[np.pi/4, 0, 0], [np.pi/4, np.pi/4, 0]])    # array([1. , 1.5])
circuit_cost(circuit, cost)              # (2.0, 2.0): in total, and along the longest path
circuit_cost(circuit, scheme.duration)   # the same with the durations of AshN pulses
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
from cartanq import absorb_swaps, map_to_target, rebase_to_target

circuit = synth_qft_full(6, do_swaps=False)
target = Target.from_configuration(["u", "cx"], coupling_map=CouplingMap.from_line(6))
mapped = map_to_target(circuit, target, seed=1)          # canonical gates, the inserted SWAPs merged into them
mapped.count_ops()["can"]                                # 15, as many as the QFT has itself
rebase_to_target(mapped, target).count_ops()             # {'u': 84, 'cx': 41}: the gates of the target
routed = map_to_target(circuit, target, seed=1, absorb=False)    # the SWAPs stay gates of their own
absorb_swaps(routed)                                             # merges them afterwards
```

Canopus chooses SWAPs by what they cost once they are merged with other gates: a SWAP merges with a gate on the
same two qubits in front of it or behind it, also past gates that commute. `absorb_swaps` carries these merges out,
and `map_to_target` applies it by default with Canopus. The cost follows from the two-qubit gates and durations
that the target has on every edge; `cost=cartanq.AshN(H).duration` replaces it by pulse durations. `mapped.layout`
holds the layouts in Qiskit's convention. `method="sabre"` uses Qiskit's `SabreLayout`, which minimizes the number
of SWAPs and returns them as gates of their own unless `absorb=True`.

`rebase_to_target` then turns every canonical gate into the gates that the target has on its edge, at the cost by
which Canopus chose the SWAPs, with the names and in the directions that the target gives them. Edges with CX, √iSWAP
or B alone and canonical gates need no further package, other sets of gates need GULPS.

Neither method is the better one for all circuits, and the comparison depends on how the SWAPs are merged. A QFT on
a chain of 6 qubits with CX gates costs 41 CX gates with either method after `absorb_swaps`. With SWAPs merged only
into gates directly next to them, the route of Canopus costs 55 and that of SABRE 51, because Canopus counts on the
merges past commuting gates; `examples/route_qft.py` shows both. `circuit_cost(routed, cost, absorb_swaps=True)` is
the cost of a circuit with explicit SWAPs once they are merged in this way.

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
python experiments/bench_mapping.py --show    # the tables of that file, also by circuit and without absorb_swaps
```

Routing overhead, SABRE → Canopus: the cost after mapping over that of the unmapped circuit with CX gates, as
geometric mean over the circuits (3 seeds each), with the SWAPs of both methods merged by `absorb_swaps`. Lower is
better.

| Instruction set | Chain | Heavy hexagon | Square grid |
|---|---|---|---|
| **Total cost** | | | |
| `cx` | 1.86 → 1.88 (+1 %) | 2.10 → 2.00 (−5 %) | 1.55 → 1.39 (−11 %) |
| `zzphase` | 1.63 → 1.66 (+2 %) | 1.88 → 1.81 (−4 %) | 1.29 → 1.18 (−8 %) |
| `sqisw` | 1.70 → 1.69 (−1 %) | 1.91 → 1.76 (−8 %) | 1.54 → 1.35 (−13 %) |
| `zzphase_` | 1.34 → 1.36 (+2 %) | 1.52 → 1.49 (−2 %) | 1.11 → 1.01 (−9 %) |
| `sqisw_` | 1.43 → 1.43 (−0 %) | 1.60 → 1.51 (−6 %) | 1.25 → 1.12 (−10 %) |
| `het` | 1.36 → 1.39 (+2 %) | 1.55 → 1.49 (−4 %) | 1.13 → 1.02 (−9 %) |
| **Critical path** | | | |
| `cx` | 1.91 → 1.73 (−9 %) | 2.49 → 2.13 (−14 %) | 1.69 → 1.45 (−14 %) |
| `zzphase` | 1.71 → 1.55 (−9 %) | 2.28 → 1.95 (−14 %) | 1.43 → 1.23 (−14 %) |
| `sqisw` | 1.76 → 1.55 (−12 %) | 2.25 → 1.87 (−17 %) | 1.66 → 1.38 (−17 %) |
| `zzphase_` | 1.40 → 1.27 (−9 %) | 1.82 → 1.58 (−13 %) | 1.23 → 1.07 (−13 %) |
| `sqisw_` | 1.48 → 1.32 (−11 %) | 1.88 → 1.60 (−15 %) | 1.35 → 1.19 (−12 %) |
| `het` | 1.43 → 1.30 (−9 %) | 1.86 → 1.60 (−14 %) | 1.25 → 1.09 (−13 %) |

Canopus shortens the critical path in all 18 settings, by 13 % on average. It lowers the total cost on the square
grid by 10 %; on chains it raises it by 1 %, and on heavy hexagons it lowers it by 5 %, both less than the spread
between the circuits. Canopus chooses its SWAPs for `absorb_swaps`: with SWAPs merged only into gates directly next
to them, its total cost is 8 % above that of SABRE on chains, equal to it on heavy hexagons and 6 % below it on the
square grid, and its critical path is 7 % shorter on average. A mapping takes about two seconds with Canopus and
less than 0.1 s with SABRE. Five times as many layouts (`layout_trials=300`, tried with CX only) lower the total
cost of both by 3 % and hardly change the comparison.

[`experiments/bench_canopus_quantum.py`](experiments/bench_canopus_quantum.py) maps the same circuits onto the same
devices with canopus-quantum, the implementation of the paper, with the search of its own experiments (10 layouts,
8 iterations and 10 routes each time) and three seeds. Routing overhead, canopus-quantum → this package, as
geometric mean over circuits and instruction sets, with the SWAPs of both merged by `absorb_swaps`:

| | Chain | Heavy hexagon | Square grid | All |
|---|---|---|---|---|
| Total cost | 1.61 → 1.56 (−3.1 %) | 1.64 → 1.67 (+1.4 %) | 1.18 → 1.17 (−0.7 %) | 1.46 → 1.45 (−0.8 %) |
| Critical path | 1.50 → 1.44 (−3.5 %) | 1.75 → 1.78 (+1.2 %) | 1.25 → 1.23 (−2.1 %) | 1.49 → 1.47 (−1.5 %) |

On every topology the two differ by less than the spread between the circuits. This package is 3 % ahead on chains
and 1 % behind on heavy hexagons, with a default search that tries about a third as many routes; with
`layout_trials=500` it is 5 % ahead on heavy hexagons (tried with `cx` and `het`). A mapping takes 2.0 s here and
56 s with canopus-quantum, each in one process.

```bash
python experiments/bench_canopus_quantum.py           # needs canopus-quantum; 648 mappings, about 70 minutes on 9 cores
python experiments/bench_canopus_quantum.py --show    # compares results/canopus_quantum.csv with results/mapping.csv
```

## Optimization that keeps the qubit pairs

Two passes work on any circuit, before or after routing: no gate leaves its pair of qubits.

```python
from cartanq import merge_commuting, merge_locals

merged = merge_commuting(circuit)   # canonical gates in the Weyl chamber and u gates, as rebase_to_canonical
final = merge_locals(merged)        # the same two-qubit gates, fewer u gates
```

`merge_commuting` merges two gates on the same pair of qubits also if they are not neighbors, provided the gates
between them let one of the two pass: gates that share one qubit can be exchanged only if both are rotations
`exp(-iθ P⊗Q)` up to single-qubit gates, with parallel axes on that qubit. `absorb_swaps` is the same with the
restriction that one of the two gates is a SWAP. `merge_locals` uses that the single-qubit gates around a canonical
gate are one choice out of many, and chooses them such that they cancel their neighbors.

| | canonical gates: neighbors → `merge_commuting` | `u` gates: → `merge_locals` |
|---|:---:|:---:|
| bigadder_n18 | 114 → 82 | 182 → 116 |
| sat_n11 | 210 → 187 | 385 → 183 |
| multiplier_n15 | 198 → 186 | 387 → 207 |
| wstate_n27 | 52 → 26 | 79 → 79 |
| qft_n18 | 153 → 153 | 324 → 77 |

The theory, all twelve benchmark circuits, the comparison with the passes of Qiskit and the question whether to
merge before or after routing are in [`docs/canonical_optimization.md`](docs/canonical_optimization.md) (in Chinese).
A third optimization of this kind, `resynthesize_blocks`, is described under
[Blocks of a circuit](#blocks-of-a-circuit).

## Three-qubit synthesis

`three_qubit_unitary_to_circuit` fits circuits to an 8×8 unitary, in the manner of QSearch and LEAP of BQSKit but
for three qubits only and with NumPy alone. The two-qubit gates are any Qiskit gates, with or without free
parameters; by default a free `CanonicalGate`, the SU(4) instruction set of arXiv:2511.06746.

```python
from qiskit.circuit import Parameter
from qiskit.circuit.library import CCXGate, CXGate, RZZGate
from qiskit.quantum_info import Operator
from cartanq import three_qubit_unitary_to_circuit
from cartanq.transforms.rebase import ThreeQubitSynthesis

toffoli = Operator(CCXGate()).reverse_qargs().data       # first tensor factor: qubit 0
three_qubit_unitary_to_circuit(toffoli)                  # 5 canonical gates in the Weyl chamber, and u gates
three_qubit_unitary_to_circuit(toffoli, [CXGate()])      # 6 CX
three_qubit_unitary_to_circuit(toffoli, [RZZGate(Parameter("t"))])            # 5 RZZ with fitted angles
three_qubit_unitary_to_circuit(toffoli, [CXGate()], coupling_map=[(0, 1), (1, 2)])   # 8 CX on a line
three_qubit_unitary_to_circuit(toffoli, template=[(0, 1), (1, 2), (0, 2), (0, 1), (1, 2)])   # a given arrangement
ThreeQubitSynthesis([CXGate()])                          # the same as a pass, for every gate on three qubits
```

Without a template the arrangement of the two-qubit gates comes from an A* search that minimizes their summed
`costs`; a template is a list of pairs or a circuit whose two-qubit gates are taken as they are. The fit is a
Levenberg-Marquardt iteration with exact derivatives and ends at rounding errors, 1e-14 or less in the entries of
the unitary, far below the tolerance `tol` on the infidelity that decides whether a circuit is accepted. Only where
an arrangement just reaches the unitary can it stop earlier, at 1e-9 in the worst case seen.

Two-qubit gates needed, with all three pairs of qubits available:

| | free canonical | CX | iSWAP | √iSWAP | B |
|---|:---:|:---:|:---:|:---:|:---:|
| Toffoli | 5 | 6 | 8 | 12 | 9 |
| Fredkin | 5 | 7 to 8 | 8 | 10 | 9 |
| Haar-random unitary | 6 | 14 | 14 | 11 | 9 |

The counts for a random unitary are the lower bounds from counting parameters. The search does not guarantee the
fewest gates: Fredkin over CX comes out with 7 or 8 depending on `seed`, and more `starts` make the shorter circuit
more likely, at a time that grows with them. A synthesis takes about half a second with canonical gates and one to
four seconds with fixed gates.

### Blocks of a circuit

`resynthesize_blocks` applies this synthesis to whole circuits. Qiskit's `CollectMultiQBlocks(max_block_size=3)`
gathers the gates into blocks on three qubits, the pass `ResynthesizeBlocks` replaces a block where the search finds
a cheaper circuit, and a two-qubit rebase does the rest. A block is compared with what the two-qubit rebase alone
makes of it and stays otherwise, so the result is never costlier than that of the rebase. The two-qubit rebase is
that of `rebase_to_cx`, `rebase_to_sqisw` or `rebase_to_b` for one such gate, and that of `rebase_to_custom` for any
other gate set, which needs gulps.

It is one more optimization that keeps the qubit pairs: a new circuit has gates only on the pairs of qubits on
which its block has gates. A routed circuit stays routed without a coupling map, and a circuit that is not yet
routed gets no new interaction.

```python
from cartanq import resynthesize_blocks

resynthesize_blocks(circuit)                        # canonical gates, as few as the search finds
resynthesize_blocks(circuit, [CXGate()])            # another gate set, with costs if its gates differ in cost
resynthesize_blocks(circuit, cost=scheme.duration)  # canonical gates; a block is replaced if its pulses get shorter
resynthesize_blocks(circuit, coupling_map=device)   # all connected pairs of a device, not only those of a block
```

Canonical gates of circuits in `experiments/circuits`, before routing:

| circuit | `rebase_to_canonical` | `merge_commuting` | `resynthesize_blocks` | `merge_commuting`, then `resynthesize_blocks` |
|---|:---:|:---:|:---:|:---:|
| bigadder_n18 | 114 | 82 | 85 | 68 |
| knn_n25 | 72 | 72 | 63 | 62 |
| multiplier_n15 | 198 | 186 | 176 | 174 |
| qram_n20 | 110 | 110 | 108 | 104 |
| sat_n11 | 210 | 187 | 155 | 148 |
| swap_test_n25 | 72 | 72 | 65 | 62 |
| wstate_n27 | 52 | 26 | 50 | 26 |

The other five circuits keep their number of gates. A circuit takes 0.1 to 4 seconds, and its final state from a
random product state changes by 1e-13 at most. Allowing all pairs of qubits gives the same numbers for these
circuits. With other gates, for bigadder_n18, sat_n11 and multiplier_n15: CX 130 → 109, 252 → 177 and 222 → 198;
√iSWAP 228 → 185, 420 → 300 and 396 → 370; B 228 → 112, 420 → 246 and 396 → 298.

The tolerance of the pass is `tol=1e-24`, at which a new circuit agrees with its block to about 1e-12: the pass
changes the gates of a circuit, not what it computes. A larger `tol` also drops gates that are close to the
identity. With 1e-10, the default of `three_qubit_unitary_to_circuit`, qft_n18 loses three of its smallest rotations
and its final state changes by 1e-6.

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
