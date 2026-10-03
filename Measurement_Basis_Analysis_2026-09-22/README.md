# Measurement-Basis Analysis of the QFT-VQE Hamiltonians

**Companion analysis to** [`pandey-tushar/QFT-VQE`](https://github.com/pandey-tushar/QFT-VQE) ·
repository commit `9502f322` · analysis date **2026-09-22**

---

## Why this exists

The main benchmark measured **accuracy only**, and measured it **analytically**: 6,471 of its 6,651
runs computed ⟨ψ|H|ψ⟩ by linear algebra, so no measurement was ever performed and **no measurement
cost was ever recorded**. That is the axis where a basis transform could actually pay off, and it
was the one axis nobody looked at.

This folder supplies it. For every 1D Hamiltonian it answers, exactly:

- how many distinct **measurement settings** the energy requires,
- **which qubit is measured in which basis** in each setting,
- how many **shots** that costs, and
- what happens to all of the above under **each transform in the benchmark**.

---

## The four findings

### 1. The bare Hamiltonians are already near-optimal

| Model | Pauli terms (n=4…12) | Settings needed | Shot saving from grouping |
|---|---|---|---|
| TightBinding | 6 / 10 / 14 / 18 / 22 | **2** | 2.0× → 7.2× |
| XY | 6 / 10 / 14 / 18 / 22 | **2** | 2.0× → 7.2× |
| Heisenberg | 9 / 15 / 21 / 27 / 33 | **3** | 2.4× → 9.8× |
| XXZ | 9 / 15 / 21 / 27 / 33 | **3** | 2.3× → 9.2× |
| TFIM (h=3) | 7 / 11 / 15 / 19 / 23 | **2** | 2.4× → 8.2× |

The number of settings **does not grow with system size**, so the benefit of grouping *increases*
with n. And the settings are uniform — **no model needs a mixed per-qubit pattern**:

| Model | Recipe |
|---|---|
| TightBinding, XY | (1) `H` on every qubit, read Z. (2) `S†H` on every qubit, read Z. |
| Heisenberg, XXZ | the two above, plus (3) read Z directly — **no gates at all**. |
| TFIM | (1) read Z directly, no gates. (2) `H` on every qubit, read Z. |

### 2. The commutation structure behind those numbers

Any two Pauli terms either **commute** or **anticommute** — no third case. But that's a weaker
question than the one that matters:

- **commute** = a shared eigenbasis exists (may need an *entangling* readout)
- **qubit-wise commute** = single-qubit rotations suffice ← this sets the number of cheap settings

Measured exhaustively over every pair, n=8:

| Model | Pairs | Commute | Anticommute | Qubit-wise | Commute-but-not-QWC | Settings | w/ entangling |
|---|---|---|---|---|---|---|---|
| TightBinding, XY | 91 | 79 (87%) | 12 | 72 (79%) | 7 | 2 | 2 |
| Heisenberg, XXZ | 210 | 174 (83%) | 36 | 153 (73%) | **21** | 3 | **2** |
| TFIM | 105 | 91 (87%) | 14 | 91 (87%) | **0** | 2 | 2 |

- Your Hamiltonians are **highly structured** — 83–87% commuting, vs **exactly 50% for a random
  operator**.
- Heisenberg/XXZ have 21 pairs that commute but need different single-qubit bases (e.g. `XXII` and
  `YYII` conflict on two qubits — even, so they commute, but no single-qubit rotation reads both).
  That gap is exactly why they need 3 cheap settings but only 2 with an entangling readout.
- **TFIM has zero such pairs** — every conflict anticommutes outright. Its 2 settings are already
  optimal; no entangling readout can ever help it. That's structural, not empirical.

**Where the conflicts sit:** on the chain *interior*, by exactly 4×. An interior site sits on two
bonds, an edge site on one. It is the only qubit-to-qubit asymmetry in the whole analysis.

**What the transforms do to the structure** (n=4, shown as *terms / % commuting / settings*):

| Transform | TightBinding | Heisenberg | TFIM |
|---|---|---|---|
| none | 6 / 73% / 2 | 9 / 67% / 3 | 7 / 71% / 2 |
| Hadamard layer | 6 / 73% / 2 | 9 / 67% / 3 | 7 / 71% / 2 |
| **sine (FSFT)** | **4 / 100% / 1** | 24 / 62% / 11 | 76 / 54% / 26 |
| FFFT | 20 / 58% / 10 | 78 / 50% / 35 | 146 / 51% / 45 |
| QFT | 112 / **50%** / 22 | 126 / **50%** / 23 | 85 / 51% / 12 |
| FracQFT | 222 / **50%** / 81 | 254 / **50%** / 81 | 255 / **50%** / 81 |

**Every Fourier-type transform lands at 49–51% — the random-operator value.** They don't just add
terms, they *scramble the relations between them*, leaving a grouping algorithm nothing to exploit.
The Hadamard layer changes nothing (it permutes Pauli letters, and permutation can't alter
commutation). The sine transform is the only one that improves the structure.

### 3. Every transform in the benchmark makes measurement worse

At n = 6, moving the transform onto the observable (`F†HF`):

| Model | no transform | QFT | FFFT | **FSFT (sine)** |
|---|---|---|---|---|
| TightBinding | 10 terms / 2 settings | 904 / 63 | 50 / 28 | **6 / 1** |
| XY | 10 / 2 | 904 / 63 | 50 / 28 | **6 / 1** |
| Heisenberg | 15 / 3 | 992 / 64 | 497 / 152 | 111 / 40 |
| XXZ | 15 / 3 | 966 / 64 | 497 / 152 | 111 / 40 |
| TFIM | 11 / 2 | 677 / 38 | 1899 / 375 | 897 / 146 |

The QFT costs a **31× increase in circuits to execute**. This vindicates the benchmark's choice to
put the transform in the *circuit* rather than the observable — but confirms the transforms have
nothing to offer on this axis either.

### 4. Boundary conditions decide which transform works

The 2D campaign adopted the FFFT precisely because it diagonalises free fermions. It does — **for
periodic chains**. Every **1D** Hamiltonian in the benchmark is an **open** chain:

| Boundary | FFFT (DFT) | FSFT (sine) |
|---|---|---|
| **open** ← what the benchmark ran | 0.35 – 0.50 off-diagonal, **fails** | **~1e-16, exact** |
| periodic ← what the diagnostic tested | **~1e-16, exact** | 0.29 – 0.32, fails |

**Scope — this does not invalidate any committed run.** `FFFT-Sandwich` appears in **no 1D result
file**, and the 2D lattice it *was* run on is **periodic** (`convention = pbc_multi`,
`boundary: periodic`). Wherever the FFFT was actually used it was matched correctly. What the result
says is that the **1D framing** — a Fourier transform diagonalising those Hamiltonians — was never
achievable, because for an open chain no Fourier transform does.

**The constructive result:** the fermionic **sine** transform — same O(n²) Givens network as the
FFFT, just a DST-I basis instead of a DFT — reduces TightBinding and XY to

> **one measurement setting, all-Z, zero rotation gates**, at n = 4, 6, 8, to ≤1e-15.

**But only on those two models.** On the other three it is actively harmful:

| Model (n=6) | settings, no transform | settings, sine | |
|---|---|---|---|
| TightBinding, XY | 2 | **1** | better (exact) |
| Heisenberg, XXZ | 3 | 40 | **13× worse** |
| TFIM | 2 | 146 | **73× worse** |

**The general rule: partial diagonalization is worse than none.** A transform that only partly
diagonalizes still makes the operator dense — hundreds of terms, scrambled commutation — while
delivering none of the payoff. The win exists only when the diagonalization is *exact*. Heisenberg
and XXZ are genuinely interacting (no transform of this kind will ever work); TFIM needs a
Bogoliubov rotation instead.

---

### 5. The TFIM effect is real — but only at small initialisation scale

`QFT-Before` starts at |+…+⟩, and at h=3 that state has **0.965 overlap** with the TFIM ground state
(2.3% energy error, vs 72.9% for |0…0⟩). So it should win on TFIM and nowhere else — and it does,
*if* you don't start the optimizer somewhere random first:

| TFIM | Standard | QFT-Before | ratio | seeds won |
|---|---|---|---|---|
| n=4, init 0.1 | 0.00182 | 0.00019 | **8.0×** | 4/5 |
| n=6, init 0.1 | 0.00690 | 0.00026 | **26.4×** | **5/5** |
| n=4, init π | 0.00277 | 0.00392 | 3.6× | 3/5 |
| n=6, init π | 0.03299 | 0.48632 | 0.1× | 1/5 |

A uniform draw on [−π, π] throws the reference away before the first gradient step. **Any marginal
median over wide-init runs understates a reference effect by construction** — so this is the
clearest confirmation of the project's reference-state mechanism, not a counterexample to it.

And it's an argument for the Hadamard control: `QFT|0…0⟩ = H^⊗n|0…0⟩`, so the whole 26× is available
from *n* single-qubit gates.

## The pictures

| Figure | What it shows |
|---|---|
| **`D1_hamiltonian_structure`** | **The Hamiltonian itself**, drawn — one row per Pauli term, one column per qubit, coloured by Pauli letter. Bare = clean staircase of X and Y. After sine = pure Z, one qubit per term (this is what "diagonalised" looks like). After QFT = 904 terms of every letter everywhere. |
| **`D2_basis_assignment`** | **The measurement recipe**, drawn — one row per setting, one column per qubit, labelled with the basis. Every row is a single colour: no model needs a mixed per-qubit pattern. |
| **`D3_commutation_all_models`** | Full commutation matrices for all five models. For TFIM the "commute" and "same setting" matrices are **identical** — the visual proof no entangling readout can help it. |
| **`D4_letter_budget`** | Which Pauli letters each qubit is asked for. Bare: only X and Y. Sine: pure Z. QFT/FFFT: all three smeared everywhere. |
| `C1_commutation_matrices` | TightBinding commutation, bare vs QFT vs sine — ordered → noise → uniform |
| `C2_commutation_vs_transform` | Commuting fraction per transform, against the random 50% baseline |
| `C3_conflict_location` | Conflicts per qubit — interior vs edge |
| `M1`–`M4` | Settings, shot cost, boundary conditions, and the finite-shot VQE experiment |

## Contents

```
report.pdf                 the write-up
README.md                  this file
tex/report.tex             LaTeX source
tex/tables/T1..T5.tex      generated tables
figures/M1..M4.{pdf,png}   generated figures
data/*.json                all numerical results
scripts/                   everything, see below
```

| Script | Purpose |
|---|---|
| `pauli.py` | Pauli algebra, exact O(4ⁿn) decomposition, QWC / general commutation, grouping |
| `transforms.py` | dense matrices for every transform, taken from `qft_vqe/circuits.py` itself |
| `sine.py` | the DST-I basis and its Gaussian (Givens) circuit — the FSFT |
| `jw.py` | explicit Jordan-Wigner operators, matching the repo's own `verify_ffft_vs_qft.py` |
| `analyze.py` | Part A — bare Hamiltonian settings, basis maps, shot costs |
| `analyze_b.py` | Part B — rotated-observable cost for every transform |
| `commutation.py` | pairwise commutation / anticommutation, per-qubit conflict location |
| `commutation_transforms.py` | the same structure after each transform |
| `analyze_bc.py` | Part C — which transform diagonalises which boundary condition |
| `shot_experiment.py` | Part D — finite-shot VQE at a fixed budget, three readout strategies |
| `make_tables.py` / `make_figs.py` | measurement-cost tables and figures |
| `make_tables_comm.py` / `make_figs_comm.py` | commutation tables and figures |
| `make_figs_viz.py` | the D-series: Hamiltonians and basis assignment, drawn |
| `audit.py` | re-verifies all 32 headline numbers |

### Reproducing

Needs `numpy`, `scipy`, `matplotlib`, `pennylane`, and the repository checked out alongside:

```bash
python3 scripts/analyze.py          # Part A
python3 scripts/analyze_b.py        # Part B
python3 scripts/analyze_bc.py       # Part C
python3 scripts/shot_experiment.py  # Part D  (~30 min)
python3 scripts/commutation.py
python3 scripts/commutation_transforms.py
python3 scripts/make_tables.py
python3 scripts/make_tables_comm.py
python3 scripts/make_figs.py
python3 scripts/make_figs_comm.py
python3 scripts/make_figs_viz.py
python3 scripts/audit.py
tectonic tex/report.tex
```

---

## Validation

Nothing here is asserted without a check:

- Pauli decomposition round-trips to ≤9e-16 on random Hermitian matrices (n = 1–4), zero imaginary residual.
- Ground energies match the repo's own `exact_ground_state_energy` to ≤2.3e-13, all models, all sizes.
- All transform matrices unitary to ≤7e-16; `QFT|0…0⟩=|+…+⟩` and `FFFT|0…0⟩=|0…0⟩` reproduced to 1.000000000000.
- The repo's spin `TightBinding` is verified to be **exactly** the JW open fermionic chain: max|difference| = 0 at n = 4, 6, 8.
- Every sampling estimator verified unbiased against the exact expectation at 4×10⁶ shots.

## What to chase next

1. **A Hadamard-layer-before arm, as an O(n) control.** Should reproduce `QFT-Only-Before`
   everywhere the effect is a reference effect — including the 26× on TFIM — for *n* gates instead
   of O(n²). **Must be run at init 0.1**, or the effect averages away.
2. **The sine transform as a *reference*, not a readout** — the 1D analogue of the
   FFFT-as-state-prep result. That puts it on the reference axis the project's own data says
   matters, rather than the measurement axis, which only bites under finite shots.

## Limitations

- Grouping is greedy colouring — an **upper bound** on the minimum number of settings. Better grouping would only strengthen finding 1.
- Shot costs are evaluated at the exact ground state; away from convergence they differ.
- Full grouping of rotated observables is limited to n ≤ 6 (the rotated operator has up to 4ⁿ terms).
- The finite-shot VQE experiment is n = 4, one ansatz, one optimizer, 20 seeds — it demonstrates the mechanism, not a scaling law.
- Only particle-number-conserving Gaussian transforms were built; the Bogoliubov rotation TFIM needs is identified but not implemented.
- 1D models only. The 2D Hubbard model is interacting, so no Gaussian transform diagonalises it at U > 0 either.
