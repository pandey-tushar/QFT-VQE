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

## The three findings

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

### 2. Every transform in the benchmark makes measurement worse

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

### 3. The benchmark used the wrong Fourier transform

The 2D campaign adopted the FFFT precisely because it diagonalises free fermions. It does — **for
periodic chains**. Every Hamiltonian in the benchmark is an **open** chain:

| Boundary | FFFT (DFT) | FSFT (sine) |
|---|---|---|
| **open** ← what the benchmark ran | 0.35 – 0.50 off-diagonal, **fails** | **~1e-16, exact** |
| periodic ← what the diagnostic tested | **~1e-16, exact** | 0.29 – 0.32, fails |

The justifying diagnostic (`verify_ffft_vs_qft.py`) was run on periodic chains and then applied to
open ones.

**The constructive result:** the fermionic **sine** transform — same O(n²) Givens network as the
FFFT, just a DST-I basis instead of a DFT — reduces TightBinding and XY to

> **one measurement setting, all-Z, zero rotation gates**, at n = 4, 6, 8, to ≤1e-15.

It does not help Heisenberg or XXZ (genuinely interacting — no Gaussian transform will), and makes
TFIM worse (it needs a Bogoliubov rotation, not a mode rotation).

---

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
| `analyze_bc.py` | Part C — which transform diagonalises which boundary condition |
| `shot_experiment.py` | Part D — finite-shot VQE at a fixed budget, three readout strategies |
| `make_tables.py` / `make_figs.py` | all tables and figures |

### Reproducing

Needs `numpy`, `scipy`, `matplotlib`, `pennylane`, and the repository checked out alongside:

```bash
python3 scripts/analyze.py          # Part A
python3 scripts/analyze_b.py        # Part B
python3 scripts/analyze_bc.py       # Part C
python3 scripts/shot_experiment.py  # Part D  (~30 min)
python3 scripts/make_tables.py
python3 scripts/make_figs.py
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

## Limitations

- Grouping is greedy colouring — an **upper bound** on the minimum number of settings. Better grouping would only strengthen finding 1.
- Shot costs are evaluated at the exact ground state; away from convergence they differ.
- Full grouping of rotated observables is limited to n ≤ 6 (the rotated operator has up to 4ⁿ terms).
- The finite-shot VQE experiment is n = 4, one ansatz, one optimizer, 20 seeds — it demonstrates the mechanism, not a scaling law.
- Only particle-number-conserving Gaussian transforms were built; the Bogoliubov rotation TFIM needs is identified but not implemented.
- 1D models only. The 2D Hubbard model is interacting, so no Gaussian transform diagonalises it at U > 0 either.
