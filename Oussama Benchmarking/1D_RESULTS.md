# 1D QFT-Assisted VQE — Benchmark Results

Detailed report of the 1D benchmark, produced by the analysis notebook
[`qft_vqe_analysis.ipynb`](qft_vqe_analysis.ipynb) over `qft_vqe_results_quiver.csv`
(1010 runs). The notebook is committed alongside this report and **renders with
all tables and plots inline** on GitHub — open it for the figures.

> **Read the [caveats](#what-this-does-not-show-read-before-quoting-any-number)
> first.** This is a single-seed, ragged-grid dataset. Every number below is
> *provisional* with respect to optimiser randomness.

---

## 1. Dataset and coverage

- **1010 runs, 0 failures, 0 duplicate run keys.**
- **Models (1D):** TFIM (434), KitaevChain (192), XXZ (192), HeisenbergXXX (64),
  TightBinding (64), XY (64).
- **Sizes:** `n_qubits ∈ {6 (539 runs), 8 (471 runs)}`.
- **Ansätze:** RealAmplitudes (296), EfficientSU2_linear (242), HEA (236), HVA (236).
- **Optimisers:** COBYLA (472), **QUIVER (462)**, SPSA (76).
- **Seeds:** only **2 distinct** (0, 1). **One run per (configuration × method) cell.**
- **Methods:** `Standard` (no-QFT, n=243) plus QFT-variant × composition. Only
  `Standard` and the three `AQFT2Frac-*-a05` compositions are well-powered
  (n ≈ 239–242); every other QFT variant ran only on a tiny corner (n ≤ 6).

**Statistical method.** Because each cell has exactly one run, seed variance is
**unmeasurable**. Comparisons are therefore **paired at the configuration level**
— each method is compared to the `Standard` baseline at the *same*
`(model, param, n_qubits, ansatz, optimizer, seed)` — using median + IQR,
percentile bootstrap 95% CIs (5000 resamples), the Wilcoxon signed-rank test, and
Cliff's δ. Pairing removes the dominant configuration-to-configuration spread.

---

## 2. Headline result

**Only one method beats the no-QFT baseline with a bootstrap-CI-separated
improvement:**

> **`AQFT2Frac-Only-Before-a05`** — median relative error **1.45× lower** than
> `Standard`, over **242 paired configurations**. Paired-difference bootstrap
> 95% CI = **[−1.41e-2, −2.03e-3]** (excludes 0); win-rate **61%**; Wilcoxon
> **p = 0.045**; Cliff's δ = **−0.125 (negligible)**.

Every `after` and `sandwich` composition is **worse** than baseline — e.g.
`AQFT2Frac-Only-After` 0.73× (p = 1.4e-8), `AQFT2Frac-Sandwich` 0.79×
(p = 2.7e-4). Applying the transform **after** the ansatz consistently hurts.

**Mechanism — not basis diagonalisation.** The QFT leaves **89–97%** of the
tight-binding Hamiltonian's Frobenius weight off-diagonal (the fermionic FFFT
leaves ~1e-15). The gain is a **landscape / optimiser effect**: a fixed
entangling change of variables that makes the ansatz easier to optimise — *not*
the QFT "rotating into the eigenbasis".

---

## 3. Method ranking (rankable methods, n ≥ 10)

| method | n | median rel_error | IQR | bootstrap 95% |
|---|---:|---:|---|---|
| **AQFT2Frac-Only-Before-a05** | 242 | **5.995e-2** | [4.67e-3, 1.85e-1] | [4.98e-2, 7.04e-2] |
| Standard (no-QFT) | 243 | 6.824e-2 | [3.09e-2, 1.87e-1] | [5.94e-2, 8.73e-2] |
| AQFT2Frac-Sandwich-a05 | 239 | 9.671e-2 | [3.91e-2, 2.16e-1] | [7.79e-2, 1.12e-1] |
| AQFT2Frac-Only-After-a05 | 240 | 1.150e-1 | [5.58e-2, 2.66e-1] | [1.00e-1, 1.41e-1] |

The underpowered `*-Only-Before` variants (QFT/AQFT2/FFT/FracQFT, n = 6) show a
median ~3.8e-3, but that is **degenerate optimiser noise on one easy corner**, not
a finding — see §7.

---

## 4. Per-model winners (best method + optimiser per model × size)

Best `(method, optimiser)` by median rel_error. **Every winner uses QUIVER.**

| model | n=6 winner | median rel | n=8 winner | median rel |
|---|---|---:|---|---:|
| **TFIM** | AQFT2Frac-Only-Before | **8.8e-4** | AQFT2Frac-Only-Before | **1.4e-3** |
| **KitaevChain** | AQFT2Frac-Only-Before | 5.2e-3 | AQFT2Frac-Only-Before | 1.2e-2 |
| HeisenbergXXX | Standard | 6.4e-2 | Standard | 5.8e-2 |
| XXZ | Standard | 6.5e-2 | Standard | 6.4e-2 |
| TightBinding | Standard | 5.4e-2 | AQFT2Frac-Only-Before | 5.4e-2 |
| XY | AQFT2Frac-Only-Before | 7.6e-2 | Standard | 6.7e-2 |

**Pattern:** `AQFT2Frac-Only-Before` wins **decisively on TFIM and KitaevChain**
(on TFIM n=8 it is 16.3× better than the runner-up; on KitaevChain n=6, 4.9×),
while `Standard` wins on the Heisenberg-type models (Heisenberg, XXZ) by small
margins. TightBinding / XY are split with small margins. *(One run per cell →
these winners carry no within-cell error bar; treat as provisional.)*

---

## 5. Optimiser comparison (accuracy and cost)

| optimiser | n | median rel | IQR | median wall (s) | median steps |
|---|---:|---:|---|---:|---:|
| **QUIVER** | 462 | **5.73e-2** | [1.93e-2, 1.26e-1] | 282.9 | 150 |
| SPSA | 76 | 8.76e-2 | [4.85e-2, 1.48e-1] | 20.6 | 150 |
| COBYLA | 472 | 1.25e-1 | [4.53e-2, 2.95e-1] | 6.6 | 150 |

Paired (same config): **QUIVER > COBYLA** (median Δ +3.20e-2, p = 3.5e-47),
**QUIVER > SPSA** (p = 5.3e-11), COBYLA > SPSA (p = 8.0e-5) — all CIs exclude 0.

**Cost-adjusted verdict.** QUIVER is **1.72× more accurate** than COBYLA but costs
**46.2× the wall-time** (median ratios over 462 paired configs) → an exchange rate
of ~0.037× accuracy per unit extra time → **unfavourable**. **COBYLA is the better
default when wall-time is the constraint; QUIVER is the accuracy leader when it is
not.**

---

## 6. Ansatz comparison

| ansatz | n | median rel | median n_params | median 2-qubit gates |
|---|---:|---:|---:|---:|
| **RealAmplitudes** | 296 | **4.23e-2** | 18 | 25 |
| EfficientSU2_linear | 242 | 6.58e-2 | 36 | 22 |
| HEA | 236 | 8.51e-2 | 24 | 22 |
| HVA | 236 | 3.29e-1 | 4 | 34 |

**HVA ranks last** with the *fewest* parameters (median 4): at `n_layers=2` the
Hamiltonian-adapted ansatz is **parameter-starved** — its expressivity, not its
structure, is the binding constraint here.

---

## 7. Cost vs accuracy, and the `before` degeneracy trap

**Pareto front** over rankable methods (n ≥ 10) = **{Standard (14 two-qubit gates,
rel 0.068), AQFT2Frac-Only-Before (31 two-qubit gates, rel 0.060)}**. The extra
accuracy costs extra gates.

**The `before` composition is physically degenerate — verified.** From `|0…0>`
every controlled-phase gate has a zero control, so only the Hadamards act and all
QFT variants prepare `|+>^n` **identically**. In the data: at `composition=before`,
across the 5 variants the final energy is **100% bit-identical** (max spread
0.000e+00); only the **gate count and depth differ**. Consequence:

- **Accuracy** differences among QFT variants at `before` are *optimiser noise*,
  not physics — variant-vs-variant accuracy is meaningful **only at `after` /
  `sandwich`.**
- **Cost** differences at `before` are real: 4 variants reach the identical
  accuracy (3.757e-3) at 2-qubit costs [22, 25, 28, 28] → `AQFT2-Only-Before`
  reaches it cheapest (22 gates), i.e. *truncating the QFT is free here*.
  (n = 6 — a hypothesis to re-run, not a result.)

---

## 8. What this does **NOT** show (read before quoting any number)

- **One run per cell.** Optimiser randomness is entirely unmeasured; every CI
  above describes spread **across configurations**, not seed-to-seed
  reproducibility. **Nothing here is a reproducibility claim.**
- **The 16-method grid is not populated.** Only 4 methods have n ≥ 10; the rest
  ran on a single model/size corner and are excluded from ranking. A ranking over
  a ragged grid is **descriptive, not causal**.
- **`before` is degenerate** (§7): variant-vs-variant accuracy there is noise.
- **No scaling claim.** Only n_qubits ∈ {6, 8}; two sizes cannot establish a trend.
- **Not an eigenbasis effect.** Measured off-diagonal weight refutes any "rotating
  into the eigenbasis" description.
- **Conditional on the setup:** untuned hyperparameters, fixed `n_layers=2`, fixed
  150-iteration budget.

---

## 9. Sanity flags (possible bugs, not physics)

- **8 runs with `rel_error == 1.0` exactly** (final_energy ≈ 0): the optimiser
  never left the initial state. Models: TightBinding, XY. Ansatz: **HVA**. Likely
  an initialisation/optimiser issue worth investigating, not a physical result.

---

## 10. Bottom line

The only real, CI-separated effect is a **modest 1.45× (negligible effect-size)**
improvement from **AQFT2Frac applied *before* the ansatz**, concentrated on **TFIM
and KitaevChain**, via a **landscape/optimiser** mechanism (not diagonalisation).
Applying the transform *after* the ansatz hurts. **QUIVER** is the most accurate
optimiser but is **not cost-effective** versus COBYLA. All results are
single-seed / provisional.

**Recommended next step:** a seeded re-run (≥ 5 seeds) on the four populated
methods to attach genuine error bars, plus a fix for the 8 HVA/`rel_error=1`
stalls.

---

*Source notebook: [`qft_vqe_analysis.ipynb`](qft_vqe_analysis.ipynb) (open on
GitHub to view all tables and plots inline). Data: `qft_vqe_results_quiver.csv`.*
