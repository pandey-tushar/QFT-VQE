# PLAN.md — 2D Benchmarking Campaign Roadmap

Implementation order, sweeps, methodology, feasibility, and timeline.
Model definitions and the literature review live in [`MODELS.md`](MODELS.md).

---

## 1. Research questions

The campaign is organised around five falsifiable questions. Each has a
**pre-registered prediction** — recorded now, before the runs, so that a negative
result is a result rather than a retrofit.

| # | Question | Prediction | Kill criterion |
|---|---|---|---|
| **RQ1** | Does **FFFT** preprocessing improve VQE on 2D fermionic models vs no transform? | Yes at small `U/t`, decaying to nothing by `U/t ≈ 8` | No improvement at `U/t ≤ 1` ⇒ implementation bug, not physics |
| **RQ2** | Does the 1D "QFT-Before helps" effect survive in 2D? | **No** — it was small-system/optimiser luck | If it survives with effect size \|δ\| > 0.3 at n ≥ 16, that's the paper |
| **RQ3** | Does **off-diagonal weight** (a cheap classical number) predict VQE gain? | Yes — monotone relationship | No correlation ⇒ drop the diagnostic |
| **RQ4** | At what `U/t` does the FFFT advantage vanish? | Crossover at `U/t ≈ 2–4` | — (measurement, not a hypothesis) |
| **RQ5** | Does disorder destroy the advantage? | **Yes** — Fourier is the eigenbasis only of translation-invariant systems | If the advantage survives strong disorder, the mechanism is misunderstood |

**RQ2 and RQ5 are the honest core.** They are designed so that "the transform doesn't
help" is a publishable outcome. See [§8](#8-honest-risk-register).

---

## 2. Implementation order

Strictly sequential. Each phase gates the next; do not start N+1 until N's exit criteria
are met.

### Phase 0 — Infrastructure & validation (**must pass first**)

| Task | Exit criterion |
|---|---|
| 2D lattice geometry + snake JW ordering | Unit tests on 2×2, 2×3, 3×3 |
| FFFT circuit (Givens/matchgate, `F₂` gates) | Reproduces `verify_ffft_vs_qft.py` off-diag ≈ 1e-15 |
| fSWAP network (diagonal interleaving, per Hagge 2020) | Vertical hops correct; parity signs verified vs ED |
| Bogoliubov transform (for A9) | Diagonalises p+ip BdG to ~1e-14 |
| **2D tight-binding + FFFT + Givens ansatz → exact energy** | **rel_error < 1e-8** |
| Exact diagonalisation baseline (sparse Lanczos) | Matches known values at 2×2, 2×3 |

> **Gate:** if 2D tight-binding + FFFT does not hit machine-precision energy with a trivial
> ansatz, everything downstream is meaningless. Fix before proceeding.

### Phase 1 — Fermi-Hubbard core (**the central experiment**)

The `U/t` sweep from free to strongly-correlated. This is the paper's spine.

> **Correction (2026-07, from the RQ1 runs).** The scaling ladder is **2×3 → 3×4**,
> **not** 2×3 → 3×3. **3×3 is Fermi-level DEGENERATE at half-filling**: 9 sites is odd, so
> there is no `Sz=0` half-filling, and the nearest filling lands in a **4-fold-degenerate
> shell** — the *same* confound that made the 2×2 result a reference-placement artifact.
> On a degenerate lattice the Fermi-sea reference is not unique, so the matched-reference
> RQ1 test is ill-defined there. The next **clean (non-degenerate)** lattice is **3×4
> (24 qubits)**, which needs a circuit/tensor engine (dense 24-qubit build is infeasible,
> ~1 TB). Use 3×3 only for geometry/JW **unit tests**, never as an RQ1 data point.
>
> **RQ1 first pass is done** on 2×2 and 2×3 (both non-degenerate check enforced in the
> notebook): with matched references, FFFT gives **no** advantage on either — see
> [`RESULTS.md`](RESULTS.md). RQ1 looks null; firm it up with the full 2×3 run, then 3×4.

- Lattices: 2×2 (8q) → 2×3 (12q) → **3×4 (24q)**  *(3×3 skipped — degenerate; see above)*
- `U/t ∈ {0, 1, 2, 4, 8}`, half-filling
- Transforms: `none` / `FFFT-Before` / `FFFT-Sandwich` / `QFT-Before` (as an
  explicit *control* to test RQ2)
- Ansätze: HVA (Hubbard-adapted), EfficientSU2, HEA, number-preserving (NP)
- Optimizers: COBYLA, SPSA, L-BFGS-B, Adam
- Seeds: **5** minimum
- Deliverable: gain-vs-`U/t` curve with CIs → answers RQ1 and RQ4

### Phase 2 — Spin models

- **2D TFIM**: 4×4 (16q), `h/J ∈ {1.0, 2.0, 3.044, 4.0, 5.0}` — criticality knob
- **2D Heisenberg**: 4×4 (16q) — best-calibrated baseline
- **XXZ**: `Δ ∈ {0.5, 1.0, 2.0}` — continuity with the 1D suite
- Transforms: `none` / `QFT-{Before,After,Sandwich}` — **labelled as heuristic**
- Deliverable: does the QFT heuristic survive 2D and criticality? (RQ2)

### Phase 3 — Kitaev honeycomb (the bridge)

The only 2D spin model with an exact fermionic solution ⇒ the only one where FFFT and
QFT arms can be compared *on the same spin Hamiltonian*.

- Isotropic point (`K_x=K_y=K_z`, gapless) and anisotropic (gapped)
- Arms: `none` / `QFT-Before` / **`FFFT-Before` (Majorana)**
- Deliverable: direct head-to-head of the correct transform vs the heuristic one — the
  cleanest single figure in the paper.

### Phase 4 — Falsification (disorder)

- Anderson–Hubbard 2×3/3×3, `W/t ∈ {0, 0.5, 1, 2, 4}`, **≥10 disorder realisations**
- Random-field Ising 4×4
- Prediction: FFFT advantage → 0 as `W` grows (RQ5)

### Phase 5 — Scaling

- Hubbard **3×4 (24q)** → 4×4 (32q, tensor-network or large node only)  *(3×3 is
  degenerate at half-filling — skip for RQ1; see Phase 1 correction)*
- TFIM 4×4 (16q) → 5×4 (20q) → 5×5 (25q)
- Gradient-variance (barren-plateau) scan vs *n* per transform arm
- Deliverable: does any advantage survive scaling, or is it a small-system artifact?

### Phase 6 — Optional breadth

J₁–J₂ (frustration), kagome (comparison to Bosse & Montanaro / Kattemölle), ℤ₂ LGT
(negative control), Bose-Hubbard (the one defensible non-fermionic Fourier arm).

---

## 3. Transform variants to evaluate

Extends the 1D `composition` axis. **Fermionic and heuristic arms are kept separate and
never pooled.**

| Variant | Definition | Applies to |
|---|---|---|
| `none` | ansatz only (**baseline — always run**) | all |
| `QFT-Only-Before` | QFT → ansatz | all (heuristic) |
| `QFT-Only-After` | ansatz → QFT | all (heuristic) |
| `QFT-Sandwich` | QFT → ansatz → QFT⁻¹ | all (heuristic) |
| **`FFFT-Only-Before`** | FFFT → ansatz | fermionic + Kitaev |
| **`FFFT-Sandwich`** | FFFT → ansatz → FFFT⁻¹ | fermionic + Kitaev |
| **`FFFT-Only-After`** | ansatz → FFFT | fermionic |
| `AQFT{k}-*` | approximate QFT, truncation `k` | all — **carry over from 1D: AQFT2 was the 1D winner** |
| **`AFFFT{k}-*`** | approximate FFFT (drop small Givens angles) | fermionic — *new, untested, high value* |
| `Bogoliubov-*` | BdG transform | A9 (p+ip) |
| `FFFT-partial` | FFFT on rows only / one axis | 2D fermionic — *2D-specific, novel* |
| `FracFFFT-α` | fractional FFFT, α ∈ [0,1] | fermionic — future |

**Priority within this axis:** `none` and `FFFT-Before` first (they answer RQ1);
`QFT-Before` next (RQ2); the rest after.

> **Carry-over from the 1D campaign:** AQFT2 matched full QFT bit-for-bit on several 1D
> models while halving 2-qubit gates. The analogous **approximate FFFT** — dropping
> small-angle Givens rotations — is untested and could be the campaign's best efficiency
> result. Flagged as high-value/low-cost.

---

## 4. Ansätze

| Ansatz | Rationale | Priority |
|---|---|---|
| **HVA** (Hubbard/model-adapted) | Alternates hopping and interaction layers — the natural partner of the FFFT arm; the literature standard for Hubbard | **1** |
| **Givens / Slater** | Exact for free fermions ⇒ Phase-0 validation | **1** |
| **Number-preserving (NP)** | Conserves particle number; Alvertis et al. report it outperforms on Hubbard | **2** |
| EfficientSU2 | 1D continuity — direct comparability with existing results | 2 |
| HEA | Generic control | 2 |
| RealAmplitudes | 1D continuity | 3 |
| Gauge-invariant | Required for C1 (ℤ₂ LGT) | 4 |
| QCNN / MERA | 2D hierarchical structure | 5 |

**2D-specific note:** `linear` entanglement patterns inherited from 1D are *wrong* for 2D
geometry. Add a **`grid` entangler** matching lattice adjacency, and treat
`entanglement ∈ {linear, grid}` as an experimental axis — it is a plausible confound for
any 1D→2D comparison.

---

## 5. Optimizers

Reuse the registry from the 1D suite. Jones/Mineh/Montanaro (arXiv:2411.13742) benchmarked
30 optimisers over 372 Hubbard instances — align where possible for comparability.

| Tier | Optimizers | When |
|---|---|---|
| **Core** | COBYLA, SPSA, L-BFGS-B, Adam | every phase |
| Extended | Powell, Nelder-Mead, GD, QNG | Phase 2+, n ≤ 16 |
| Large-n | **COBYLA, SPSA only** | n ≥ 18 (parameter-shift ≈ 2·#params circuit evals per gradient) |

**Rule:** hyperparameters are **fixed across transform arms**. Tuning per-arm and reporting
winners is the single easiest way to manufacture a fake result.

---

## 6. Methodology

Inherited from the 1D campaign, with 2D-specific additions.

**Metrics.** Relative error vs exact ground energy (primary); per-site error (comparable
to Alvertis et al.); iterations-to-threshold; circuit depth; 2-qubit gate count; **fSWAP
count** (new — the dominant 2D overhead); gradient variance.

**Statistics.** ≥5 seeds; report **median + IQR** alongside mean (VQE distributions are
heavy-tailed — the 1D data had a seed at 26% error next to seeds at 3.5%);
bootstrap 95% CIs; **Cliff's δ** vs the `none` baseline; explicit failure rate.
Single-seed numbers are never reported as findings.

**Controls (non-negotiable).**
- `none` arm in every cell — without it, transform claims are meaningless.
- Positive control: 2D tight-binding (transform *must* help).
- Negative control: strong disorder / ℤ₂ LGT (transform *must not* help).

**A priori diagnostic.** Compute off-diagonal weight classically for every
(model, params) before running VQE. Cheap, and it makes RQ3 testable.

**Reproducibility.** Per-run seeding; hash-based run keys; resumable CSV; results
committed to `results/`.

---

## 7. Computational feasibility

Statevector memory = 2ⁿ × 16 bytes (complex128); gradients and intermediates multiply this.

| Qubits | Statevector | Example system | Verdict |
|---:|---:|---|---|
| 8 | 4 KB | Hubbard 2×2 | trivial |
| 12 | 64 KB | Hubbard 2×3 | trivial |
| 16 | 1 MB | TFIM 4×4 | easy |
| 18 | 4 MB | Hubbard 3×3 | comfortable (`lightning.qubit`) |
| 20 | 16 MB | TFIM 5×4 | comfortable |
| 24 | 256 MB | kagome 24 | fine on a node |
| 25 | 512 MB | TFIM 5×5 | fine on a node |
| 28 | 4 GB | — | careful |
| **32** | **64 GB** | **Hubbard 4×4** | **large node or tensor networks only** |
| 36 | 1 TB | Heisenberg 6×6 | infeasible exactly |

**Honest constraints:**
- **ED baselines are the real bottleneck**, not the VQE. Full-Hilbert-space Lanczos is
  practical to ~20–24 qubits. Beyond that, use symmetry-resolved ED (momentum/Sz sectors),
  DMRG, or QMC (sign-free models only) — and *say which* in every table.
- **2D circuits are deeper than 1D** at equal *n*: fSWAP networks add O(L) depth per
  hopping layer. Expect several-fold longer runtimes than the 1D campaign at the same
  qubit count.
- **Disorder averaging multiplies cost by ~10.** Budget Phase 4 accordingly.
- **4×4 Hubbard (32q) is not a laptop calculation.** Alvertis et al. reached it with
  tensor networks, not statevector. Plan accordingly or drop it.
- Frustrated models (A5, B3, B4) have **weak or no classical baselines** — accuracy claims
  there are unfalsifiable without DMRG collaboration.

---

## 8. Honest risk register

| Risk | Likelihood | Mitigation |
|---|---|---|
| FFFT gives no benefit once `U/t > 0` | **High** | This *is* RQ4. The `U/t` curve is the result either way. |
| QFT arm shows nothing in 2D | **High** | Predicted (RQ2). Publish as a correction to 1D over-claiming. |
| fSWAP overhead eats any FFFT gain | Medium | Measure fSWAP count as a first-class metric; report accuracy-per-gate, not just accuracy. |
| Barren plateaus at n ≥ 18 kill all arms | Medium | Phase-5 gradient scan detects this early; HVA is more plateau-resistant than HEA. |
| ED baseline unavailable at target size | Medium | Cap headline claims at n ≤ 20; use DMRG/QMC above. |
| 2D entangler confound (linear vs grid) | Medium | Treat as an explicit axis, not a fixed choice. |
| Scope creep across 30+ models | **High** | Enforce the 6-model core ([`MODELS.md §9`](MODELS.md#9-recommended-minimal-suite)). Breadth kills depth. |

**The campaign is designed to be publishable if the central hypothesis fails.** "We
implemented the physically correct fermionic transform, measured exactly where its
advantage lives and dies across `U/t` and disorder, and showed the QFT heuristic does not
generalise from 1D to 2D" is a solid contribution — arguably more useful than a positive
result, and far more defensible.

---

## 9. Timeline

Assumes one part-time researcher + a modest HPC allocation. Milestones are gated on
**exit criteria**, not calendar dates.

| Week | Phase | Milestone | Exit criterion |
|---|---|---|---|
| **1–2** | 0 | Lattices, JW snake ordering, ED baselines | Unit tests pass on 2×2/2×3/3×3 |
| **3–4** | 0 | FFFT + fSWAP networks | **M1:** tight-binding + FFFT → rel_error < 1e-8 |
| **5–7** | 1 | Hubbard `U/t` sweep, 2×2 → 2×3 | **M2:** gain-vs-`U/t` curve with CIs (RQ1, RQ4) |
| **8–9** | 2 | TFIM + Heisenberg 4×4 | **M3:** verdict on RQ2 (does QFT survive 2D?) |
| **10–11** | 3 | Kitaev honeycomb, FFFT vs QFT head-to-head | **M4:** the paper's key figure |
| **12–13** | 4 | Disorder sweeps (≥10 realisations) | **M5:** verdict on RQ5 |
| **14–16** | 5 | Scaling to 18–25q + plateau scan | **M6:** does anything survive scaling? |
| **17–18** | — | Analysis, writing, figures | Draft |
| 19+ | 6 | Optional breadth (J₁–J₂, kagome, ℤ₂ LGT) | only if M1–M6 are clean |

**Decision point at M2 (week 7).** If FFFT shows no advantage even at `U/t = 0–1`, stop
and debug — that is a bug, not physics. If the advantage exists but dies by `U/t = 2`,
that is the honest headline and the campaign should pivot to characterising the crossover
precisely rather than chasing breadth.

**Critical path:** M1 → M2 → M4. Phases 4–6 are elaboration; those three carry the paper.

---

## 10. Immediate next actions

1. Run [`code/verify_ffft_vs_qft.py`](code/verify_ffft_vs_qft.py) — confirm the premise on your machine.
2. Implement `lattices.py` (geometry + snake JW ordering + fSWAP routing).
3. Implement `ffft.py` (Givens/`F₂` circuit) — validate against the script's dense FFFT.
4. Port the 1D `ExperimentSpec` / `ExperimentManager`, adding `transform`, `lattice`,
   `Lx`, `Ly`, and `fswap_count` fields.
5. Hit **M1**. Everything else waits on it.

---

*See [`MODELS.md`](MODELS.md) for model definitions and references, [`README.md`](README.md) for orientation.*
