# Results — 2D Benchmarking (Phase 0 validation, QUIVER, Phase 1 exploratory)

Results produced by [`code/phase0.ipynb`](code/phase0.ipynb) — a single,
self-contained notebook (Phase 0 validation, QUIVER, the Hubbard sweep, a
fair-baseline test, and a matched-reference test). Reproduce by running it top to
bottom (VS Code / Jupyter) — see [Reproduce](#reproduce).

All figures below are from actual runs (`default.qubit`, PennyLane 0.42.3).

---

## Methods (summary)

Spinless **2D tight-binding** (Phase 0) and spinful **2D Fermi–Hubbard**
(Phase 1), periodic boundaries, Jordan–Wigner mapped (row-major site ordering,
so `U_2D = F_x ⊗ F_y` is exact). Exact ground energy from free-fermion
mode-filling, cross-checked by exact diagonalisation (ED).

- **Ansätze** — particle-conserving **Givens** network (`SingleExcitation`) for
  Phase 0 (Kivlichan *et al.*, PRL **120**, 110501 (2018)); a shallow
  **Hamiltonian Variational Ansatz** (L=2) for Phase 1 (Wecker *et al.*, PRA
  **92**, 042303 (2015)).
- **Transform arms** — `none` and `FFFT-Only-Before`. The FFFT is applied as the
  dense Gaussian / matchgate unitary of `F_x ⊗ F_y` (Verstraete–Cirac–Latorre,
  PRA **79**, 032316 (2009); Ferris, PRL **113**, 010401 (2014)).
- **Optimisers** — `L-BFGS-B` (exact adjoint gradients, high precision) and
  **QUIVER** (arXiv:2606.09734), a shot-efficient forward-mode
  directional-gradient + Adam optimiser. QUIVER is implemented inline in the
  notebook (Section 2).

---

## Phase 0 — tight-binding validation (the M1 gate)

**Exact optimiser (L-BFGS-B). Gate: PASS iff `rel_error < 1e-8`.**

| lattice | qubits | arm | E₀ | rel_error | status |
|---|---:|---|---:|---:|---|
| 2×2 | 4 | none | −4 | 2.1e-12 | **PASS** |
| 2×2 | 4 | ffft | −4 | 2.4e-13 | **PASS** |
| 2×3 | 6 | none | −6 | 1.4e-13 | **PASS** |
| 2×3 | 6 | ffft | −6 | 1.4e-11 | **PASS** |

All cells clear the gate → the lattice / JW / FFFT / Givens / ED machinery is
correct. Particle number ⟨N⟩ conserved to < 1e-6; FFFT off-diagonal weight
~1e-15. Analytic ground energies E₀ = −4 t (2×2), −6 t (2×3), −8 t (3×3) are
reproduced by both mode-filling and ED.

> **3×3 (9 qubits):** the `none` arm passes at rel ≈ 2.4e-10; the dense-FFFT arm
> is slow to simulate exactly on `default.qubit` and is best run on
> `lightning.qubit` (or with a Givens-circuit FFFT). Same physics as 2×2/2×3.

## Phase 0 — with QUIVER (shot-efficient optimiser)

**QUIVER is shot-efficient, *not* machine-precision** — reported with its shot
budget and **not** gated on 1e-8.

| lattice | arm | rel_error | shots (modelled) |
|---|---|---:|---:|
| 2×2 | none | 7.3e-07 | 23,672 |
| 2×2 | ffft | 1.5e-05 | 21,194 |
| 2×3 | none | **1.5e-01** ⚠ | 39,554 |
| 2×3 | ffft | 2.5e-04 | 31,306 |

⚠ **Known issue:** the 2×3 `none` arm **stalled** (single seed) on the larger
15-parameter landscape. It needs more seeds / epochs (or a warm start) before it
is quoted. The 2×2 arms and the 2×3 FFFT arm converge to the expected 1e-4–1e-7
range at ~20–40k shots.

---

## Phase 1 — 2×2 Hubbard `U/t` sweep (EXPLORATORY — not a result)

Shallow HVA (L=2), fixed half-filling product reference, particle-hole-symmetric
interaction (half-filling is the exact ground state). **This run is confounded**
— weak `none` baseline, 2×2 periodic Fermi-level degeneracy, seed noise — and is
a quick look, **not** a Phase-1 result.

**L-BFGS-B:**

| U/t | E₀ | rel_none | rel_ffft | advantage = none − ffft |
|---:|---:|---:|---:|---:|
| 0 | −8.000 | 4.5e-01 | 3.2e-15 | +0.45 |
| 1 | −8.298 | 5.2e-01 | 3.1e-02 | +0.49 |
| 2 | −8.682 | 5.8e-01 | 6.1e-02 | +0.52 |
| 4 | −9.657 | 6.7e-01 | 1.1e-01 | +0.56 |

**QUIVER** (FFFT arm, ~15k shots each) tracks L-BFGS-B closely: rel = 1.3e-8 /
3.1e-2 / 6.1e-2 / 1.1e-1 at U = 0 / 1 / 2 / 4 — i.e. both optimisers hit the same
shallow-ansatz floor.

**Interpretation (read carefully).** FFFT strongly helps this shallow ansatz at
every tested U, and the advantage *grows* with U rather than fading. Before
reading this as physics, note the tell: at **U = 0** the model is **free
fermions**, whose exact ground state is a single Slater determinant a
particle-conserving ansatz should reach easily — yet the `none` arm still sits at
**~45%** error. That 45% at U = 0 almost certainly means the shallow L=2 `none`
arm is **under-converged** (it cannot rotate the fixed clustered reference to the
ground state without the FFFT), **not** that FFFT is genuinely 0.45 better. So the
sweep mostly measures reference placement / 2-layer expressivity, compounded by
the 2×2 Fermi-level degeneracy and single-seed noise — it does **not** yet answer
"does the FFFT advantage fade with U."

**Fair-baseline test — result (notebook Section 4).** Giving the `none` arm more
HVA depth (L ∈ {2,4,6}) and 4 seeds (best + median), exact L-BFGS-B, both arms:

| U/t | L | none (best) | ffft (best) | advantage |
|----:|--:|----:|----:|----:|
| 0 | 2 | 4.51e-1 | 2.9e-15 | +4.51e-1 |
| 0 | 4 | 4.17e-1 | 3.6e-14 | +4.17e-1 |
| 0 | 6 | 4.17e-1 | 1.3e-11 | +4.17e-1 |
| 2 | 2 | 5.77e-1 | 6.1e-2 | +5.16e-1 |
| 2 | 4 | 5.36e-1 | 5.5e-2 | +4.82e-1 |
| 2 | 6 | 5.34e-1 | 5.5e-2 | +4.79e-1 |

**(a) Does `none` at U=0 fall toward 0 with depth? No — it plateaus** (0.451 →
0.417 → 0.417 at L=2,4,6; median ≈ best, so not a lucky seed). More layers do not
rescue it. **(b) The advantage survives** (+0.42 at U=0, +0.48 at U=2) **but is
not an RQ1 signal.**

This **refines** the "just under-converged" reading: the L=2 baseline was not
merely under-*optimised* — the fixed real-space product reference leaves this HVA
family on an **expressivity/landscape ceiling** that depth to L=6 doesn't break.
So the FFFT advantage is **not** explained away as a lazy baseline, but it is
**also not interaction physics**: at U=0 (free fermions) the FFFT maps the
reference onto the *exact* ground state (rel ~1e-15 at every depth), so the +0.42
advantage there is a **non-interacting reference-basis** effect that persists at
U>0 only because `none` never recovers. **Net: the 2×2 sweep cannot decide "does
the FFFT advantage fade with U" — the `none` baseline is structurally handicapped
by reference placement, not under-optimised.** The decisive next step is a
non-crippled (basis-matched / warm-started) `none` reference and/or a
non-degenerate lattice (2×3+), with median-over-≥5-seeds.

**Matched-reference test — the advantage was reference, not FFFT (notebook Section 5).**
The plateau is a reference/symmetry-sector cap: the HVA conserves its generators'
symmetries (N, Sᶻ, total momentum), so it can't leave the sector of the real-space
reference |1111 0000⟩ — and the FFFT arm's reference FFFT|1111 0000⟩ *is* the Fermi
sea. So we gave **both** arms the Fermi-sea (HF) reference and let FFFT enter as an
**operator** (none/before/after/sandwich), sweeping U:

| U/t | none | before | after | sandwich |
|----:|----:|----:|----:|----:|
| 0 | 1.1e-12 | 4.2e-1 | 1.0 | 2.8e-14 |
| 1 | 3.0e-2 | 4.8e-1 | 1.0 | 3.2e-2 |
| 2 | 5.5e-2 | 5.4e-1 | 1.0 | 6.6e-2 |
| 4 | 8.6e-2 | 6.2e-1 | 1.0 | 1.3e-1 |

*(Fermi-sea reference, best rel_error, L=4.)* Two **exact** identities: matched
`none` = the old FFFT arm (advantage → 0), and `FS,before` = `clustered,none`
(reflection). **With references matched, plain `none` is best at every U — no FFFT
insertion wins**: `sandwich` ties at U=0 then gets *worse* with U (0.032 → 0.066 →
0.134 vs none's 0.030 → 0.055 → 0.086), `before`/`after` are far worse. **So FFFT
does NOT survive matched references on 2×2: the whole advantage was reference
placement, not a basis / landscape / interaction effect. No RQ1 signal here — do
not scale this number to Phase 1.** A real RQ1 test needs a non-degenerate lattice
(2×3+) with a fair, matched reference.

---

## Phase 1 — full U/t sweep (2×3 anisotropic, matched reference)

Full report: [`2D_phase1_hubbard_report.pdf`](2D_phase1_hubbard_report.pdf). Notebook:
[`code/phase1.ipynb`](code/phase1.ipynb). This is the definitive Phase 1 run and supersedes
the earlier quick preset.

**Correction on the lattice (important).** Making 2×3 *non-degenerate* under periodic
boundaries requires the `pbc_multi` convention, where the length-2 direction wraps and
carries its bond **twice** → |t_x| ≠ |t_y| (bond magnitudes {1, 2}). The single-particle gap
is genuinely 1 (non-degenerate), but this is an **anisotropic** tight-binding model, *not*
the isotropic 2×3 Hubbard model — the notebook's self-check gate prints this and refuses to
mislabel it. **The clean isotropic lattice is 3×4 (24 qubits)**, the next target. Read the
numbers below as "non-degenerate but *anisotropic* 2×3."

Setup: 5 arms (`none`, `FFFT-Before/After/Sandwich`, `QFT-Before` control), U ∈ {0,1,2,4,8},
depths {2,4,6}, **5 seeds** (median + bootstrap 95% CI), L-BFGS-B, half-filling (N=6). 375 runs.

**Median rel_error at depth L=6:**

| U/t | none | FFFT-Sandwich | FFFT-Before | FFFT-After | QFT-Before |
|----:|----:|----:|----:|----:|----:|
| 0 | 1.2e-15 | 1.6e-10 | 0.314 | 1.000 | 0.970 |
| 1 | 1.1e-3 | 5.7e-3 | 0.354 | 0.974 | 0.971 |
| 2 | 1.9e-3 | 2.0e-2 | 0.400 | 0.948 | 0.969 |
| 4 | 9.3e-3 | 7.1e-2 | 0.420 | 0.906 | 0.973 |
| 8 | 1.6e-2 | 1.9e-1 | 0.500 | 0.862 | 0.973 |

- **RQ1 (null):** `none` wins at every U and every depth; the best FFFT arm (`Sandwich`) is
  ~10–12× worse at large U and the gap *widens* with U. **Cliff's δ = −1 (maximal) for every
  basis-change arm vs `none`, at every U** — `none` beats each alternative on every seed.
  Depth helps `none` (0.26 → 0.016 at U=8, from L=2 to L=6) but the FFFT arms plateau.
- **RQ2 (strong negative):** the qubit-QFT control `QFT-Before` sits at **~97% error at every
  U** — the 1D "QFT-before helps" effect does **not** survive in 2D. (Diagnostic: the qubit
  QFT leaves off-diagonal weight = 1.0 at every U; it never diagonalises anything.)
- **RQ3 (not supported):** the a-priori off-diagonal weight climbs with U (FFFT: 0 → 0.13 →
  0.25 → 0.46 → 0.69), confirming "U goes dense in momentum," but its correlation with VQE
  error is only Spearman ρ = 0.40, p = 0.083 (n=20) — **not significant**;
  composition/placement dominates over off-diagonal weight.
- **Mechanism:** FFFT diagonalises the hopping but the local U goes dense in momentum space,
  so a momentum-space ansatz loses the locality that makes U cheap → worse as U grows. FFFT's
  right role is state prep of the Fermi-sea reference (how it enters here), not a change of
  variables around the ansatz.

Data: [`results/phase1_hubbard.csv`](results/phase1_hubbard.csv) (+ derived `phase1_*.csv`);
figures in [`results/figures/`](results/figures/).

---

## Phase 2 (preliminary) — 2D spin models (RQ2: does the *heuristic* QFT help?)

> **Status: PRELIMINARY — 253 / 720 runs, `L-BFGS-B` only (QUIVER pending).**
> Medians over the seeds present; numbers may shift as the grid finishes. Full report:
> [`2D_phase2_spin_report_PRELIMINARY.pdf`](2D_phase2_spin_report_PRELIMINARY.pdf).
> Notebook: [`code/phase2.ipynb`](code/phase2.ipynb) (Colab; resumable, saves per-run CSV).

**RQ2.** Does wrapping the ansatz with the (heuristic, non-fermionic) **QFT** help VQE on 2D
**spin** models, especially near criticality? Models: 2D **TFIM** (4×4, field sweep through
`h_c ≈ 3.044`), **Heisenberg**, **XXZ** (Δ sweep). Arms: `none` / `QFT-Before` / `QFT-After`
/ `QFT-Sandwich`. Each arm is run from **two matched start states** — **A** = `|0…0⟩` and
**B** = the classical product ground state (ferromagnet for TFIM, Néel for the antiferromagnets)
— and the pre-optimisation energy `rel_init` is logged, so a good *start* cannot be mistaken for
a real transform advantage (the Phase-1 lesson, applied here by design).

**Headline (preliminary): no genuine QFT advantage.** Where a QFT arm "wins," `rel_init` shows
it began from a luckier start, not that the transform helped the optimiser. When both arms are
given a matched *good* reference, plain `none` wins on all three models.

**TFIM 4×4 — median `rel_error` (L-BFGS-B).** `none` shown for the `|0⟩` start; QFT rows are
start-independent. Best per row in **bold**.

| h/J | `none` | `QFT-Before` | `QFT-After` | `QFT-Sandwich` |
|---|---|---|---|---|
| 1 | **0.0158** | 0.0314 | 0.0390 | 0.0357 |
| 2 | **0.0911** | 0.0912 | 0.1201 | 0.1127 |
| 3.044 | 0.0568 | **0.0443** | 0.0536 | 0.0550 |
| 4 | 0.0279 | **0.0208** | 0.0275 | 0.0274 |
| 5 | 0.0164 | **0.0119** | 0.0166 | 0.0164 |

The `QFT-Before` "win" at `h ≥ h_c` is a **start-state effect**: in the paramagnet `QFT|0⟩` is
already almost the ground state, so `QFT-Before` starts at `rel_init = 0.07/0.04/0.02` at
`h = 3.044/4/5` while `none` starts at `0.39/0.52/0.61` — the shallow ansatz never closes that
gap. At `h = 1` the roles reverse (`none` starts better and wins).

**Antiferromagnets — median `rel_error`, matched Néel reference (start B).** Best per row in **bold**.

| model | `none` | `QFT-Before` | `QFT-After` | `QFT-Sandwich` |
|---|---|---|---|---|
| Heisenberg | **0.1897** | 0.2508 | 0.3468 | 0.3417 |
| XXZ Δ=0.5 | 0.2415 | **0.2009** | 0.2769 | 0.3335 |
| XXZ Δ=1 | **0.1897** | 0.2594 | 0.3039 | 0.2555 |
| XXZ Δ=2 | **0.1357** | 0.1887 | 0.2876 | 0.3213 |

`none` is best on Heisenberg and XXZ Δ=1,2. The single exception, XXZ Δ=0.5, sits inside the
noisy ~25% band and **flips** to `none` under the `|0⟩` start — not a robust effect. `none`'s
Néel start is far better than `|0⟩` (`rel_init` 0.44–0.62 vs 1.7–2.7): matching the reference is
what makes `none` strong, exactly as designed.

**Mechanism.** Across *all* cells the post-VQE `rel_error` tracks the pre-VQE `rel_init` — no arm
reaches low final error from a poor start, and every apparent QFT "win" coincides with the QFT
giving a lower `rel_init`. So the transform acts as a (sometimes lucky) **state-prep**, not as a
basis change that helps the optimiser.

**Preliminary verdict:** **RQ2 so far — no genuine QFT advantage**, consistent with the
pre-registered "No". *Caveats:* `L-BFGS-B` only (**QUIVER pending**); 253/720 runs; some cells
have uneven seed counts; the Néel reference is exact only on bipartite lattices (4×4); all AFM
arms sit near ~20–35% error (shallow ansatz is expressibility-limited there, so small arm gaps
are weak evidence). To firm up: finish the grid (+QUIVER, all seeds), then re-issue with
bootstrap CIs and Cliff's δ as in Phase 1. Data: `results/phase2_spin.csv` (Google Drive, live).

---

## State-prep experiment: FFFT as state preparation (2×3, L-BFGS-B)

Spec: [`STATEPREP_SPEC.md`](STATEPREP_SPEC.md). Script: [`code/stateprep.py`](code/stateprep.py). 300 runs (225 + a `neel` arm added after review).

Phase 1 showed the FFFT loses when it wraps the ansatz. Here the real-space HVA is fixed and
only the reference changes: `product` (|clustered⟩), `hf` (FFFT|clustered⟩ = Fermi sea, FFFT
discarded after state prep) and `random` (Haar-random state at half filling, Sᶻ=0).
`hf_givens` (the same Fermi sea written as a Slater determinant, which is what a Givens network
prepares) matches `hf` to 12 decimals in the sanity gate, so it isn't swept separately.
U ∈ {0,1,2,4,8}, depths {2,4,6}, 5 seeds, same init params and optimizer settings as Phase 1.

**Median rel_error at L=6:**

| U/t | product | neel | hf | random |
|----:|----:|----:|----:|----:|
| 0 | 0.315 | 0.307 | 1.4e-14 | 0.887 |
| 1 | 0.354 | 0.262 | 1.1e-3 | 0.899 |
| 2 | 0.397 | 0.241 | 1.9e-3 | 0.896 |
| 4 | 0.420 | 0.185 | 9.4e-3 | 0.905 |
| 8 | 0.499 | 0.112 | 1.6e-2 | 0.895 |

- **Added after review: `neel` arm** (75 more runs, 300 total). Checkerboard product state,
  one electron per site, spin (x+y) mod 2 (frustrated, since Ly=3 is periodic and odd). Its
  reference error falls from 1.0 at U=0 to 0.31 at U=8, where it equals `hf`'s. `hf` beats it in
  13 of 15 cells; at U=8 `neel` wins at L=2 (0.13 vs 0.26, δ = +0.60) and is close at L=4
  (δ = −0.52). Which reference wins tracks which starts closer.
- Note: on this lattice the free-fermion reference is also a product of rung bonding orbitals
  (single-particle spectrum {−4, −1, −1, 0, 3, 3}), so a handful of Givens rotations prepares it
  too; the FFFT is one compiler for it, not the only one.
- `hf` beats `product` and `random` in all 15 (U, L) cells, **Cliff's δ = −1 in every cell**. The
  gap doesn't close with depth (U=4: 0.104 vs 0.651 at L=2, 9.4e-3 vs 0.420 at L=6), which is
  the spec's "strong result".
- Starting error (median `rel_init`): `hf` goes 0 → 0.31 as U goes 0 → 8, `product` 1.00 → 1.69,
  `random` ≈ 1.0. From a good start depth keeps helping; from `product` or `random` it barely moves.
- Reproduction: `hf` is the same setup as Phase 1's matched `none`. 65 of 75 runs match to
  ~1e-14. The other 10 are L=6 runs that hit the L-BFGS-B iteration cap in both, where tiny
  float differences change the path (one U=8 run landed in a worse minimum, 0.074 vs 0.029).
- **Reading:** with Phase 1 this separates the two roles. The FFFT wrapped around the ansatz
  never helps; the FFFT used to build the Fermi-sea reference is what makes the HVA work at all.
  Caveats: anisotropic 2×3 only, noiseless L-BFGS-B only, and a Hartree-Fock start beating a bad
  start is expected physics. The new part is showing that this is the whole of the FFFT's value here.

Data: [`results/stateprep_hubbard.csv`](results/stateprep_hubbard.csv),
[`results/stateprep_summary.csv`](results/stateprep_summary.csv); figure
[`results/figures/stateprep_rel_error.png`](results/figures/stateprep_rel_error.png).

---

## Reproduce

- **One notebook:** open [`code/phase0.ipynb`](code/phase0.ipynb) and *Run All*
  (cell 1 installs `pennylane numpy scipy matplotlib`). Sections: 1 Phase 0
  (exact) · 2 QUIVER · 3 Hubbard `U/t` sweep (both arms × both optimisers) ·
  4 fair-baseline depth/seed test · 5 matched-reference test (2×2) · 6 **2×3 RQ1**
  (non-degenerate, matched reference; QUICK/full presets).
- **Phase 1 full sweep:** [`code/phase1.ipynb`](code/phase1.ipynb) — U/t sweep, 5 arms,
  depths {2,4,6}, 5 seeds; writes [`results/phase1_hubbard.csv`](results/) + derived
  `phase1_*.csv` and [`results/figures/`](results/figures/). Report:
  [`2D_phase1_hubbard_report.pdf`](2D_phase1_hubbard_report.pdf).
- **Phase 2 (spin models):** [`code/phase2.ipynb`](code/phase2.ipynb) — Colab notebook,
  TFIM/Heisenberg/XXZ, 4 arms × 2 matched starts × QUIVER + L-BFGS-B; **resumable**
  (per-run CSV to Google Drive, skips completed `run_key`s), keep-alive snippet, all CPU
  cores. Config [`configs/phase2_spin.yaml`](configs/). Preliminary report:
  [`2D_phase2_spin_report_PRELIMINARY.pdf`](2D_phase2_spin_report_PRELIMINARY.pdf).
- **State-prep experiment:** [`code/stateprep.py`](code/stateprep.py), plain Python, run from
  the repo root. `--check` runs only the sanity gate, `--analyze` rebuilds the tables and figure
  from the CSV. About 70 min on a laptop, ~2.5 GB RAM peak.
- Raw CSVs: [`results/phase0_tightbinding.csv`](results/), [`results/phase1_hubbard_2x2.csv`](results/),
  [`results/phase1_hubbard_2x3_matched.csv`](results/), [`results/phase1_hubbard.csv`](results/).
- Optimiser configs list `QUIVER` in every phase ([`configs/`](configs/)).

## Status & next steps

- ✅ Phase 0 validated (M1 gate cleared).
- ✅ QUIVER (arXiv:2606.09734) implemented inline and wired across the configs
  and the notebook.
- ✅ Fair-baseline test **run** (Section 4): more depth does **not** rescue the
  `none` arm (plateaus at ~0.42 at U=0 through L=6) → the FFFT advantage is a
  reference-basis effect, not resolved interaction physics.
- ✅ Matched-reference test **run** (Section 5): with both arms on the Fermi-sea
  reference, plain `none` is best at every U and **no FFFT insertion wins** →
  **the 2×2 advantage was reference placement, not FFFT. No RQ1 signal; do not
  scale the 2×2 number to Phase 1.**
- ✅ **Real RQ1 test DONE (Section 6): 2×3 (non-degenerate), matched reference.**
  Plain `none` wins at every U (U=2: 10×, U=4: 7.6×, U=8: 12×); FFFT (`sandwich`)
  worsens as U grows. Same pattern as 2×2 → **not a degeneracy artifact; FFFT gives
  no advantage. RQ1 is NULL on 2×3** (a legitimate negative result). FFFT
  diagonalises the hopping perfectly (off-diag 1.0 → 4.2e-15) yet does not help.
- ✅ **Full Phase 1 sweep DONE** ([`code/phase1.ipynb`](code/phase1.ipynb),
  [report](2D_phase1_hubbard_report.pdf)): 5 arms, depths {2,4,6}, 5 seeds. **RQ1 null**
  (`none` best at every U and depth; Cliff's δ = −1); **RQ2 strong negative** (`QFT-Before`
  ~97% at all U — the 1D heuristic dies in 2D); **RQ3 not supported** (ρ = 0.40, p = 0.083).
  Caveat: 2×3 under `pbc_multi` is **anisotropic** (|t_x| ≠ |t_y|) — 3×4 is the clean test.
- 🔬 **Phase 2 STARTED (spin models, RQ2 — heuristic QFT):** preliminary 253/720 runs,
  L-BFGS-B only. **No genuine QFT advantage** on TFIM/Heisenberg/XXZ; apparent QFT "wins"
  track a luckier start state (`rel_init`) and flip under a matched reference. See the
  Phase 2 section above and [`2D_phase2_spin_report_PRELIMINARY.pdf`](2D_phase2_spin_report_PRELIMINARY.pdf).
  *Next:* finish the grid (+QUIVER, all seeds) → final report with bootstrap CIs / Cliff's δ.
- ✅ **State-prep experiment DONE** ([spec](STATEPREP_SPEC.md)): same real-space HVA, only the
  reference changes. The FFFT-built Fermi sea beats clustered-product and random references in
  every U/depth cell (Cliff's δ = −1) and a Néel-like product reference in 13 of 15 (the Néel-like
  start wins at U=8, L=2, where both start equally close). The FFFT's value here is preparing a
  good reference, not basis rotation.
- ▫️ Next lattice up the ladder: **3×4 (24 qubits)** — verified non-degenerate.
  *Not 3×3:* 9 sites is odd, no Sz=0 half-filling, nearest filling is 4-fold
  degenerate (same confound as 2×2). Needs a circuit engine (dense build infeasible).

## References

Kivlichan *et al.*, PRL **120**, 110501 (2018) · Wecker *et al.*, PRA **92**,
042303 (2015) · Verstraete–Cirac–Latorre, PRA **79**, 032316 (2009) · Ferris,
PRL **113**, 010401 (2018) · *Adaptive directional gradients for parameterised
quantum circuits*, arXiv:2606.09734.
