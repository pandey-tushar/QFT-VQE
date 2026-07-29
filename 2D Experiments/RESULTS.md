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
- ▫️ Next lattice up the ladder: **3×4 (24 qubits)** — verified non-degenerate.
  *Not 3×3:* 9 sites is odd, no Sz=0 half-filling, nearest filling is 4-fold
  degenerate (same confound as 2×2). Needs a circuit engine (dense build infeasible).

## References

Kivlichan *et al.*, PRL **120**, 110501 (2018) · Wecker *et al.*, PRA **92**,
042303 (2015) · Verstraete–Cirac–Latorre, PRA **79**, 032316 (2009) · Ferris,
PRL **113**, 010401 (2018) · *Adaptive directional gradients for parameterised
quantum circuits*, arXiv:2606.09734.
