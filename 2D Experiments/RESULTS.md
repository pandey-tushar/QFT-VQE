# Results — 2D Benchmarking (Phase 0 validation, QUIVER, Phase 1 exploratory)

Results produced by [`code/phase0.ipynb`](code/phase0.ipynb) — a single,
self-contained notebook (Phase 0 validation, QUIVER, the Hubbard sweep, and a
fair-baseline test). Reproduce by running it top to bottom (VS Code / Jupyter) —
see [Reproduce](#reproduce).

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

**Fair-baseline test (notebook Section 4).** To separate under-convergence from a
real effect, the notebook now gives the `none` arm more HVA depth (L ∈ {2,4,6,…})
and more seeds (best + median), exact L-BFGS-B, both arms, and checks: **(a)** does
`none` at U=0 fall toward 0 as L grows (confirming L=2 was under-converged)? and
**(b)** does any FFFT advantage survive at a converged, deeper baseline? An
advantage that persists on a fair baseline is the RQ1 signal; if it collapses once
`none` converges, the 0.45 was an artifact. A clean Phase-1 result additionally
needs a non-degenerate lattice (2×3+), a fair warm-start reference, and
median-over-≥5-seeds.

---

## Reproduce

- **One notebook:** open [`code/phase0.ipynb`](code/phase0.ipynb) and *Run All*
  (cell 1 installs `pennylane numpy scipy matplotlib`). Sections: 1 Phase 0
  (exact) · 2 QUIVER · 3 Hubbard `U/t` sweep (both arms × both optimisers) ·
  4 fair-baseline depth/seed test.
- Raw CSVs: [`results/phase0_tightbinding.csv`](results/), [`results/phase1_hubbard_2x2.csv`](results/).
- Optimiser configs list `QUIVER` in every phase ([`configs/`](configs/)).

## Status & next steps

- ✅ Phase 0 validated (M1 gate cleared).
- ✅ QUIVER (arXiv:2606.09734) implemented inline and wired across the configs
  and the notebook.
- ✅ Fair-baseline test added to the notebook (Section 4): HVA depth + seed sweep
  for both arms with exact L-BFGS-B, to check whether the FFFT advantage survives
  a converged `none` baseline.
- ▫️ Re-run the 2×3 `none` QUIVER cell with more seeds to remove the stall.
- ▫️ Phase 1 proper: 2×3+ lattice, fair reference, fixed deeper ansatz, ≥5 seeds
  with median + IQR — then the FFFT-advantage-vs-U question can be answered.

## References

Kivlichan *et al.*, PRL **120**, 110501 (2018) · Wecker *et al.*, PRA **92**,
042303 (2015) · Verstraete–Cirac–Latorre, PRA **79**, 032316 (2009) · Ferris,
PRL **113**, 010401 (2018) · *Adaptive directional gradients for parameterised
quantum circuits*, arXiv:2606.09734.
