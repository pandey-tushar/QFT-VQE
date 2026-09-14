# QFT-VQE Findings: When Does the Transform Help?

One verdict row per Hamiltonian. "Proof" combines our measured best method
(empirical) with the analytic reason (theory).

## Scope & caveats (read first)

- **Empirical numbers are conditional, not universal.** The strong sub-5% gains
  below come from one favorable setting: optimizer **L-BFGS-B**, ansatz
  **EfficientSU2_linear**, sizes **n = 4 and 6**, 5 seeds (`aqft_quick_v2.csv`, the re-run on
  current code; identical to the original `aqft_quick.csv` except the FracQFT-Sandwich and
  FracQFT-Only-After rows).
  Absolute errors *and rankings* shift with ansatz, optimizer, and size.
- **Gains shrink at larger n / averaged settings.** Across the full sweep
  (4–10q, all optimizers incl. SPSA, all ansatze — `full_benchmark.csv`) a QFT
  variant still beats Standard on **4 of 5 models**, but only by ~1% absolute
  (e.g. TightBinding QFT-Sandwich 14.8% vs Std 15.7%; Heisenberg QFT-Only-Before
  25.3% vs Std 26.8%). The headline gains are best-case, not typical.
- **FFFT is not in any committed sweep yet.** FFFT rows/claims below are
  **theory + single-seed smoke tests only**, explicitly tagged *(FFFT untested)*.
  Do not cite FFFT numbers as results until the HPC sweep lands.
- Rows tagged *(prov.)* lack a full Frac/FFFT sweep (only the 4 base methods run).
- **FracQFT-inverse fix (resolved).** The old `fractional_qft(inverse=True)` negated
  the angles but kept forward gate order, so it wasn't the true adjoint
  (‖F⁻ᵃFᵃ − I‖ ≈ 0.3–0.45 at α=0.5). It's fixed on master (true `qml.adjoint`,
  roundtrip ≈ 10⁻¹⁶) and the full table was re-run as `aqft_quick_v2` (Sept 2026).
  Only FracQFT-Sandwich and FracQFT-Only-After moved, by small amounts, and no
  headline below changed.

## Table

| Hamiltonian | Explicit formula | k-space structure | Hypothesis | Empirical proof (this setting) | Category |
|---|---|---|---|---|---|
| **TightBinding** | `H = -t Σ_j (c†_j c_{j+1} + h.c.)` | Diagonal: `Σ_k ε_k n_k`, `ε_k = -2t cos k` — **for the fermionic (FFFT) transform only**; the qubit QFT acts on binary-encoded indices, not modes, and leaves H ~93% off-diagonal (see `2D Experiments/code/verify_ffft_vs_qft.py`: FFFT off-diag ~1e-15 vs QFT ~0.93) | FFFT diagonalizes it; qubit-QFT gains are landscape effects, not eigenbasis rotation | **AQFT2-Only-After 2.41% < Std 3.18%** (aqft_quick_v2). FFFT expected to help but *(FFFT untested in committed data)*. | **QFT-family helps (small); FFFT is the true eigenbasis transform** |
| **XYModel** | `H = J Σ_j (X_jX_{j+1}+Y_jY_{j+1})` | Free-fermion via JW, **no pairing** (XX+YY → hopping only); gapless | Should behave like TightBinding — Fourier/FFFT natural | **QFT-Only-Before 20.9% < Std 21.4%** *(prov.: only 4 base methods run; Frac/FFFT not yet)*. Theory: maps to free fermions | **QFT-family helps (free fermion)** *(prov.)* |
| **HeisenbergXXX** | `H = J Σ_j (X_jX_{j+1}+Y_jY_{j+1}+Z_jZ_{j+1})` | Not diagonal; GS in total-k=0 sector, finite correlation length | Interacting → full QFT may over-rotate; a partial rotation might help | **QFT-family beats Standard, variants bunched:** FracQFT-After 4.03%, QFT-After 4.17%, AQFT2-Before 4.34%, all ≈40% below Std 7.03% (aqft_quick_v2). Data does **not** cleanly separate partial vs full QFT. Theory: no free-fermion map; QFT aligns symmetry sector only | **QFT-family helps (partial ≈ full, not separated)** |
| **XXZModel** | `H = Σ_j [J_xy(X_jX_{j+1}+Y_jY_{j+1}) + J_z Z_jZ_{j+1}]`, `J_z=0.5` | Interacting; U(1) symmetric, gapless XY-like phase | Like Heisenberg — expect QFT-family to help once tested | **QFT-Only-Before 23.1% < Std 23.8%** *(prov.: Frac/FFFT not yet run)*. Theory: interacting, to confirm | **QFT-family helps** *(prov.)* |
| **TransverseIsing (h/J=3)** | `H = -J Σ_j Z_jZ_{j+1} - h Σ_j X_j` | Free-fermion via JW **with pairing** (BdG); deep paramagnet, GS ≈ `|+⟩^⊗n` | Standard already near-exact; full FFFT wrong basis (needs Bogoliubov); at most a partial rotation | In this setting FracQFT-Before 0.035% vs Std 0.337% (aqft_quick_v2) — but Standard is *already* ~10⁻³ and with RealAmplitudes reaches ~10⁻⁵, so "10× better" is ansatz-specific, not a robust QFT win. FFFT expected to fail (pairing) *(FFFT untested)*. Theory: pairing ⇒ pure Fourier insufficient | **Standard already strong; QFT marginal** |
| **KitaevChain** | `H = Σ_j[-t(c†_jc_{j+1}+h.c.) + Δ(c_jc_{j+1}+h.c.)] - μ Σ_j(n_j-½)` | Free-fermion **with pairing** (BdG); topological for `|μ|<2t` | FFFT does spatial Fourier; ansatz must learn per-k Bogoliubov. Trivial phase (μ≫2t) more Fourier-like | *(prov.: HPC μ-sweep in progress; not in `HAMILTONIAN_BUILDERS` on master)*. Theory only: like TFIM, pairing ⇒ Fourier alone insufficient | **Provisional (theory only)** |

## Working taxonomy (HYPOTHESIS, not yet proven)

This 4-regime split is our organizing hypothesis. Regimes 1 and 3 have the most
support; the pairing and interacting boundaries are partly theoretical and the
gains are small once averaged over settings.

1. **Number-conserving free fermions** (TightBinding, XY): Fourier is the exact
   eigenbasis → QFT-family helps. *Best supported.*
2. **Pairing free fermions** (TFIM, Kitaev): Fourier alone leaves a Bogoliubov
   rotation undone → full FFFT expected to fail; partial/ansatz-completed needed.
   *FFFT side untested in committed data.*
3. **Interacting spin models** (Heisenberg, XXZ): no exact free-fermion map; QFT
   variants help but partial-vs-full is **not** separated by current data.
4. **Already-simple / symmetry-broken** (TFIM at large h): Standard is near-exact;
   QFT adds little.
5. **Interacting fermions with a local interaction** (2D Fermi-Hubbard): the
   transform actively **hurts**. The FFFT diagonalizes the hopping exactly
   (off-diag 1.0 → 4e-15) but a real-space-local U term becomes dense in momentum
   space, so the ground state is *not* simpler and FFFT worsens as U grows
   (matched-reference 2x2 and 2x3: plain none wins at every U, FFFT ~10–12× worse
   at large U). Lesson: momentum rotation only helps when the interaction stays
   local in the rotated basis. See `2D Experiments/2D_phase0_hubbard_report.pdf`.

> **Caveat on regime 3.** The "interacting → QFT helps" evidence is 1D spin
> chains at small n with one optimizer/ansatz, and a matched-reference test on
> 2D Hubbard showed the apparent advantage there was reference placement, not the
> transform. Treat regime 3 as provisional until re-checked with fair references.
> The start-state analysis below points the same way.

## What actually drives the gains: the starting state

*(Revised Sept 2026 after an independent review; the first version overstated the 1D
correlation. Paper draft: `paper/main.tex`.)*

- **2D Hubbard 2×3: FFFT as state prep wins, FFFT as a wrapper loses.** Wrapping the HVA
  in the FFFT loses to `none` in 56 of 60 comparisons (Cliff's δ = −1; exceptions are
  FFFT-Sandwich at L=4, U≥2, δ = −0.84, and at U=0, L=2 where both are at machine
  precision). With no wrapper and only the reference changed, the free-fermion (FFFT)
  reference beats clustered-product and random references in all 15 U/depth cells
  (δ = −1, e.g. U=4, L=6: 0.9% vs 42%) and a Néel-like product reference in 13 of 15. At
  U/t=8, where the Néel-like and free-fermion references start equally close (0.31), the
  Néel-like start wins at L=2 (0.13 vs 0.26). Final error follows reference error here
  (ρ = +0.73 over the 375 wrapper runs, init θ in [−0.5, 0.5]).
- **1D: the reference only matters when parameters start near zero.** With init in
  [−π, π] the starting state is essentially random (median start error 1.0) and within a
  fixed model, size and ansatz the reference/final correlation is ≈ 0 (mean ρ = 0.00 over 51
  settings). The pooled ρ = 0.45 is just differences in difficulty between models. With
  init in [−0.1, 0.1] (`init_small`, 90 runs), QFT-Only-Before (reference |+…+⟩) cuts the
  TFIM h/J=3 error 10× at n=4 (δ = −0.68) and 26× at n=6 (δ = −1); the gain is gone with
  wide init.
- **A better reference energy is not enough, and basis effects can be large.** QFT-Only-After
  has the same |+…+⟩ reference as QFT-Only-Before but is ~100× worse than no transform on TFIM
  (δ = +1) and over 1000× worse than QFT-Before, so a harmful basis effect can exceed the
  reference effect. For tight binding |+…+⟩ has lower energy than |0…0⟩ but QFT-Before is worse
  with small init (δ = +1.00, +0.80). For Heisenberg both references are related by a global
  spin rotation, yet QFT-Only-After is 12 to 24% better in the median at both sizes and inits
  (δ between −0.12 and −1), a modest basis effect in the helpful direction. Cliff's δ in 1D
  treats per-seed differences below 1e-3 percentage points as ties.
  QFT-Before and AQFT2-Before agree to within 3e-6 (same reference, same local moves).

**Open question (active):** whether a partial QFT^α (α≈0.5) is *genuinely* optimal
for interacting models or just one of several bunched variants — current data
cannot tell. See [HYPOTHESIS.md](HYPOTHESIS.md).
