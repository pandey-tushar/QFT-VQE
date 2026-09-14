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

- **Final error tracks where the circuit starts.** Energy at θ=0 (the state each method
  hands the ansatz) vs final error, Spearman ρ: 2D Hubbard Phase 1 **+0.73**; 1D L-BFGS-B
  **+0.45** (`full_benchmark`) and **+0.60** (`aqft_quick_v2`); 1D COBYLA +0.34; SPSA ≈ 0
  (optimizer noise dominates). The random initial parameters themselves predict nothing
  (ρ ≈ 0). It's a strong trend, not a rule: the method with the best reference also ends
  best in about half of the 1D settings. Script `scripts/start_error.py`, plot
  `plots/start_vs_final.png`.
- **"Before" transforms on |0…0⟩ are just state prep.** QFT and AQFT both map |0…0⟩ to
  |+…+⟩, so QFT-Only-Before and AQFT2-Only-Before give identical numbers in every
  `aqft_quick_v2` setting. The TFIM (h/J=3) "Before" wins come from |+…+⟩ being close to the
  paramagnetic ground state, and 2D TFIM shows the same thing (Phase 2 preliminary).
- **FFFT as state prep wins, FFFT as a wrapper loses** (2D Hubbard 2×3). With the same
  real-space HVA and only the reference changed, the FFFT-built Fermi sea beats product and
  random references in all 15 U/depth cells (Cliff's δ = −1), e.g. U=4, L=6: 0.9% vs 42%.
  Wrapping the ansatz with the FFFT instead (Phase 1) loses to `none` everywhere. See
  `2D Experiments/RESULTS.md`.

**Open question (active):** whether a partial QFT^α (α≈0.5) is *genuinely* optimal
for interacting models or just one of several bunched variants — current data
cannot tell. See [HYPOTHESIS.md](HYPOTHESIS.md).
