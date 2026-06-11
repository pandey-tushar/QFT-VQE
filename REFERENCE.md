# QFT-VQE — Research Reference

> **Revision note (2026-06).** This document was rewritten after a full review
> found (i) a correctness bug in the FracQFT inverse (finding F1), (ii) an
> exact circuit identity that reinterprets the Only-Before methods (F2), and
> (iii) a conceptual conflation between the qubit QFT and the fermionic
> Fourier transform (F3). Claims from the pre-revision document that did not
> survive are kept below, struck through with their post-mortem, because the
> *reasons* they failed are scientifically useful. Findings F1–F10 are
> cataloged in `docs/PLAN_STATUS.md`; every code change in `CHANGELOG.md`.

## What This Experiment Tests

The core question: **does wrapping a parameterized ansatz with the Quantum
Fourier Transform improve ground-state approximation for translationally
invariant lattice models — and if something improves, what actually causes
it?**

Twenty-two circuit methods in five families (all registered in
`qft_vqe/circuits.py::METHOD_REGISTRY`):

| Family | Methods | What it isolates |
|---|---|---|
| Baseline | Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After | the original hypothesis |
| **Controls** | Hadamard-Before, Hadamard-Sandwich, RandomEntangler-Before/-Sandwich | initialization effects; "any fixed entangler" effects |
| AQFT | AQFT2/3-Sandwich, AQFT2-Only-Before/After | are the high-frequency phases doing anything? |
| Fractional | FracQFT-\*-a05 (gate interpolation), TrueFracQFT-\*-a05 (matrix power), FracQFT-Sandwich-train (trainable α) | partial rotations; interpolation vs principled fractional power |
| **Fermionic** | FFT-Sandwich, FFT-Only-Before, FFT-Only-After | the *physically correct* momentum transform |

Plus the **HVA ansatz** (with physical reference states) as the
literature-standard baseline the hardware-efficient ansätze must be compared
against.

---

## Three exact facts (all pinned by unit tests)

### 1. The qubit QFT is not the lattice Fourier transform (F3)

The qubit QFT is the DFT on the **2ⁿ-dimensional Hilbert space**: it acts on
binary-encoded integers, `QFT|j⟩ = (1/√N) Σ_k e^{2πijk/N} |k⟩` with `N = 2ⁿ`.
The transform that diagonalizes free-fermion chains is the DFT on the **n mode
operators** (the fermionic Fourier transform), `b_k = (1/√n) Σ_j e^{2πijk/n} c_j`
— a completely different object. Under Jordan–Wigner a single-particle basis
rotation becomes a Givens network on qubits (Kivlichan et al., PRL 120,
110501; Ferris, PRL 113, 010401; Cervera-Lierta, Quantum 2, 114 — the exact
TFIM diagonalization circuit). For **open** chains the diagonalizing
single-particle basis is not even the plane-wave DFT but the **DST-I
standing-wave basis** `φ_k(j) = √(2/(n+1)) sin((j+1)(k+1)π/(n+1))`.

This is what the `FFT-*` methods implement (in-house Givens network in
`qft_vqe/transforms.py`; `qml.BasisRotation` was found to be unreliable for
some real orthogonal inputs — see CHANGELOG Phase 3). Two tests pin the
physics: `U†HU` is *exactly diagonal* for TightBinding/XY with
`min(diag) = E_GS`, and the Fock state with negative-energy modes occupied
maps to the exact ground state.

~~"TightBinding: H' = QFT H QFT† = Σ_k ε_k n_k — exactly diagonal in momentum
basis; any ansatz trivially finds the ground state."~~ **Wrong transform.**
That statement is true of the *fermionic* FT (now the FFT-Sandwich method);
the qubit-QFT-rotated `H'` is not diagonal and has no such guarantee.

### 2. QFT-Only-Before ≡ Hadamard layer (F2)

Acting on `|0…0⟩`, every controlled phase in the QFT has its control on a
qubit still in `|0⟩` and fires trivially; the swaps permute a symmetric
product. Hence **exactly** `QFT|0…0⟩ = |+⟩⊗ⁿ`, and the method
"QFT → Ansatz" is gate-for-gate equivalent to "H-layer → Ansatz"
(test: `test_qft_only_before_equals_hadamard_layer`; in-data check:
`Hadamard-Before` must tie `QFT-Only-Before` run for run). Two corollaries:

* Any "QFT-Only-Before improvement" is an **initial-state effect**
  (`|+⟩ⁿ` vs `|0⟩ⁿ`), connecting to the warm-start literature rather than to
  Fourier analysis.
* Likewise `FracQFT-Only-Before(α)` prepares the product state
  `(H^α|0⟩)⊗ⁿ` — a one-parameter family of product initializations.
* The *left* QFT in QFT-Sandwich is also just an H-layer on `|0…0⟩`; the
  sandwich = `|+⟩ⁿ` initialization + measurement of the QFT-rotated
  Hamiltonian.

### 3. "FracQFT" is an interpolation, not a matrix power (part of F1)

Scaling every gate angle by α does **not** produce `QFT^α` (the gates do not
commute; the DFT's eigenvalues are {±1, ±i} and its true fractional powers
are defined spectrally — cf. the discrete fractional Fourier transform
literature, Nature Commun. 7, 11027 (2016)). The gate-interpolated family is
a legitimate *heuristic* (and the forward circuits were always valid
unitaries); the principled matrix power is now available as `TrueFracQFT-*`,
and a **trainable-α** version (`FracQFT-Sandwich-train`) lets the optimizer
choose the interpolation — possible because
`H^α = e^{iπα/2}·RY(π/4)·RZ(πα)·RY(−π/4)` is a rotation generated by H.

**F1 (the bug):** the pre-2026-06 `fractional_qft(inverse=True)` kept the
forward gate order with negated angles, which is not the adjoint
(`‖F_inv·F − I‖ ≈ 0.45` at α=0.5). All pre-fix `FracQFT-Sandwich-a05` and
`FracQFT-Only-After-a05` data used a mislabeled unitary. Fixed via
`qml.adjoint`; regression test `test_frac_qft_inverse_is_adjoint`.

---

## The basis-rotation equivalence (corrected)

Writing the QFT-Sandwich expectation out (with the F2 identity applied):

```
min_θ ⟨0| QFT† U(θ)† QFT · H · QFT† U(θ) QFT |0⟩
    = min_θ ⟨+…+| U(θ)† · H' · U(θ) |+…+⟩ ,   H' = QFT H QFT†
```

QFT-Sandwich is standard VQE on the rotated Hamiltonian `H'`, started from
`|+⟩ⁿ`. It helps **iff** `H'` is easier for the ansatz than `H` — and because
the qubit QFT is not the lattice FT (fact 1), there is no a-priori reason it
should be for these models. `QFT-Only-After` is the cleaner probe of the
rotated-measurement effect alone: it equals Standard-VQE measuring
`QFT·H·QFT†` (wiring pinned by `test_fft_only_after_measures_rotated_hamiltonian`
for the FFT analogue).

## What the legacy data actually shows (post-fix statistical analysis)

Re-analysis of the committed 3,769-run sweep (`analyze_results.py`, paired by
seed, Wilson CIs, Holm-corrected Wilcoxon):

| Method vs Standard | n pairs | win rate [95% CI] | Holm p | verdict |
|---|---|---|---|---|
| QFT-Only-Before | 945 | 0.53 [0.50, 0.56] | 0.13 | **not significant** (≡ `|+⟩ⁿ` init) |
| QFT-Sandwich | 940 | 0.41 [0.37, 0.44] | 7×10⁻⁹ | significantly **worse** |
| QFT-Only-After | 939 | 0.39 [0.35, 0.42] | 6×10⁻¹³ | significantly **worse** |

~~"QFT-Only-Before beats Standard on 53% of matched configurations."~~
**The 53% is statistically indistinguishable from a coin flip** (median
log₁₀ error ratio −0.001), and the method is provably an initialization
change.

~~"FracQFT-Only-After-a0.5 improves Heisenberg by 42%; AQFT2/FracQFT beat
textbook QFT on every Hamiltonian."~~ **Suspended pending rerun**: the
Only-After/Sandwich cells used the F1-buggy inverse. The *Only-Before*
observations (e.g. the 10× TransverseIsing improvement) are unaffected by F1
but must be reframed as initial-state effects (fact 2): `(H^0.5|0⟩)⊗ⁿ` is a
product state partway toward `|+⟩ⁿ` — for TFIM at h=3 the exact ground state
has >90% fidelity with `|+⟩ⁿ`, so a near-`|+⟩ⁿ` product start is simply a
good warm start for that phase.

## Predictions for the post-fix campaign (`configs/controls_pilot.yaml`)

| Comparison | Prediction | What it would mean |
|---|---|---|
| Hadamard-Before vs QFT-Only-Before | **identical per seed** (exact identity) | data pipeline sanity check |
| RandomEntangler-\* vs QFT-\* | comparable | "any fixed entangler" explains QFT effects |
| FFT-Sandwich on TightBinding/XY | near-exact energies | correct transform trivializes free fermions |
| FFT-Sandwich on Heisenberg/XXZ | modest gain at best | interactions are not removed by a single-particle rotation |
| HVA vs all hardware-efficient ansätze | large win (cf. Wiersema et al.) | physics-aware ansatz remains the bar to clear |
| TrueFracQFT vs FracQFT (α=0.5) | different (neither obviously better) | interpolation ≠ matrix power, empirically |
| trainable α | drifts away from 0.5; model-dependent | the "right amount of Fourier" is learnable |
| TFIM h-sweep | QFT-family advantages collapse near h=1 (critical) | warm-start story, not momentum story |

---

## Key Literature

### The physically-correct momentum-space VQE (closest prior art)

**Quasiparticle Variational Quantum Eigensolver** — Velury & Wang,
arXiv:2511.16721 (2025). FFFT + HVA sandwich targeting quasiparticle
excitations of XXZ; matches Bethe-ansatz dispersions. Uses the **fermionic**
FT — precisely the distinction of fact 1. Our `FFT-*` methods are the
ground-state analogue.

**Exact Ising model simulation on a quantum computer** — Cervera-Lierta,
Quantum 2, 114 (2018). Exact diagonalization circuit for the TFIM:
fermionic FT + Bogoliubov. The "exact ceiling" any variational method should
be compared against on TFIM.

**Quantum simulation of electronic structure with linear depth and
connectivity** — Kivlichan et al., PRL 120, 110501 (2018). Givens-rotation
networks for single-particle basis changes (the construction behind
`apply_mode_rotation`). See also Ferris, PRL 113, 010401 (2014) (spectral
tensor networks / FFFT) and the OpenFermion `ffft` implementation.

### Ansatz and optimizer baselines

**Exploring entanglement and optimization within the Hamiltonian Variational
Ansatz** — Wiersema et al., PRX Quantum 1, 020319 (2020). HVA reaches >99%
fidelity on XXZ/Heisenberg chains with mild plateaus — the baseline our HVA
implementation follows (reference states = even-bond ground states).

**Performance comparison of optimization methods on variational quantum
algorithms** — Bonet-Monroig et al., arXiv:2111.13454. Optimizer rankings
change with hyperparameter tuning and budget accounting — the motivation for
`eval_budget` and the Spall-correct SPSA.

**Benchmarking optimizers for the Fermi-Hubbard HVA** — arXiv:2411.13742.
L-BFGS-B/BFGS dominate when gradients are good — consistent with our
adjoint-gradient L-BFGS-B results.

### Initialization (the honest frame for Only-Before effects)

**Slice-Wise Initial State Optimization for VQE on lattice models** —
arXiv:2509.13034. Physics-inspired initial states improve VQE on Heisenberg —
the literature context for `|+⟩ⁿ` / `(H^α|0⟩)ⁿ` product starts and HVA
reference states (warm starts), where the Only-Before story now lives.

### Fourier structure and trainability

**Fourier expansion in variational quantum algorithms** — Nemkov et al.,
arXiv:2304.03787. VQC outputs are finite Fourier sums in the *parameters*;
note this concerns parameter-space frequencies, not the lattice momentum
basis — relevant to expressibility, silent on whether a qubit-QFT layer
helps.

**Barren plateaus in variational quantum computing** — Ragone et al., Nature
Reviews Physics (2025). Symmetry-aligned circuit design mitigates plateaus —
motivates HVA and symmetry-sector methods; does not by itself favor the
qubit QFT over any other fixed layer (hence the RandomEntangler control).

**Implementation of quantum and classical discrete fractional Fourier
transforms** — Weimann et al., Nature Commun. 7, 11027 (2016). The spectral
definition of fractional DFTs used by `TrueFracQFT-*`.

---

## Conventions quick reference

| Item | Convention |
|---|---|
| TightBinding | `−(t/2) Σ (XᵢXᵢ₊₁ + YᵢYᵢ₊₁)` = JW of `−t Σ (c†c + h.c.)`; OBC spectrum `ε_k = −2t cos(kπ/(n+1))` |
| HeisenbergXXX | `+J Σ (XX+YY+ZZ)`, J>0 **antiferromagnetic** (2-site spectrum {−3J, J,J,J}) |
| XY | `+J Σ (XX+YY)` (free fermions, hopping 2J) |
| XXZ | `Jxy=1, Jz=0.5` → planar gapless phase (Δ=0.5) |
| TransverseIsing | `−J Σ ZZ − h Σ X`, J>0 **ferromagnetic**; critical at h/J=1; h=3 deep paramagnetic (GS ≈ `|+⟩ⁿ`) |
| Boundary | `obc` default; `pbc` = spin-level wraparound bond (exact translation invariance; JW parity sectors — see tests) |
| Qubit QFT | `qml.QFT` ≡ textbook DFT matrix, wire 0 = MSB (test-pinned) |
| seeds | seed controls initial ansatz parameters; same seed ⇒ same start across methods (valid pairing); SPSA perturbations use `default_rng([42, seed])` |
| rel_error_pct | `|E − E_exact| / |E_exact| × 100`; also recorded: fidelity, gap-normalized and per-site errors |

## Glossary additions

| Term | Meaning |
|---|---|
| FFT-\* methods | fermionic-transform layers (Givens network), NOT the qubit QFT |
| DST-I | type-I discrete sine transform — OBC standing-wave eigenbasis |
| TrueFracQFT | spectral matrix power QFT^α (dense, ≤12q diagnostics) |
| eval_budget | cap on objective evaluations — the cost-fair optimizer knob |
| Wilson CI / Holm p | win-rate confidence interval / multiplicity-corrected significance (see `qft_vqe/analysis.py`) |
