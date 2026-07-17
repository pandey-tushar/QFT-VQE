# MODELS.md — Candidate 2D Hamiltonians for QFT/FFFT-Assisted VQE

A literature-grounded survey of 2D lattice models for the `benchmark_2d` campaign:
what each model is, why it matters, its key parameters, whether the **standard QFT**
or the **Fermionic Fast Fourier Transform (FFFT)** is the physically correct
basis transform, and what classical baseline exists to check against.

> **Read [§1](#1-the-transform-question) first.** It determines the architecture of the
> entire campaign and corrects a misconception carried over from the 1D work.

---

## 1. The transform question

### 1.1 The QFT is not the fermionic mode transform

This is the single most important technical fact for this campaign, and it is
**numerically verified** in [`code/verify_ffft_vs_qft.py`](code/verify_ffft_vs_qft.py).

The *n*-qubit QFT is the discrete Fourier transform over ℤ<sub>2<sup>n</sup></sub> acting on the
**amplitudes** of the computational basis:

```
QFT |x⟩ = (1/√N) Σ_y e^{2πixy/N} |y⟩
```

Under the Jordan-Wigner (JW) mapping, fermionic occupation numbers live in the
**basis labels**, not the amplitudes. The transform that actually diagonalises a
translation-invariant hopping Hamiltonian is the **fermionic mode transform**

```
FFFT :  c†_r  ↦  Σ_k U_{kr} c†_k ,    U = discrete Fourier matrix
```

which is a *Gaussian / matchgate* circuit (products of Givens rotations), **not** the
Hadamard + controlled-phase circuit of the textbook QFT. This is stated explicitly in
the FFFT literature: one cannot use the QFT under JW because that encoding places the
qubit values in the basis rather than the amplitudes.

### 1.2 The measurement

`verify_ffft_vs_qft.py` applies both transforms to the *same* JW-encoded tight-binding
Hamiltonian and reports the off-diagonal Frobenius weight
‖M − diag(M)‖<sub>F</sub> / ‖M‖<sub>F</sub> (0 = transform *is* the eigenbasis, 1 = achieves nothing):

| System (PBC) | raw *H* | **FFFT** | **QFT** |
|---|---:|---:|---:|
| 2D 2×2 (4 modes / 4 qubits) | 1.0000 | **1.3e-15** | 0.9354 |
| 2D 2×3 (6 modes / 6 qubits) | 1.0000 | **2.3e-15** | 0.9718 |
| 2D 3×2 (6 modes / 6 qubits) | 1.0000 | **1.9e-15** | 0.9129 |
| 1D N=4 | 1.0000 | **8.0e-16** | 0.9014 |
| 1D N=6 | 1.0000 | **4.4e-15** | 0.8898 |

**The FFFT diagonalises free fermions to machine precision in both 1D and 2D.
The textbook QFT leaves 89–97% of the weight off-diagonal — it is not even an
approximate eigenbasis.**

### 1.3 Three consequences

1. **Fermionic 2D models require FFFT**, not QFT. The QFT is not a cheap stand-in.
2. **The 1D results must be reinterpreted.** The observed benefit of `QFT-Only-Before`
   on 1D TightBinding/TFIM was **not** basis diagonalisation — the QFT leaves ~90% of
   the 1D Hamiltonian off-diagonal. Whatever helped was a *landscape/optimiser* effect
   (a fixed entangling change of variables that improved conditioning or robustness).
   That is still a legitimate and publishable finding, but the mechanism claim must be
   corrected. This campaign should test the QFT and FFFT arms **separately** so the two
   mechanisms are never conflated.
3. **The gap is measurable a priori.** Off-diagonal weight can be computed classically
   for any candidate model *before* running VQE, giving a cheap predictor of whether a
   transform can possibly help. This is a novel diagnostic axis for the paper.

### 1.4 What the FFFT costs

- **Separability.** The 2D DFT factorises, `U_2D = F_x ⊗ F_y`, so the 2D FFFT decomposes
  into row-wise then column-wise 1D FFFTs. Verified in the script.
- **Gate count.** The FFFT on *m* modes uses ≈ (m/2)·log₂(m/2) single-qubit rotations and
  ≈ (m/2)·log₂(m) two-mode `F₂` gates — an O(m log m) circuit mirroring the classical FFT
  butterfly (Ferris 2014; Babbush et al. 2018). Recent work achieves O(log²N) depth
  ancilla-free in JW.
- **Fermionic swaps are mandatory in 2D.** JW on a 2D grid (snake ordering) makes
  vertical hops non-local, requiring **fermionic swap (fSWAP) networks** to move modes
  adjacent while carrying parity signs. Reported VQE error is measurably worse without
  them. Hagge (2020) shows that for 2D Hubbard, interleaving along **diagonals** rather
  than rows gives lower swap depth — adopt this.
- **Bogoliubov, not Fourier, for pairing.** Models with anomalous terms (`c†c†`) — p+ip,
  Kitaev chains/lattices — need a full **Bogoliubov transform**; the FFFT alone is
  insufficient. Track this as a separate transform variant.

### 1.5 Where does this leave spin models?

For a generic interacting spin model there is **no** exact mode transform: magnon
(Holstein–Primakoff) momentum modes are only exact for quadratic/free bosonic theories
(linear spin-wave theory). So:

- **QFT on spins is a heuristic basis change** — a fixed entangler with a specific phase
  structure. It may still help trainability. It should be *tested*, not *justified*.
- **Exception — exactly fermionisable spin models.** 1D TFIM/XY (JW → free fermions) and
  the **2D Kitaev honeycomb** model (Majorana fermionisation) *do* have an exact fermionic
  description, and hence a meaningful FFFT/Bogoliubov arm. The Kitaev honeycomb is
  therefore uniquely valuable: it is a 2D *spin* model with an exact free-fermion solution.

---

## 2. Family A — Fermionic models (FFFT territory)

These have a quadratic kinetic term diagonalised exactly by the FFFT; interactions are
what VQE must then learn. **Highest scientific value for this campaign.**

### A1. 2D Fermi-Hubbard (square) — ★ Priority 1

```
H = -t Σ_⟨ij⟩,σ (c†_iσ c_jσ + h.c.) + U Σ_i n_i↑ n_i↓ - μ Σ_i n_i
```

The canonical strongly-correlated fermion problem: Mott insulator, high-Tc
superconductivity, pseudogap. **The** target for 2D VQE credibility.

- **Parameters:** `U/t ∈ {0, 1, 2, 4, 8}` (0 = free limit, FFFT exact → sanity check;
  8 = strongly correlated), filling (half-filling and doped), boundary conditions.
- **Qubits:** 2 per site → 2×2 = **8q**, 2×3 = **12q**, 3×3 = **18q**, 4×4 = **32q**.
- **Transform:** **FFFT** on the kinetic term (exact at U=0); interaction is diagonal
  in *real* space — so the natural structure is the HVA alternating between the two
  bases, which is exactly what the FFFT arm should exploit.
- **Baselines:** Alvertis et al. (arXiv:2408.00836) classical benchmarks up to 16 sites
  / 32 qubits, per-site error < 1e-3; Cade et al. strategies; Jones/Mineh/Montanaro
  (arXiv:2411.13742) benchmarked **30 optimisers over 372 instances** with the HV ansatz
  — a direct methodological precedent for our optimizer arm.
- **Why now:** `U/t` gives a *continuous knob from "FFFT is exact" to "FFFT is useless"*.
  That is the cleanest possible experiment for the core hypothesis.

### A2. 2D tight-binding / free fermions — ★ Priority 0 (validation)

`U = 0` limit of A1. **Exactly solvable.** Purpose: prove the FFFT arm is implemented
correctly. VQE + FFFT must reach the exact energy with a *trivial* ansatz (Givens
rotations / Slater determinant). If it doesn't, the implementation is broken.
This is the campaign's unit test — do it first, always.

### A3. t–J model — Priority 3

Large-U limit of Hubbard with no double occupancy: `H = P(-t Σ c†c + J Σ (S·S − nn/4))P`.
Directly relevant to cuprates. Constrained Hilbert space complicates encoding
(no-double-occupancy projector) — a good stress test for constraint-aware ansätze.

### A4. Hubbard on honeycomb — Priority 3

Graphene / Dirac semimetal → Mott transition; possible spin-liquid window.
2-site basis per unit cell means the FFFT acquires a **sublattice (band) index** —
a genuinely new implementation wrinkle vs the square lattice.

### A5. Hubbard on triangular — Priority 4

Frustration **and** correlation. Organic superconductors (κ-(BEDT-TTF)₂X); candidate
spin liquid. Non-bipartite → **QMC sign problem** → few reliable classical baselines,
which cuts both ways (high value, hard to validate).

### A6. Extended Hubbard (t–U–V) — Priority 4

Adds `V Σ_⟨ij⟩ n_i n_j`. Charge-density-wave vs Mott competition. Cheap add-on once A1
exists (one extra diagonal term).

### A7. Haldane model — Priority 4

Chern insulator; complex next-nearest-neighbour hopping breaks time-reversal without net
flux. **Free fermions → FFFT exact**, but with a nontrivial band structure and a
topological invariant. Excellent for testing whether FFFT-VQE handles topological bands.

### A8. Hofstadter / Harper–Hofstadter — Priority 5

Fermions in a magnetic field; fractal (butterfly) spectrum. Magnetic unit cell enlarges
the FFFT block structure. Cold-atom relevance.

### A9. 2D p+ip superconductor / Kitaev lattice — Priority 4

```
H = Σ (-t c†_i c_j + Δ c_i c_j + h.c.) - μ Σ n_i
```

Topological superconductor, chiral Majorana edge modes, non-Abelian statistics.
**Needs Bogoliubov, not just FFFT** (pairing terms). Directly connected to the
`kitaev` model already in the 1D suite and to the MEDA/Majorana line of work.

### A10. Spinless t–V fermions — Priority 5

Minimal interacting fermion model, 1 qubit/site (half the cost of Hubbard).
Useful for pushing to larger *L* cheaply when Hubbard is too expensive.

---

## 3. Family B — Spin models

No exact mode transform (except B7). QFT here is a **heuristic**, and must be labelled
as such.

### B1. 2D Transverse-Field Ising (square) — ★ Priority 2

```
H = -J Σ_⟨ij⟩ Z_i Z_j - h Σ_i X_i
```

- **Critical point:** `(h/J)_c = 3.04497(18)` — precisely known from QMC/series.
  Unlike 1D TFIM, the 2D model is **not** exactly solvable (JW in 2D generates strings).
- **Parameters:** `h/J ∈ {1.0, 2.0, 3.044, 4.0, 5.0}` — ordered → critical → paramagnetic.
- **Qubits:** 1/site → 4×4 = **16q**, 5×4 = **20q**, 5×5 = **25q**.
- **Value:** the criticality knob directly tests whether QFT preprocessing survives a
  diverging correlation length. Prediction from the 1D work: it fails at criticality.
- **Transform:** QFT (heuristic). **No FFFT** — 2D JW strings kill free-fermionisation.

### B2. 2D Heisenberg (square) — ★ Priority 2

`H = J Σ_⟨ij⟩ S_i·S_j`. Néel-ordered parent state of the cuprates. **Bipartite → no QMC
sign problem → essentially exact classical baselines at any size.** That makes it the
best-calibrated 2D spin benchmark available.

### B3. J₁–J₂ Heisenberg (square) — ★ Priority 3 (high risk / high reward)

`H = J₁ Σ_⟨ij⟩ S·S + J₂ Σ_⟨⟨ij⟩⟩ S·S`. **The** hard frustrated benchmark.
- Néel for J₂/J₁ ≲ 0.4; **spin-liquid window ≈ 0.4–0.6** (gapless SL ≈ 0.48–0.54,
  VBS ≈ 0.54–0.6); collinear stripe above ~0.6.
- **Sign problem** → QMC fails → this is where quantum methods could matter, and where
  neural-network states are actively competing. ED baselines exist to N≈40 with symmetry.
- **Sweep:** `J₂/J₁ ∈ {0.0, 0.3, 0.45, 0.5, 0.55, 0.7}`.

### B4. Kagome Heisenberg — Priority 4

Quintessential quantum spin liquid; gapped-Z₂ vs gapless-U(1) still debated.
Prior VQE work: Bosse & Montanaro (PRB 105, 094409 (2022), 8–24 qubits);
Kattemölle & van Wezel (PRB 106, 214429 (2022), up to 20 sites). Direct comparison
targets exist — valuable but very hard; expect poor absolute accuracy.

### B5. Triangular Heisenberg — Priority 4

120° magnetic order; frustration without the kagome pathology. Good intermediate step.

### B6. XXZ / XY on square — Priority 3

`H = Σ (S^x S^x + S^y S^y + Δ S^z S^z)`. The `Δ` sweep is a cheap anisotropy knob and a
direct 2D analogue of the existing 1D XXZ arm — good for 1D→2D continuity.

### B7. Kitaev honeycomb — ★ Priority 3 (uniquely valuable)

`H = -Σ_{α=x,y,z} K_α Σ_{⟨ij⟩_α} σ^α_i σ^α_j`

**Exactly solvable** via Majorana fermionisation (Kitaev 2006): Z₂ spin liquid, gapless
and gapped phases, non-Abelian anyons in a magnetic field. The *only* 2D spin model with
an exact free-fermion description ⇒ **the only 2D spin model with a principled FFFT arm.**
A fermionic VQE formulation exists using N/2 qubits for N spins (arXiv:2204.05322).
This model is the natural bridge between Families A and B.

### B8. Kitaev–Heisenberg — Priority 5

Adds a Heisenberg term; models α-RuCl₃/iridates. Breaks exact solvability — good for
testing *how fast* the FFFT advantage degrades away from the solvable point.

### B9. Shastry–Sutherland — Priority 5

Exact **dimer-product ground state** (SrCu₂(BO₃)₂). A rare 2D model with a trivially
preparable exact state — an excellent ansatz-expressivity control.

### B10. TFIM on triangular — Priority 5

Frustrated Ising + transverse field; order-by-disorder. Cheap variant of B1.

### B11. Compass / 90° model — Priority 6

Directional bond-dependent couplings; orbital physics; related to Kitaev.

---

## 4. Family C — Lattice gauge theories

Tests constraint handling and topological structure — an "algorithmic" flavour that
broadens the paper beyond condensed matter.

### C1. 2D ℤ₂ lattice gauge theory — ★ Priority 3

Gauge fields on links + Gauss-law constraints; confinement/deconfinement transition.
Recent work shows shallow circuits can prepare ground states in some gauge settings.
Tests: **local constraint preservation**, gauge-invariant ansätze.
QFT/FFFT relevance: **low** (no useful momentum structure); include as a *contrast* arm —
a family where we predict transforms do **not** help.

### C2. Toric code — Priority 4

`H = -Σ_v A_v - Σ_p B_p`. Exactly solvable stabiliser model, topological order, anyons.
Ground state preparable by a known shallow circuit ⇒ perfect **ansatz control**, but
trivial as an energy problem. Use as a topological-structure test, not an accuracy test.

### C3. ℤ₂ LGT + matter — Priority 5

Adds dynamical fermions → Fradkin–Shenker phase diagram. Combines A- and C-family issues.

### C4. U(1) quantum link model — Priority 6

Truncated gauge field; HEP relevance; larger local Hilbert space.

---

## 5. Family D — Bosonic models

### D1. 2D Bose–Hubbard — Priority 4

`H = -J Σ_⟨ij⟩ (b†_i b_j + h.c.) + (U/2) Σ n_i(n_i−1) − μ Σ n_i`

Superfluid ↔ Mott insulator; the canonical cold-atom model. Requires **local Hilbert-space
truncation** (d_local = 3–4 → 2 qubits/site), so a 3×3 lattice ≈ 18q. Bosonic hopping is
diagonalised by an ordinary (non-fermionic) Fourier transform ⇒ **the QFT-style transform
is more defensible here than for spins**, with no JW string obstruction. Genuinely
interesting middle ground between Families A and B.

### D2. Hardcore bosons — Priority 5

d_local = 2 → maps to spin-1/2 XY. 1 qubit/site. Cheap.

---

## 6. Family E — Disordered and hybrid models

Falsification tests: do transforms help only in clean, translation-invariant settings?
**This is the sharpest test of the whole QFT/FFFT premise**, because Fourier transforms
are the eigenbasis *only* of translation-invariant problems. Disorder should destroy the
advantage — and confirming that is a real result.

- **E1. Random-field Ising 2D** — `h_i ∈ [−W, W]`. Priority 3.
- **E2. Anderson–Hubbard 2D** — on-site disorder + interaction; Mott vs Anderson. Priority 3.
- **E3. Clean+disordered patch** — 2D analogue of the existing `hybrid_clean_disordered`. Priority 4.
- **E4. Bond-disordered Heisenberg / spin glass (EA)** — random-bond frustration. Priority 5.
- **Sweep:** `W/t ∈ {0, 0.5, 1, 2, 4}`, ≥10 disorder realisations per point (disorder
  averaging dominates cost — budget accordingly).

---

## 7. Family F — Experimental-platform models

Models chosen because *hardware exists* — strengthens the "practical relevance" case.

- **F1. Rydberg atom arrays / PXP** — blockade constraint, ordered phases, quantum scars.
  Constrained Hilbert space. Directly realisable on neutral-atom hardware. Priority 4.
- **F2. Moiré Hubbard** — TMD moiré flat bands; triangular-lattice Hubbard with tunable
  U/t. Priority 6.
- **F3. Fermions in optical lattices** — same Hamiltonian as A1, but sets the
  experimentally motivated parameter ranges.

---

## 8. Master table

Priority: 0 = validation, 1 = core, 5–6 = optional. Transform: **F** = FFFT (+ fSWAP),
**B** = Bogoliubov, **Q** = QFT (heuristic only), **–** = no transform expected to help.

| # | Model | Lattice | Qubits (typical) | Key params | Pri | Transform | Classical baseline |
|---|---|---|---|---|---|---|---|
| A2 | Tight-binding | square | 4–20 | t | **0** | **F** (exact) | Exact (analytic) |
| A1 | **Fermi-Hubbard** | square | 8–32 | U/t, filling | **1** | **F** | Alvertis 2408.00836; DMRG |
| B1 | **TFIM 2D** | square | 16–25 | h/J (h_c=3.044) | **2** | Q (heuristic) | QMC / series |
| B2 | **Heisenberg 2D** | square | 16–25 | J | **2** | Q (heuristic) | QMC (sign-free) |
| B7 | **Kitaev honeycomb** | honeycomb | 8–18 | K_x,K_y,K_z | **3** | **F** (Majorana) | Exact (Kitaev) |
| B3 | J₁–J₂ | square | 16–20 | J₂/J₁ ∈ 0–0.7 | 3 | Q (heuristic) | ED N≤40; NQS |
| B6 | XXZ / XY | square | 16–20 | Δ | 3 | Q (heuristic) | QMC (Δ≥0) |
| C1 | ℤ₂ LGT | square | 12–20 | g, Gauss law | 3 | – (contrast) | ED |
| E1/E2 | Disordered Ising / Hubbard | square | 8–20 | W | 3 | – (falsification) | ED |
| A3 | t–J | square | 8–18 | J/t | 3 | F (constrained) | DMRG |
| A4 | Hubbard honeycomb | honeycomb | 8–24 | U/t | 3 | F (2-band) | QMC (bipartite) |
| B4 | Kagome Heisenberg | kagome | 12–24 | J | 4 | Q (heuristic) | PRB 105,094409; DMRG |
| B5 | Triangular Heisenberg | triangular | 12–21 | J | 4 | Q (heuristic) | DMRG |
| A9 | p+ip / Kitaev 2D | square | 8–16 | t, Δ, μ | 4 | **B** | Exact (BdG) |
| A7 | Haldane | honeycomb | 8–18 | t₁,t₂,φ,M | 4 | **F** (exact) | Exact |
| D1 | Bose-Hubbard 2D | square | 8–18 | U/J, d_local | 4 | **Q** (defensible) | QMC / DMRG |
| C2 | Toric code | square | 8–18 | — | 4 | – | Exact |
| A5 | Hubbard triangular | triangular | 12–24 | U/t | 4 | F | limited (sign problem) |
| A6 | Extended Hubbard | square | 8–18 | U/t, V/t | 4 | F | DMRG |
| F1 | Rydberg / PXP | square/tri | 12–24 | Ω, Δ, R_b | 4 | – | ED / DMRG |
| Others | A8, A10, B8–B11, C3, C4, D2, E4, F2 | — | — | — | 5–6 | mixed | varies |

---

## 9. Recommended minimal suite

Breadth is the enemy of depth. For a publication, the defensible core is **six** models:

1. **2D tight-binding** (A2) — validation; FFFT exact. *Non-negotiable.*
2. **2D Fermi-Hubbard** (A1) — the `U/t` sweep is the central experiment.
3. **2D TFIM** (B1) — criticality knob; QFT heuristic arm.
4. **2D Heisenberg** (B2) — best-calibrated spin baseline.
5. **Kitaev honeycomb** (B7) — the only 2D spin model with an exact FFFT arm.
6. **Disordered Hubbard** (E2) — falsification: destroy translation invariance, watch the
   advantage die.

Optional 7th: **ℤ₂ LGT** (C1) as a negative-control family, or **Bose-Hubbard** (D1) as the
one place a QFT-like transform is defensible without fermionic complications.

This set spans: exactly-solvable → strongly-correlated → critical → frustrated →
topological → disordered, and includes **both** a positive control (A2, where the
transform must help) and a negative control (E2, where it must not).

---

## 10. References

**FFFT / fermionic transforms**
- Verstraete, Cirac, Latorre, *Quantum circuits for strongly correlated quantum systems*, PRA **79**, 032316 (2009).
- Ferris, *Fourier transform for fermionic systems and the spectral tensor network*, PRL **113**, 010401 (2014).
- Babbush et al., *Low-depth quantum simulation of materials*, PRX **8**, 011044 (2018); arXiv:1706.00023.
- Jiang, Sung, Kechedzhi, Smelyanskiy, Boixo, *Quantum algorithms to simulate many-body physics of correlated fermions*, PRApplied **9**, 044036 (2018).
- Kivlichan et al., *Quantum simulation of electronic structure with linear depth and connectivity*, PRL **120**, 110501 (2018).
- Hagge, *Optimal fermionic swap networks for Hubbard models*, arXiv:2001.08324 (2020).

**2D Hubbard VQE**
- Wecker, Hastings, Troyer, *Progress towards practical quantum variational algorithms*, PRA **92**, 042303 (2015). (HVA)
- Cade, Mineh, Montanaro, Stanisic, *Strategies for solving the Fermi-Hubbard model on near-term quantum computers*, PRB **102**, 235122 (2020).
- Alvertis et al., *Classical benchmarks for VQE simulations of the Hubbard model*, arXiv:2408.00836.
- Jones, Mineh, Montanaro, *Benchmarking optimisers for the Fermi-Hubbard model using VQE*, arXiv:2411.13742.

**Frustrated magnetism / spin liquids**
- Bosse, Montanaro, *Probing ground-state properties of the kagome antiferromagnet with VQE*, PRB **105**, 094409 (2022); arXiv:2108.08086.
- Kattemölle, van Wezel, *VQE for the kagome antiferromagnet*, PRB **106**, 214429 (2022); arXiv:2108.02175.
- Kitaev, *Anyons in an exactly solved model and beyond*, Ann. Phys. **321**, 2 (2006).
- *Fermionic approach to variational quantum simulation of Kitaev spin models*, arXiv:2204.05322.

**2D TFIM**
- Blöte, Deng, *Cluster Monte Carlo simulation of the transverse Ising model*, PRE **66**, 066110 (2002). ((h/J)_c = 3.04497(18))

---

*Maintained as part of the `benchmark_2d` campaign. See [`PLAN.md`](PLAN.md) for the
roadmap and [`README.md`](README.md) for orientation.*
