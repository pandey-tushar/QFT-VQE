# QFT-VQE — Experiment Ideas

*Last updated: May 17, 2026 — status notes added June 10, 2026*

> **Status (2026-06):** several items below are now IMPLEMENTED:
> Tier 1 #3 (PBC — `boundary: pbc` + `configs/pbc_vs_obc.yaml`),
> Tier 2 #4 (TFIM h-sweep — `configs/tfim_h_sweep.yaml`),
> "variational QFT" (trainable α — `FracQFT-Sandwich-train`),
> the fermionic transform + Hadamard/random-entangler controls
> (`FFT-*`, `Hadamard-*`, `RandomEntangler-*`), HVA baseline, and 14–16q
> support. See CHANGELOG.md. Note the framing corrections in REFERENCE.md
> (the qubit QFT is not the lattice momentum transform — predictions below
> that assume "H' diagonal in momentum basis" apply to the `FFT-*` methods,
> not the qubit-QFT methods).

Working list of follow-up experiments to extend the existing 1D-Hamiltonian benchmark sweep. Goal: a stronger paper that doesn't just report a Standard-vs-QFT comparison on 5 vanilla 1D models, but characterises *when* QFT wrapping helps and why.

---

## Tier 1 — Highest leverage (do first)

### 1. 2D lattice Hamiltonians
**Why:** The current sweep is all 1D chains. 2D is where translational structure becomes more interesting — the QFT exploits momentum-basis diagonality, and in 2D the momentum lattice itself is 2D. Also where most "interesting" condensed-matter physics lives.

**Models to add:**
| Model | Why |
|-------|-----|
| 2D Heisenberg square lattice | Direct extension of 1D Heisenberg; expected QFT-Sandwich gain on the columnar/Néel-ordered phase |
| 2D Transverse Ising (square) | Has a quantum critical point at h/J ≈ 3.04; test QFT-variants on critical vs paramagnetic vs ferromagnetic phases |
| 2D XY model (Kosterlitz-Thouless) | Topological transition — QFT may help in the algebraic-decay phase but not in the disordered phase |
| 2D Fermi-Hubbard (small) | Standard quantum-advantage benchmark; QFT-Sandwich on the tight-binding limit is the natural extension of your TightBinding 1D win |

**Practical sizes:** 3×3, 4×4, 5×5 (9, 16, 25 qubits) — 25 qubits requires `lightning.qubit` or similar simulator
**QFT structure in 2D:** Tensor product of two 1D QFTs (one per axis); or full 2D QFT — worth comparing

### 2. Mixtures / sums of vanilla Hamiltonians
**Why:** Real physics Hamiltonians are usually combinations. Test whether QFT helps when the model has multiple competing structures.

**Mixtures to test:**
- **Heisenberg + Transverse Field**: $H = J \sum S_i \cdot S_{i+1} + h \sum S_i^x$ — sweep h/J across the phase transition
- **XY + ZZ Ising**: $H = J_x (X_i X_{i+1} + Y_i Y_{i+1}) + J_z Z_i Z_{i+1}$ — the XXZ model, but extended with a tunable XY/Z ratio outside the standard isotropic regime
- **Heisenberg + DM (Dzyaloshinskii–Moriya)**: adds an antisymmetric exchange term; breaks SU(2) → relevant for skyrmions
- **TightBinding + on-site disorder**: $H = -t \sum (c^\dagger c + h.c.) + \sum V_i n_i$ with $V_i \in [-W, W]$ uniform random — Anderson localisation; QFT should fail when localisation dominates, win when it doesn't (clean prediction)
- **TightBinding + nearest-neighbour interaction**: adds $U \sum n_i n_{i+1}$ — extended Hubbard

For each mixture, sweep the mixing ratio (e.g., $J_z / J_{xy}$ for the XXZ extension) and report QFT-Sandwich's relative advantage vs Standard as a function of the ratio. The headline result is then "QFT wins when the Hamiltonian is closer to free-fermion (or otherwise diagonal in momentum) and loses when interactions dominate."

### 3. Periodic boundary conditions (PBC)
**Why:** Translational invariance is exact under PBC, broken under OBC. The current sweep uses (presumably) OBC. PBC should make QFT-Sandwich strictly better than under OBC, because the momentum quantum number is exactly conserved. This is a clean theoretical prediction worth verifying.

**Test:** rerun the existing 5-model 1D sweep with PBC vs OBC; report the gap as a function of system size. If the gap closes as $N$ grows under OBC (boundary effects diminish), that's a publishable finding.

---

## Tier 2 — Strong supporting experiments

### 4. Critical vs non-critical regimes for the same Hamiltonian
**Why:** Many of the current models have phase transitions. Does QFT help more at criticality (long-range correlations) or off-criticality?

**Plan:**
- For Transverse Ising 1D, sweep h/J ∈ {0.1, 0.5, 1.0 (critical), 1.5, 3.0 (current paramagnetic), 5.0}
- For XXZ, sweep $\Delta = J_z / J_{xy}$ across the gapless/gapped boundary (Δ = 1)
- Plot QFT-Sandwich relative error vs h/J or Δ

### 5. Higher-spin chains
**Why:** Spin-1 Heisenberg chains have Haldane gap (topological), spin-1/2 doesn't. Test whether QFT helps the topological phase differently.

**Plan:** Adapt the existing ansatze for spin-1 (need 2 qubits/site or qudit emulation) — start small (4 sites = 8 qubits)

### 6. Open boundary defect / impurity
**Why:** Tests robustness to translational symmetry breaking. Pure OBC is one extreme; an in-bulk impurity is a smoother breakdown.

**Plan:** TightBinding with one impurity site (modified on-site energy or hopping). Sweep impurity strength from 0 → strong → trivial site.

### 7. Generalised QFT variants
Beyond the four current methods (Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After), explore:
- **Partial QFT**: apply QFT to only some qubits (e.g., interior of the chain, not edges)
- **Inverse-only sandwich**: ansatz → QFT (without the QFT prefix)
- **Iterated**: $\text{QFT} \to \text{Ansatz} \to \text{QFT}^\dagger \to \text{Ansatz}$ (deeper, more parameters)
- **Adaptive QFT**: ansatz decides whether to apply QFT layer-by-layer based on gradient signal

### 8. Optimizer × method interaction at scale
The current finding "L-BFGS-B + EfficientSU2_linear wins on most configs" might be specific to small systems. Repeat at the 14-, 16-qubit scale with `lightning.qubit` — does the optimal combo change?

---

## Tier 3 — Theoretical / framing work

### 9. Symbolic analysis: when does QFT-Sandwich preserve the ground state structure?
For free-fermion Hamiltonians, the QFT-Sandwich exactly diagonalises the kinetic term. Derive a closed-form expression for the QFT-Sandwich VQE expressibility on TightBinding and prove the win is structural, not numerical. This is Theorem 1 / Figure 1 for the paper.

### 10. Connection to QFT in Shor's algorithm and quantum signal processing
The QFT is well-known for period-finding (Shor) and as a basis change in QSP. Frame QFT-Sandwich VQE as "rotating into the natural basis for translationally-invariant Hamiltonians" — gives the paper a theoretical narrative beyond pure benchmarking.

### 11. Resource-cost trade-off characterisation
Already plotted (speed/accuracy tradeoff), but quantify with a concrete metric: "QFT-Sandwich is X% more accurate per Y× slower on model M." Define a Pareto frontier and identify which method dominates which region.

---

## Tier 4 — Reach / future work

### 12. Hardware experiments
Run the QFT-Sandwich vs Standard comparison on a small (4–6 qubit) IBM or IonQ device. The QFT has well-characterised hardware cost — test whether the cost is worth the accuracy gain on a real device with noise. Likely worth a separate paper if pursued.

### 13. Time-dependent Hamiltonians / Trotterised dynamics
Extend from ground-state estimation to time evolution. Does QFT help with Trotterising translation-invariant Hamiltonians?

### 14. Non-Hermitian / open quantum system Hamiltonians
QFT structure for Lindbladians under translational invariance — much more speculative.

---

## Implementation Notes

### How to add a 2D Hamiltonian
1. Add to `qft_vqe/hamiltonians.py`: builder function returning PennyLane Hamiltonian + exact diagonalization for small sizes
2. Add to YAML config: new model name + parameter dict
3. Update `circuits.py` if the QFT structure needs to be 2D (tensor of 1D QFTs vs full 2D QFT)
4. Rerun benchmark suite — existing infrastructure handles it

### How to add a mixture
1. Add a new builder in `hamiltonians.py` like `mixed_heis_tfi(J=1.0, h=1.0, n_sites=N)` returning the combined PauliSum
2. Use a sweep config that varies the mixture parameter over e.g. 5 values
3. The runner already supports multiple seeds per config

### Scale ceiling
- `default.qubit` (current default): up to ~12 qubits comfortably, 14 qubits doable on this hardware
- `lightning.qubit`: up to ~20 qubits on 16 GB RAM
- For 2D 5×5 (25 qubits) need `lightning.kokkos` or a cluster

### Paper structure with these additions
Suggested narrative arc:
1. **§1 Introduction** — Why QFT for VQE? Free-fermion intuition.
2. **§2 Methods** — Current 4 methods + new variants (Tier 3 #7)
3. **§3 1D vanilla benchmark** — current results
4. **§4 2D benchmarks** — Tier 1 #1
5. **§5 Hamiltonian mixtures** — Tier 1 #2 (the *interpolation* angle is the strongest hook)
6. **§6 Phase-dependent QFT advantage** — Tier 2 #4
7. **§7 Theory** — Tier 3 #9
8. **§8 Discussion + future hardware** — Tier 4 #12

---

## Prioritisation matrix

| Tier | Idea | Effort | Impact | Do? |
|------|------|--------|--------|-----|
| 1 | 2D lattices | 1–2 weeks | High | ✅ Yes, first |
| 1 | Hamiltonian mixtures | 1 week | High | ✅ Yes, parallel |
| 1 | PBC vs OBC | 2–3 days | Medium-High | ✅ Yes, fast win |
| 2 | Critical regimes | 3–5 days | Medium | ✅ Yes if budget allows |
| 2 | Generalised QFT variants | 1 week | Medium | Maybe |
| 3 | Free-fermion theory | 1–2 weeks | Medium-High (paper hook) | ✅ Yes, parallel to experiments |
| 4 | Hardware run | 2–3 weeks | High (but separate paper) | Defer to paper II |

---

## What to write first
After running Tier 1 + Tier 2 #4, the paper structure naturally lays itself out: free-fermion theorem → 1D vanilla → 2D extension → mixtures interpolation → phase dependence → conclusion. The current pure 1D benchmark is a fine *first arXiv preprint* but the journal-quality paper needs at least the 2D + mixture pieces.
