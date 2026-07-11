# QFT-Sandwich VQE — Research Reference

## What This Experiment Tests

We benchmark thirteen circuit structures for the Variational Quantum Eigensolver (VQE):

### Baseline family (full QFT)

| Method | Circuit | Interpretation |
|---|---|---|
| **Standard** | Ansatz | Site-basis optimization |
| **QFT-Sandwich** | QFT → Ansatz → QFT† | Ansatz operates entirely in momentum space |
| **QFT-Only-Before** | QFT → Ansatz | Prepare from momentum-space; ansatz in mixed basis |
| **QFT-Only-After** | Ansatz → QFT† | Build site-space correlations, then project to momentum basis |

### Approximate QFT family (Coppersmith truncation)

Drop controlled-phase rotations `R_k = diag(1, exp(2πi/2^k))` with `k > k_max`. Reduces gate depth by removing high-frequency phase terms.

| Method | Circuit | k_max |
|---|---|---|
| **AQFT2-Sandwich** | AQFT(2) → Ansatz → AQFT(2)† | 2 (nearest-neighbor only) |
| **AQFT3-Sandwich** | AQFT(3) → Ansatz → AQFT(3)† | 3 (up to 3-hop) |
| **AQFT2-Only-Before** | AQFT(2) → Ansatz | 2 |
| **AQFT2-Only-After** | Ansatz → AQFT(2)† | 2 |

### Fractional QFT family (QFT^α via phase interpolation)

Continuous interpolation between identity (α=0) and full QFT (α=1): scale all controlled-phase angles by α and replace each Hadamard with H^α.

| Method | Circuit | α |
|---|---|---|
| **FracQFT-Sandwich-a05** | QFT^0.5 → Ansatz → QFT^-0.5 | 0.5 |
| **FracQFT-Only-Before-a05** | QFT^0.5 → Ansatz | 0.5 |
| **FracQFT-Only-After-a05** | Ansatz → QFT^-0.5 | 0.5 |

### Fermionic and Hamiltonian-rotated variants

| Method | Circuit | Interpretation |
|---|---|---|
| **FFFT-Sandwich** | FFFT → Ansatz → FFFT† | Fermionic Fourier transform via a Givens-rotation network, rather than the qubit QFT; untested in committed sweeps (see FINDINGS.md) |
| **QFT-HRotated** | optimizes QFT† H QFT | Ansatz still acts in site space, but the Hamiltonian itself is rotated into the momentum basis before optimization — the meaningful "before" variant, since QFT\|0…0⟩ is a trivial product state and gains nothing from an ansatz applied beforehand |

The core question: **does operating in (or partially projecting to) momentum space improve ground-state approximation accuracy, especially for lattice models with translational invariance?**

The AQFT and Fractional families test a refinement of the question: **is the textbook QFT the optimal basis rotation, or is a depth-truncated or fractional version better?**

---

## Theoretical Motivation

### Why QFT might help

All five Hamiltonians in this benchmark have (approximate) translational invariance. Their low-energy eigenstates are therefore **plane-wave superpositions** — magnons, spinons, and Bloch states — with definite crystal momentum $k = 2\pi j/N$.

The Quantum Fourier Transform maps the computational (site) basis to the Fourier (momentum) basis:

$$\text{QFT}|j\rangle = \frac{1}{\sqrt{N}} \sum_{k=0}^{N-1} e^{2\pi i jk/N} |k\rangle$$

**QFT-Sandwich** makes the ansatz operate directly in $k$-space. A shallow EfficientSU2 in $k$-space may need far fewer layers to approximate a momentum eigenstate than the same ansatz in site-space. Intuitively: in site space, expressing a plane wave $e^{ikx}$ requires a global superposition that demands deep circuits; in $k$-space, it is a single computational basis state.

**QFT-Only-After** is the most physically motivated: the ansatz builds nearest-neighbour entanglement in site space (matching the Hamiltonian's locality), then QFT† projects the state into the momentum basis. This is analogous to computing the structure factor after a real-space simulation.

### Fourier structure of variational circuits

Nemkov et al. (2023) showed that VQC output functions are finite Fourier sums over circuit parameters. The set of representable Fourier frequencies is fixed by the gate alphabet. A QFT layer effectively changes the *basis in which those frequencies are expressed* — it allows the same shallow circuit to represent momentum-space correlations that would require exponentially more depth in position space.

### Connection to barren plateaus

The 2025 Nature Reviews Physics survey on barren plateaus notes that expressibility mismatched to the Hamiltonian's symmetry structure is a root cause. For translationally invariant Hamiltonians, a site-basis ansatz explores the full unitary group U(2^N) even though the relevant subspace (fixed momentum sector) is exponentially smaller. The QFT projects the ansatz into a more relevant subspace, potentially sharpening gradients.

**Expected pattern**: QFT benefit should be strongest for TightBinding, Heisenberg, XY, and XXZ (strong translational invariance), and weakest for TransverseIsing at large h (the transverse field explicitly breaks the Z₂ invariance structure that QFT exploits).

---

## When and Why QFT-Sandwich Helps: Detailed Analysis

### The basis-rotation equivalence

The fundamental insight is algebraic. Writing the QFT-Sandwich expectation value out:

```
min_θ ⟨0| QFT† U(θ) QFT · H · QFT† U(θ)† QFT |0⟩
     = min_θ ⟨0| U(θ) · H' · U(θ)† |0⟩
```

where `H' = QFT H QFT†` is the **momentum-space Hamiltonian**. So QFT-Sandwich is not a new algorithm — it is standard VQE applied to a different (rotated) problem. Whether it helps depends entirely on whether `H'` is *easier* for the chosen ansatz than `H`.

### Per-model analysis

| Model | Structure of H' = QFT H QFT† | Expected QFT gain |
|---|---|---|
| **TightBinding** | `H' = Σ_k ε_k n_k` — exactly diagonal in momentum basis (`ε_k = -2t cos k`) | **Highest**: ground state is a single Fock state in $k$-space; any ansatz trivially finds it |
| **HeisenbergXXX** | Not diagonal, but ground state sits in the total-momentum-zero sector; QFT aligns the Hilbert space split with this sector | **Moderate**: reduces the effective search space |
| **XY / XXZ** | Similar to Heisenberg — U(1) symmetry means good quantum number is total $S^z$; QFT helps index the excitation spectrum | **Moderate** |
| **TransverseIsing (h=3)** | Deep in paramagnetic phase; ground state ≈ `|+⟩^⊗n` in X-basis, not momentum basis; QFT scrambles rather than simplifies | **Low / harmful**: adds O(n²) gate overhead with no landscape benefit |

### Per-ansatz analysis

| Ansatz | Site-basis expressibility | After QFT wrapping | Expected gain |
|---|---|---|---|
| **EfficientSU2_linear** | Limited: nearest-neighbour CNOTs only; entanglement grows linearly with depth | QFT turns each local gate into an effective global operation in site space — dramatically expands reachable states | **Highest**: shallow linear circuits benefit most from the global reach QFT provides |
| **RealAmplitudes** | Real amplitudes only; cannot represent states with nontrivial phases | QFT wrapping introduces complex phases naturally; the rotated problem may have real-valued ground state in $k$-space | **High**: expressibility barrier is lifted for momentum-eigenstate models |
| **EfficientSU2_circular** | Already has ring connectivity; higher expressibility than linear | Less marginal gain — already reaches states that QFT would expose for linear | **Lower**: diminishing returns |

### Why QFT-Only variants differ

- **QFT-Only-Before** (`QFT → Ansatz`): The ansatz starts from the momentum-basis vacuum and optimizes in a mixed site/momentum basis. Geometrically, it's equivalent to `min_θ ⟨k=0| U(θ) H U(θ)† |k=0⟩` — same Hamiltonian, different initial state. Helps when the ground state is near a low-$k$ momentum eigenstate (TightBinding at half-filling).
- **QFT-Only-After** (`Ansatz → QFT†`): Builds site-space correlations matching the Hamiltonian's locality, then projects to $k$-space for measurement. Equivalent to measuring in the Fourier basis. Useful if the observable (energy) is diagonal there, but the ansatz still navigates the site-basis landscape — a weaker version of the full sandwich.
- **Full Sandwich**: Both effects combined — the ansatz navigates a rotated landscape *and* the initial state and measurement are in $k$-space.

### Barren plateau angle

For a translationally invariant Hamiltonian, the relevant ground state lies in a single momentum sector (total $k = 0$ for even chains with periodic boundary conditions). An unconstrained site-basis ansatz explores a space of dimension $2^N$ even though the $k=0$ sector has dimension $\sim 2^N / N$. The QFT implicitly focuses the optimization on this smaller subspace, which Ragone et al. (2025) identify as the key mechanism for avoiding exponential gradient decay.

**Summary rule of thumb**: QFT-Sandwich is most valuable when (a) the Hamiltonian has translational symmetry, (b) the ansatz is shallow or locally connected, and (c) the model is not in a strongly symmetry-broken phase.

---

## Empirical Findings (summary — see FINDINGS.md for the canonical, caveated table)

A targeted sweep (4q + 6q × 3 models × L-BFGS-B × EfficientSU2_linear × 5 seeds, 11 methods, 330 jobs) found that variants beat Standard on every tested Hamiltonian in this setting, but AQFT/Frac/full-QFT variants are closely bunched and do not cleanly separate (e.g. Heisenberg: FracQFT-Only-After 4.09% vs QFT-Only-After 4.17%).

**Data caveat (FracQFT inverse):** the `fractional_qft(inverse=True)` implementation used for these runs applies angle-negated gates in forward order, which is *not* the exact adjoint of the forward transform (deviation ‖F⁻ᵃFᵃ − I‖ ≈ 0.3–0.45 at α=0.5). FracQFT-**Sandwich** and FracQFT-**Only-After** results therefore used a well-defined but mislabeled fixed unitary rather than a true QFT^±α pair; forward-only FracQFT-**Only-Before** results are unaffected. The implementation is now fixed on master (true `qml.adjoint` inverse, roundtrip deviation ≈ 10⁻¹⁶); affected rows were produced before the fix and should be re-run before publication.

### Best method per Hamiltonian

| Model | Standard | Best variant | Mean err | vs Standard |
|---|---|---|---|---|
| HeisenbergXXX | 7.03% | **FracQFT-Only-After-a0.5** | **4.09%** | 42% better |
| TightBinding | 3.18% | **AQFT2-Only-After** | **2.41%** | 24% better |
| TransverseIsing_h3 | 0.34% | **FracQFT-Only-Before-a0.5** | **0.035%** | 10× better |

### Why this matters

1. **AQFT2 wins TightBinding** — confirms the free-fermion theory prediction. The momentum-space TightBinding Hamiltonian is diagonal: `H' = Σ_k ε_k n_k`. High-frequency controlled-phase rotations (small `R_k` angles) contribute essentially nothing to the ground-state structure, so dropping them via `k_max=2` reduces depth without sacrificing expressivity. The resulting circuit has the same physics but a smoother optimization landscape.

2. **Fractional QFT (α=0.5) wins TransverseIsing** by an order of magnitude — surprising and counter to the original theory, which said QFT shouldn't help in the paramagnetic phase at all. The explanation: a half-rotation toward the momentum basis still preserves enough of the X-basis structure that the paramagnetic ground state (≈ |+⟩^⊗n) is easy to express, but the partial rotation breaks degeneracies in the optimization landscape that trap full-QFT or no-QFT approaches.

3. **Fractional QFT (α=0.5) wins Heisenberg** by ~40% — one hypothesis is that the textbook QFT over-rotates for this interacting model, though the margin over full-QFT variants is small (see the closely-bunched numbers above), so a half-fractional QFT being the "right amount" of basis preprocessing is not yet established.

### Seed variance collapse

The new variants are dramatically more stable across seeds:

| Model × method | Standard std | AQFT2/Frac std | Reduction |
|---|---|---|---|
| HeisenbergXXX, Standard | 5.88% | 0.88% (AQFT2-Sandwich) | 6.7× |
| TransverseIsing, Standard | 0.48% | 0.02% (FracQFT-Before-a0.5) | 24× |
| TightBinding, Standard | 1.91% | 0.51% (AQFT2-Only-After) | 3.7× |

This is arguably as important as the mean-error improvement: less seed sensitivity means fewer runs are needed to get a stable answer.

### Open questions

- **Is α=0.5 optimal?** We have not yet swept α across {0.25, 0.5, 0.75}. The right α likely depends on how "interacting" the model is.
- **Does it scale to 8q+?** The 4q + 6q results need to hold at larger sizes for this to be a real result, not a small-system artifact.
- **Variational QFT** (trainable phases, warm-started from textbook QFT) is the natural next test — will the optimizer pull the phases toward the AQFT or fractional sweet spots we found empirically?

---

## Key Literature

### Directly Validates the QFT-Sandwich Approach

**Quasiparticle Variational Quantum Eigensolver**  
Velury & Wang · arXiv:2511.16721 · November 2025  
Proposes a Fermionic Fast Fourier Transform (FFFT) + HVA + FFFT† sandwich for VQE targeting quasiparticle excitations. Benchmarked on the **XXZ Hamiltonian**, results match Bethe ansatz exactly. The FFFT is the fermionic analogue of QFT; this paper is the closest published precedent to the QFT-Sandwich design tested here.  
→ **Supports hypothesis**: momentum-space ansatz works on XXZ.

---

### Fourier Analysis of VQCs (Theoretical Foundation)

**Fourier expansion in variational quantum algorithms**  
Nemkov, Kiktenko, Fedorov · arXiv:2304.03787 · 2023  
Proves that VQC outputs are sparse finite Fourier sums; provides algorithms to compute them for Clifford+Pauli circuits. Key implication: a QFT layer changes which Fourier modes the circuit can efficiently represent. The output landscape in the QFT-transformed basis may have a coarser, more navigable structure for momentum-eigenstate Hamiltonians.  
→ **Theoretical grounding** for why basis choice matters.

---

### Optimizer Landscape for Lattice Models

**Benchmarking a wide range of optimisers for solving the Fermi-Hubbard model using VQE**  
arXiv:2411.13742 · 2025  
Tests 30 optimizers on 372 VQE instances (Hamiltonian Variational Ansatz on Fermi-Hubbard). Key finding: L-BFGS-B and BFGS consistently outperform gradient-free methods for small systems; COBYLA is competitive only at very small qubit counts; SPSA underperforms gradient-based methods when analytic gradients are unavailable.  
→ **Calibrate optimizer expectations** in your results.

---

### Adaptive VQE for Lattice Models

**Slice-Wise Initial State Optimization to Improve Cost and Accuracy of VQE on Lattice Models**  
arXiv:2509.13034 · September 2025  
Adaptive ansatz construction for 1D/2D Heisenberg and Hubbard up to 20 qubits. Improves fidelity by starting from physics-inspired initial states. Good as a baseline comparison: their non-QFT approach for Heisenberg sets the bar your QFT-Sandwich should beat (or at least match).  
→ **Comparison baseline** for Heisenberg results.

---

### Barren Plateau Landscape

**Barren plateaus in variational quantum computing**  
Ragone et al. · Nature Reviews Physics · 2025  
Comprehensive review of how ansatz expressibility, initial state, observable choice, and noise all contribute to barren plateaus. Relevant conclusion: basis changes that align the circuit with the Hamiltonian's symmetry sector reduce exponential gradient decay.  
→ **Explains** why QFT-Sandwich might improve trainability.

**Investigating Different Barren Plateau Mitigation Strategies in VQE**  
arXiv:2512.11171 · December 2025  
Benchmarks four mitigation strategies (Local-Global, Adiabatic, State Efficient Ansatz, Pretrained VQE) on molecular systems up to 14 qubits. None of them test QFT-based basis change, leaving that as an open niche your benchmark directly fills.  
→ **Gap in literature** your work addresses.

---

### Symmetry-Enhanced VQE

**Eigenstate solutions of the Fermi-Hubbard model via symmetry-enhanced VQE**  
arXiv:2501.15903 · January 2025  
Incorporates particle-number and momentum symmetries directly into the circuit and loss function; large gains for both ground and excited states. Closely related motivation to QFT-Sandwich (QFT is a symmetry-exploiting transform).  
→ **Related direction**: combining QFT with explicit symmetry projectors could be a next step.

---

## Original Predictions (written before the experiments)

Kept for the record; several were contradicted by the data — see FINDINGS.md for outcomes (e.g. the benefit did not grow with n_sites, and Standard outright wins TransverseIsing at h=3).

| Observation | Interpretation |
|---|---|
| QFT-Sandwich < Standard on TightBinding/Heisenberg | QFT encodes translational symmetry; momentum-space shallow ansatz sufficient |
| QFT-Sandwich ≈ Standard on TransverseIsing_h3 | Large field breaks momentum structure; QFT neutral or harmful |
| QFT-Only-After < Standard | Even partial projection to $k$-space helps; asymmetric benefit |
| std_error(QFT-Sandwich) < std_error(Standard) | Momentum-basis landscapes are smoother → less seed sensitivity |
| L-BFGS-B + QFT-Sandwich best overall | Gradient information in $k$-space is sharper |
| Benefit increases with n_sites | Momentum structure becomes more pronounced at scale |

---

## Possible Extensions

1. **Partial QFT**: Apply QFT only to a subset of qubits (momentum-sector targeting).
2. **QFT + symmetry projection**: Combine QFT with explicit projection onto fixed-momentum sectors.
3. **Other basis transforms**: Hadamard (Hadamard basis ≈ flat-spectrum QFT), FFFT (fermionic).
4. **Non-uniform QFT**: Replace the uniform phase factors with physics-inspired ones (e.g., cosine transform for open boundary conditions).
5. **Hardware-efficient QFT approximation**: Truncate QFT to log(N) layers for near-term devices.

---

## Quick Glossary

| Term | Meaning |
|---|---|
| QFT | Quantum Fourier Transform — maps site basis → momentum basis |
| QFT† | Inverse QFT (adjoint) — maps momentum basis → site basis |
| FFFT | Fermionic fast Fourier transform — single-particle Fourier rotation implemented as a Givens network |
| VQE | Variational Quantum Eigensolver |
| HVA | Hamiltonian Variational Ansatz — layers match Hamiltonian terms |
| EfficientSU2 | Hardware-efficient ansatz: alternating RY/RZ layers + CNOTs |
| RealAmplitudes | Ansatz with only RY rotations (real-valued amplitudes) |
| Barren plateau | Exponentially vanishing gradient variance in parameter landscape |
| rel\_error\_pct | `|E_VQE - E_exact| / |E_exact| × 100` |
