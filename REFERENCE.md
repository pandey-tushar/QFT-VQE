# QFT-Sandwich VQE — Research Reference

## What This Experiment Tests

We benchmark eleven circuit structures for the Variational Quantum Eigensolver (VQE):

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

## Empirical Findings: AQFT and Fractional QFT Are Better Than Textbook QFT

A targeted sweep (4q + 6q × 3 models × L-BFGS-B × EfficientSU2_linear × 5 seeds, 11 methods, 330 jobs) revealed that **depth-truncated and fractional QFT variants beat the textbook QFT on every Hamiltonian we tested.**

### Best method per Hamiltonian

| Model | Standard | Best variant | Mean err | vs Standard |
|---|---|---|---|---|
| HeisenbergXXX | 7.03% | **FracQFT-Only-After-a0.5** | **4.09%** | 42% better |
| TightBinding | 3.18% | **AQFT2-Only-After** | **2.41%** | 24% better |
| TransverseIsing_h3 | 0.34% | **FracQFT-Only-Before-a0.5** | **0.035%** | 10× better |

### Why this matters

1. **AQFT2 wins TightBinding** — confirms the free-fermion theory prediction. The momentum-space TightBinding Hamiltonian is diagonal: `H' = Σ_k ε_k n_k`. High-frequency controlled-phase rotations (small `R_k` angles) contribute essentially nothing to the ground-state structure, so dropping them via `k_max=2` reduces depth without sacrificing expressivity. The resulting circuit has the same physics but a smoother optimization landscape.

2. **Fractional QFT (α=0.5) wins TransverseIsing** by an order of magnitude — surprising and counter to the original theory, which said QFT shouldn't help in the paramagnetic phase at all. The explanation: a half-rotation toward the momentum basis still preserves enough of the X-basis structure that the paramagnetic ground state (≈ |+⟩^⊗n) is easy to express, but the partial rotation breaks degeneracies in the optimization landscape that trap full-QFT or no-QFT approaches.

3. **Fractional QFT (α=0.5) wins Heisenberg** by ~40% — the textbook QFT over-rotates for this interacting model. A half-fractional QFT is the right "amount" of basis preprocessing.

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

## Relevant Literature (2016–2026)

Curated papers from the past ten years relevant to this benchmark: QFT-augmented
VQE ansätze on 1D spin chains, with controls, physics baselines, HPC-scale
classical simulation, and the published per-model baselines this framework is
scored against.

### VQE foundations and ansätze

- **Kandala et al., "Hardware-efficient variational quantum eigensolver for small molecules and quantum magnets", Nature 549, 242 (2017).** [arXiv:1704.05018](https://arxiv.org/abs/1704.05018)
  - Introduced the hardware-efficient ansatz (layers of native single-qubit rotations + fixed entanglers) and used it to compute ground states up to BeH₂ on six superconducting qubits. The EfficientSU2/RealAmplitudes circuits benchmarked in this repo are this ansatz family.
- **Wiersema et al., "Exploring entanglement and optimization within the Hamiltonian Variational Ansatz", PRX Quantum 1, 020319 (2020).** [arXiv:2008.02941](https://arxiv.org/abs/2008.02941)
  - Showed the HVA has mild/absent barren plateaus and an almost trap-free landscape when overparameterized, with the required depth scaling polynomially in system size on models including the ones used here. Basis for this repo's `HVA` baseline ansatz and its small-angle initialization near a reference state.
- **Grimsley et al., "An adaptive variational algorithm for exact molecular simulations on a quantum computer", Nat. Commun. 10, 3007 (2019).** [arXiv:1812.11173](https://arxiv.org/abs/1812.11173)
  - ADAPT-VQE: grows the ansatz one operator at a time selected by gradient magnitude, reaching higher accuracy with shallower circuits than fixed ansätze. The main adaptive-ansatz alternative to the fixed circuits compared in this benchmark.
- **Tilly et al., "The Variational Quantum Eigensolver: a review of methods and best practices", Phys. Rep. 986, 1 (2022).** [arXiv:2111.05176](https://arxiv.org/abs/2111.05176)
  - Comprehensive VQE review (representations, measurement, optimizers, error mitigation); identifies measurement schemes, parallelization, vanishing gradients, and noise resilience as the bottlenecks to quantum advantage. The methodological reference for benchmark design choices made here.
- **Cerezo et al., "Variational quantum algorithms", Nat. Rev. Phys. 3, 625 (2021).** [arXiv:2012.09265](https://arxiv.org/abs/2012.09265)
  - The standard VQA survey: frames trainability, accuracy, and efficiency as the central open challenges for variational algorithms on NISQ hardware.
- **Sim, Johnson & Aspuru-Guzik, "Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms", Adv. Quantum Technol. 2, 1900070 (2019).** [arXiv:1905.10876](https://arxiv.org/abs/1905.10876)
  - Defined the expressibility/entangling-capability descriptors for ansatz circuits; found ring/all-to-all entangler connectivity outperforms purely linear arrangements. Relevant for interpreting linear- vs circular-entangler differences among this repo's ansätze.

### QFT and its variants

- **Nam, Su & Maslov, "Approximate quantum Fourier transform with O(n log n) T gates", npj Quantum Inf. 6, 26 (2020).** [arXiv:1803.04933](https://arxiv.org/abs/1803.04933)
  - Reduced the T-count of the approximate QFT to O(n log n) using measurement and feedforward, sharpening the cost case for truncated/approximate QFTs — the AQFT(k_max) variants benchmarked here are the standard truncation this line of work analyzes.
- **Weimann et al., "Implementation of quantum and classical discrete fractional Fourier transforms", Nat. Commun. 7, 11027 (2016).** [arXiv:1508.00033](https://arxiv.org/abs/1508.00033)
  - Photonic-waveguide realization of the *discrete fractional* Fourier transform for classical and path-entangled biphoton states (transform order mapped to propagation length). Prior art that "fractional Fourier" on quantum platforms means the true matrix power — what this repo's `TrueFracQFT-*` methods implement, distinct from the gate-angle-interpolated `FracQFT-*` heuristic.

### Fermionic Fourier transforms and free-fermion circuits

- **Cervera-Lierta, "Exact Ising model simulation on a quantum computer", Quantum 2, 114 (2018).** [arXiv:1807.07112](https://arxiv.org/abs/1807.07112)
  - Built the exact diagonalization circuit for the 1D transverse-field Ising chain (Jordan-Wigner + fermionic Fourier transform + Bogoliubov rotation), run on IBM/Rigetti hardware. The free-fermion "exact ceiling" that motivates this repo's fermionic `FFT-*` methods as the physically correct comparator to qubit-QFT layers.
- **Kivlichan et al., "Quantum simulation of electronic structure with linear depth and connectivity", Phys. Rev. Lett. 120, 110501 (2018).** [arXiv:1711.04789](https://arxiv.org/abs/1711.04789)
  - Fermionic swap networks: any single-particle basis rotation (Slater determinant preparation) compiles to nearest-neighbor Givens rotations in linear depth. The construction behind `qft_vqe/transforms.py`'s DST-I Givens network.
- **Jiang et al., "Quantum algorithms to simulate many-body physics of correlated fermions", Phys. Rev. Applied 9, 044036 (2018).** [arXiv:1711.05395](https://arxiv.org/abs/1711.05395)
  - Practical compilations for preparing Slater determinants and fermionic Gaussian states (O(N²) gates, O(N) depth) on planar qubit arrays, including Fermi-Hubbard applications — the algorithmic toolbox for momentum-space state preparation used as a baseline here.
- **Arute et al. (Google AI Quantum), "Hartree-Fock on a superconducting qubit quantum computer", Science 369, 1084 (2020).** [arXiv:2004.04174](https://arxiv.org/abs/2004.04174)
  - Largest-scale experimental demonstration of the Givens-rotation basis-rotation circuits (up to 12 qubits), with N-representability error mitigation. Evidence that the basis-rotation primitive used by this repo's `FFT-*` methods is hardware-practical.
- **Velury & Wang, "Quasiparticle Variational Quantum Eigensolver" (preprint, 2025).** [arXiv:2511.16721](https://arxiv.org/abs/2511.16721)
  - Momentum-space VQE exploiting translational symmetry to target quasiparticle excitations; reconstructs the XXZ excitation spectrum in agreement with Bethe-ansatz results. The closest current work to "Fourier-transformed VQE" — it works in momentum space via symmetry, not by inserting qubit-QFT layers, which sharpens what this benchmark must show. Doubles as the XXZ baseline (quasiparticle velocity against the Bethe ansatz).

### Optimizers and trainability

- **McClean et al., "Barren plateaus in quantum neural network training landscapes", Nat. Commun. 9, 4812 (2018).** [arXiv:1803.11173](https://arxiv.org/abs/1803.11173)
  - Showed gradients of random parameterized circuits vanish exponentially in qubit count (2-design argument) — the trainability constraint that any added unitary layer (QFT included) must be weighed against.
- **Cerezo et al., "Cost function dependent barren plateaus in shallow parametrized quantum circuits", Nat. Commun. 12, 1791 (2021).** [arXiv:2001.00550](https://arxiv.org/abs/2001.00550)
  - Global cost functions plateau even at shallow depth, while local costs keep polynomially-vanishing gradients up to O(log n) depth — relevant to how energy objectives on larger chains (toward 20 qubits) remain trainable.
- **Bonet-Monroig et al., "Performance comparison of optimization methods on variational quantum algorithms", Phys. Rev. A 107, 032407 (2023).** [arXiv:2111.13454](https://arxiv.org/abs/2111.13454)
  - Systematic comparison of gradient-free optimizers (SLSQP, COBYLA, CMA-ES, SPSA) on VQA tasks: hyperparameter tuning changes the ranking, and tuned CMA-ES can match or beat SPSA. The rigor standard for the COBYLA/SPSA/L-BFGS-B comparisons in this repo (equal budgets, per-optimizer tuning caveats).
- **Stokes et al., "Quantum Natural Gradient", Quantum 4, 269 (2020).** [arXiv:1909.02108](https://arxiv.org/abs/1909.02108)
  - Natural-gradient optimization using the Fubini-Study metric (quantum geometric tensor) with an efficient block-diagonal approximation. The leading candidate when this project later "moves to new optimizers" beyond the known three.

### Published per-model VQE baselines

Published results this framework is scored against, one per Hamiltonian,
matched metric-for-metric. A `proxy` tag means the tolerance was chosen on our
side because the paper's headline is qualitative — it is not a number the
authors quote. The XXZ reference (Velury & Wang's Quasiparticle VQE,
[arXiv:2511.16721](https://arxiv.org/abs/2511.16721)) is already listed under
*Fermionic Fourier transforms and free-fermion circuits* above.

- **Lin, Gharibyan & Su, "Utility-Scale Quantum State Preparation: Classical Training using Pauli Path Simulation", Quantum 10, 2014 (2026).** [arXiv:2510.02428](https://arxiv.org/abs/2510.02428)
  - Trains ground-state circuits classically, via Pauli-path simulation, for the quantum Ising model (1D and 2D) and the Kitaev honeycomb model at 100+ qubits, checking them against exact energies or DMRG; a 48-qubit honeycomb state then ran on Quantinuum's H2 at roughly 5% relative energy error without mitigation. The TFIM baseline here — its "exact ground-state recovery" headline is qualitative, hence the `proxy` 5e-3 relative-error tolerance.
- **Farreras & Cervera-Lierta, "Simulation of the 1d XY model on a quantum computer", SciPost Phys. Lect. Notes 95 (2025).** [arXiv:2410.21143](https://arxiv.org/abs/2410.21143)
  - Complete scheme for exact simulation of the 1D XY chain: an explicit diagonalization circuit with full-spectrum access, exact time evolution, and ground/excited energies at n = 4 and 8, observing the antiferromagnetic→paramagnetic transition along the way. Not a VQE at all — the XY companion to Cervera-Lierta's Ising circuit above, and the free-fermion "exact" bar the XY baseline is held to.
- **Gaberle & Jattana, "Slice-Wise Initial State Optimization to Improve Cost and Accuracy of the VQE on Lattice Models" (preprint, 2025).** [arXiv:2509.13034](https://arxiv.org/abs/2509.13034)
  - Builds the ansatz incrementally from its operator subsets, each subspace optimization initializing the next — the benefits of adaptive methods without the operator-selection overhead. Better fidelities and/or fewer function evaluations than fixed-layer VQE on 1D/2D Heisenberg and Hubbard models up to 20 qubits. The Heisenberg XXX baseline; it reports fidelity, which our energy-only CSVs cannot reproduce, so that comparison stays unscored.
- **Udalov, "Optimizing VQE Ansatz for Studying Tight-Binding Models with sd-Interaction and On-Site Coulomb Repulsion" (preprint, 2025).** [arXiv:2510.08864](https://arxiv.org/abs/2510.08864)
  - Compares cluster and generic ansätze for a lattice model with nearest-neighbor hopping, on-site Coulomb repulsion, and on-site sd-interaction, including cluster-ansatz modifications that cut the two-qubit gate count, across several classical optimizers with and without noise. The tight-binding baseline, with a caveat: the paper's model is an interacting extension, not the free chain run here, and its per-site tolerance is a `proxy` choice.
- **Alvertis et al., "Classical Benchmarks for Variational Quantum Eigensolver Simulations of the Hubbard Model", Quantum 9, 1748 (2025).** [arXiv:2408.00836](https://arxiv.org/abs/2408.00836)
  - Classical benchmarking of Hubbard-model VQE up to 32 qubits: even the most accurate ansätze hit a ground-state error plateau as the lattice grows, stronger correlations make it worse, and spatial inhomogeneity or off-site Coulomb terms barely move the needle. The Fermi-Hubbard baseline — a model this repo does not implement, so the comparison is left as a configurable extension.
- **Woloshyn, "Bose-Hubbard model with a single qubit" (preprint, 2024).** [arXiv:2406.09316](https://arxiv.org/abs/2406.09316)
  - Ground-state energy of the 1D Bose-Hubbard model from a single-qubit parametrized circuit, checked against a classical neural-network wavefunction and run on IBM hardware. The Bose-Hubbard baseline — likewise outside this repo's current Hamiltonian set.
- **Ciaramelletti et al., "Detecting quasi-degenerate ground states in topological models via variational quantum eigensolver", Phys. Rev. A 111, 022437 (2025).** [arXiv:2408.15179](https://arxiv.org/abs/2408.15179)
  - VQE on the open SSH and Kitaev chains, where symmetry-protected edge modes leave the finite-chain ground state quasi-degenerate and standard VQE simply fails to converge; constraining the variational evolution and tailoring the circuits restores convergence to the exact ground state in each phase. The SSH baseline (16 sites) — though it is also the only paper in this set that actually runs VQE on the Kitaev chain.
- **Xie et al., "Digital quantum simulation of the Su-Schrieffer-Heeger model using a parameterized quantum circuit" (preprint, 2025).** [arXiv:2504.07499](https://arxiv.org/abs/2504.07499)
  - Brick-wall evolution circuits with variationally optimized angles for the noninteracting SSH model: energy, entanglement entropy, and mutual information separate same-phase from cross-phase state preparation, and the topological transition shows up in the polarization — confirmed on an 18-site / 19-qubit Quantinuum trapped-ion device. Filed as the Kitaev baseline, but the 18 sites are this paper's SSH experiment; for Kitaev-chain VQE proper, see Ciaramelletti et al. above.

---

## What Your Results Should Show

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
| VQE | Variational Quantum Eigensolver |
| HVA | Hamiltonian Variational Ansatz — layers match Hamiltonian terms |
| EfficientSU2 | Hardware-efficient ansatz: alternating RY/RZ layers + CNOTs |
| RealAmplitudes | Ansatz with only RY rotations (real-valued amplitudes) |
| Barren plateau | Exponentially vanishing gradient variance in parameter landscape |
| rel\_error\_pct | `\|E_VQE - E_exact\| / \|E_exact\| × 100` |
