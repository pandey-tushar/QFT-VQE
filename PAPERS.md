# Relevant Literature (2016–2026)

Curated papers from the past ten years relevant to this benchmark: QFT-augmented
VQE ansätze on 1D spin chains, with controls, physics baselines, and HPC-scale
classical simulation. Every entry below was verified against its arXiv abstract
page (and journal listing where given) on 2026-06-11; findings summaries are
grounded in the papers' abstracts.

## VQE foundations and ansätze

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

## QFT and its variants

- **Nam, Su & Maslov, "Approximate quantum Fourier transform with O(n log n) T gates", npj Quantum Inf. 6, 26 (2020).** [arXiv:1803.04933](https://arxiv.org/abs/1803.04933)
  - Reduced the T-count of the approximate QFT to O(n log n) using measurement and feedforward, sharpening the cost case for truncated/approximate QFTs — the AQFT(k_max) variants benchmarked here are the standard truncation this line of work analyzes.
- **Weimann et al., "Implementation of quantum and classical discrete fractional Fourier transforms", Nat. Commun. 7, 11027 (2016).** [arXiv:1508.00033](https://arxiv.org/abs/1508.00033)
  - Photonic-waveguide realization of the *discrete fractional* Fourier transform for classical and path-entangled biphoton states (transform order mapped to propagation length). Prior art that "fractional Fourier" on quantum platforms means the true matrix power — what this repo's `TrueFracQFT-*` methods implement, distinct from the gate-angle-interpolated `FracQFT-*` heuristic.

## Fermionic Fourier transforms and free-fermion circuits

- **Cervera-Lierta, "Exact Ising model simulation on a quantum computer", Quantum 2, 114 (2018).** [arXiv:1807.07112](https://arxiv.org/abs/1807.07112)
  - Built the exact diagonalization circuit for the 1D transverse-field Ising chain (Jordan-Wigner + fermionic Fourier transform + Bogoliubov rotation), run on IBM/Rigetti hardware. The free-fermion "exact ceiling" that motivates this repo's fermionic `FFT-*` methods as the physically correct comparator to qubit-QFT layers.
- **Kivlichan et al., "Quantum simulation of electronic structure with linear depth and connectivity", Phys. Rev. Lett. 120, 110501 (2018).** [arXiv:1711.04789](https://arxiv.org/abs/1711.04789)
  - Fermionic swap networks: any single-particle basis rotation (Slater determinant preparation) compiles to nearest-neighbor Givens rotations in linear depth. The construction behind `qft_vqe/transforms.py`'s DST-I Givens network.
- **Jiang et al., "Quantum algorithms to simulate many-body physics of correlated fermions", Phys. Rev. Applied 9, 044036 (2018).** [arXiv:1711.05395](https://arxiv.org/abs/1711.05395)
  - Practical compilations for preparing Slater determinants and fermionic Gaussian states (O(N²) gates, O(N) depth) on planar qubit arrays, including Fermi-Hubbard applications — the algorithmic toolbox for momentum-space state preparation used as a baseline here.
- **Arute et al. (Google AI Quantum), "Hartree-Fock on a superconducting qubit quantum computer", Science 369, 1084 (2020).** [arXiv:2004.04174](https://arxiv.org/abs/2004.04174)
  - Largest-scale experimental demonstration of the Givens-rotation basis-rotation circuits (up to 12 qubits), with N-representability error mitigation. Evidence that the basis-rotation primitive used by this repo's `FFT-*` methods is hardware-practical.
- **Velury & Wang, "Quasiparticle Variational Quantum Eigensolver" (preprint, 2025).** [arXiv:2511.16721](https://arxiv.org/abs/2511.16721)
  - Momentum-space VQE exploiting translational symmetry to target quasiparticle excitations; reconstructs the XXZ excitation spectrum in agreement with Bethe-ansatz results. The closest current work to "Fourier-transformed VQE" — it works in momentum space via symmetry, not by inserting qubit-QFT layers, which sharpens what this benchmark must show.

## Optimizers and trainability

- **McClean et al., "Barren plateaus in quantum neural network training landscapes", Nat. Commun. 9, 4812 (2018).** [arXiv:1803.11173](https://arxiv.org/abs/1803.11173)
  - Showed gradients of random parameterized circuits vanish exponentially in qubit count (2-design argument) — the trainability constraint that any added unitary layer (QFT included) must be weighed against.
- **Cerezo et al., "Cost function dependent barren plateaus in shallow parametrized quantum circuits", Nat. Commun. 12, 1791 (2021).** [arXiv:2001.00550](https://arxiv.org/abs/2001.00550)
  - Global cost functions plateau even at shallow depth, while local costs keep polynomially-vanishing gradients up to O(log n) depth — relevant to how energy objectives on larger chains (toward 20 qubits) remain trainable.
- **Bonet-Monroig et al., "Performance comparison of optimization methods on variational quantum algorithms", Phys. Rev. A 107, 032407 (2023).** [arXiv:2111.13454](https://arxiv.org/abs/2111.13454)
  - Systematic comparison of gradient-free optimizers (SLSQP, COBYLA, CMA-ES, SPSA) on VQA tasks: hyperparameter tuning changes the ranking, and tuned CMA-ES can match or beat SPSA. The rigor standard for the COBYLA/SPSA/L-BFGS-B comparisons in this repo (equal budgets, per-optimizer tuning caveats).
- **Stokes et al., "Quantum Natural Gradient", Quantum 4, 269 (2020).** [arXiv:1909.02108](https://arxiv.org/abs/1909.02108)
  - Natural-gradient optimization using the Fubini-Study metric (quantum geometric tensor) with an efficient block-diagonal approximation. The leading candidate when this project later "moves to new optimizers" beyond the known three.
