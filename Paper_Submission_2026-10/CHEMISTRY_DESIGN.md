# Chemistry test of the start-state and ladder-direction rules (design fixed 2026-10-16, before any run)

**Why.** The Ising/Kitaev results suggest two rules: (A) the start that stops sooner is the one around which the
entangling ladder acts locally; (B) the converged answer favors the start aligned with the order of the ground state.
Molecules are the standard VQE application in chemistry, pharma and materials. A Hartree–Fock (HF) start, like
|0…0⟩, is a computational-basis state. The forward ladder of this study (CNOT(1,2) first) is non-local around such states,
whereas Qiskit's default reversed ladder (`reverse_linear`) is local around them (statement (iv): reversed = R·H·C·H·R).
So rule (A) predicts that, for an HF start, Qiskit's default ladder converges in fewer iterations than ours.

**Systems** (STO-3G, PennyLane `qchem` built-in Hartree–Fock, exact energies by diagonalization in the active space):
- linear H4 chain, 4 electrons in 4 orbitals (8 qubits), spacing R = 0.75, 1.0, 1.5, 2.0, 2.5 Å;
- linear H6 chain, 6 electrons in 6 orbitals (12 qubits), same spacings;
- H2O, active space 4 electrons in 4 orbitals (8 qubits), bond angle 104.5°, O–H length 0.96 Å × 1.0, 1.5, 2.0, 2.5;
- N2, active space 6 electrons in 6 orbitals (12 qubits), R = 1.1, 1.5, 2.0, 2.5 Å.
18 geometries. Stretched bonds are the strongly correlated regime (the chemistry analogue of the ordered phase).

**Circuits.** RealAmplitudes with L = 2 ladders (P = 3n angles), angles U(−0.1π, 0.1π), seeds 0–9 shared by all arms.
Starts: HF (X gates on the occupied spin orbitals), |0…0⟩, and the Hadamard start |+…+⟩. Ladders: forward (this study)
and reversed (Qiskit's default). 3 × 2 = 6 arms × 10 seeds × 18 geometries = 1,080 runs. The circuit does not conserve
particle number, so a penalty β(N̂ − N_e)² with β = 1 Ha is added to the qubit Hamiltonian; the reference energy E0 is the
lowest eigenvalue of the penalized Hamiltonian, checked to lie in the N_e-electron sector.

**Optimizer.** L-BFGS-B with exact gradients, run to the stationary stop (ftol 1e-15, gtol 1e-10, at most 5,000 iterations),
recording the error after 150 iterations on the way (same path, as in Stage 6C) and the final gradient norm.
State-vector simulation written for this test (real amplitudes, the ladder as a permutation of basis states), validated
against PennyLane `lightning.qubit` before the runs.

**Metrics and rules.** Error ΔE = E − E0 in mHa; chemical accuracy 1.6 mHa. Paired by seed.
- *Speed (rule A):* for each start and geometry, s_ladder = median iterations to the stationary stop with the forward
  ladder / with the reversed ladder. The reversed ladder is "faster" in a cell if s_ladder ≥ 2 and it stops sooner in at
  least 8 of 10 seed pairs. **Prediction A:** for the HF start the reversed ladder is faster in at least 12 of 18 geometries.
- *Answer:* per geometry, the arm with the lowest median final error, the fraction of seeds within chemical accuracy,
  and the success rule (≥ 8/10 seed wins and ≥ 2× lower median error) between the HF start and the others.
  **Prediction B (weaker, stated as a question):** at equilibrium the HF start reaches the lowest error; at stretched
  geometries the HF start may end at worse stationary points, as the misaligned start did in the ordered phase.
- *Hadamard start:* **Prediction C:** the Hadamard start is not favored for molecules (its reference mixes particle numbers
  and is far from the ground state), i.e. the transferable rule is the ladder–start alignment, not "start in |+⟩".
Anything decided after the runs will be labelled as such.

Runner: `analysis/chem_vqe.py` → `analysis/chem_results.csv`; analysis: `analysis/analyze_chem.py`.
