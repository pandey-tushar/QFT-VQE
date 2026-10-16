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

## Amendment 1 (2026-10-16, after the validation runs and two test runs on H6 at R = 1.0 Å, before the full set)
The validation showed that the CNOT ladders permute computational-basis states, so the "HF start" (X gates on the
occupied spin orbitals, as in common hardware-efficient VQE practice) is **not** the Hartree–Fock state at zero angles:
after two ladders the circuit outputs a different determinant, often with the wrong electron number (H6 at 1.0 Å: 10
electrons with the forward ladder, 4 with the reversed ladder; energies 1–24 Ha above E0 instead of E_HF − E0 = 100 mHa).
We therefore add a fourth start, **hf_comp** ("compensated HF"): the basis state C^{-L}|HF⟩, prepared with X gates, which the
L ladders map exactly onto |HF⟩, so the circuit at zero angles outputs the Hartree–Fock state. The pre-registered HF arm is
kept. 4 starts × 2 ladders × 10 seeds × 18 geometries = 1,440 runs. Prediction A is also evaluated for hf_comp (a cleaner
test, since both ladders then start exactly at HF); the result for the pre-registered HF arm is reported as planned.

## Post-run notes (2026-10-16, after the 1,440 runs; everything here was decided after seeing the data)
- Outcome of the registered rules: Prediction A failed (3/18 for the X-gate HF start; 9/18 for the compensated start).
  B and C hold near equilibrium. Numbers: `analysis/chem_analysis_output.txt`, `shared/generated/numbers_chem*.tex`.
- Near-equilibrium split: E_HF - E0 < 0.3 Ha (all near-equilibrium geometries <= 0.25 Ha, all stretched >= 0.32 Ha).
- Added analyses: gradient and Hessian at |HF> for both ladders, electron number of the X-gate start at zero angles,
  Brillouin check of the reference (`analysis/hf_stationarity.py`); mirror check of the ladder rule for |+>.
- Found: at 7 of the 9 stretched geometries PennyLane's built-in SCF had not converged (Brillouin couplings 0.07-0.26 Ha);
  no conclusion about the HF reference is drawn there.
