# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — 2026-06-11

Scope set by collaborator decisions (Tushar, 2026-06-11) on the four open
benchmark questions: fix FracQFT; add controls + HVA + fermionic FT (+ true
fractional QFT); results tracking unchanged; size ceiling raised to 20 qubits.
Known optimizers only (COBYLA/SPSA/L-BFGS-B); trainable-α, periodic boundary
conditions, and TFIM h-sweeps remain out of scope for this branch.

### Fixed

- **`fractional_qft(inverse=True)` is now the exact circuit adjoint**
  (`qft_vqe/circuits.py`). The previous implementation negated the
  controlled-phase angles but kept the *forward* gate order; since H^α and the
  controlled phases on the same wire do not commute, this was not the inverse:
  numerically ‖F_inv·F − I‖_max ≈ 0.33–0.45 for α = 0.5, n = 2–4 (now ≤ 1e-15).
  The forward gate sequence is unchanged (legacy `FracQFT-Only-Before-a05` data
  remains valid); all pre-fix `FracQFT-Sandwich-a05` / `FracQFT-Only-After-a05`
  results are marked deprecated in README pending rerun.
- **`_h_alpha_matrix` is exactly unitary** via the closed form
  H^α = P₊ + e^{iπα} P₋ (H is Hermitian and unitary), replacing the
  eig + SVD-reprojection construction.

### Added

- **Control methods** (`Hadamard-Before`, `Hadamard-Sandwich`,
  `RandomEntangler-Before`, `RandomEntangler-Sandwich`): QFT|0…0⟩ = |+⟩^⊗n
  exactly, so Hadamard-Before must tie QFT-Only-Before per seed — the in-data
  falsification of the initialization-vs-Fourier-structure question.
- **HVA ansatz** (`qft_vqe/ansatze.py`): per-model Hamiltonian Variational
  Ansatz with physical reference states (singlet product / |+⟩^n / half-filled
  CDW) and small-angle initialization (Wiersema et al., PRX Quantum 1, 020319).
- **HEA ansatz** (`qft_vqe/ansatze.py`): hardware-efficient ansatz ported from
  the standalone `qft_vqe_hpc.py` — EfficientSU2-style RY/RZ + linear-CNOT
  layers but *no* final rotation layer (2·n·reps parameters). Statevector-
  validated against the hpc reference implementation for random parameters.
- **Fermionic Fourier transform methods** (`qft_vqe/transforms.py`;
  `FFT-Sandwich`, `FFT-Only-Before`, `FFT-Only-After`): DST-I single-particle
  rotation compiled to a nearest-neighbour Givens network under Jordan-Wigner;
  validated to prepare the exact TightBinding ground state (E = −√5 at n = 4).
- **True fractional QFT methods** (`TrueFracQFT-*-a05`): principal matrix power
  QFT^α via complex Schur decomposition, ≤ 12 qubits (raises above).
- **Sparse exact ground-state energies** (`qft_vqe/hamiltonians.py`):
  `term_list_to_sparse` + `eigsh` dispatch above 12 qubits; validated against
  dense diagonalization at n = 10–12 and the analytic TightBinding energy at
  n = 18. Raises the practical size ceiling to 20 qubits.
- **HPC scripts**: `run.sh` (192-core single-node SLURM campaign runner with
  env-var knobs and per-experiment results isolation under
  `results/$EXP_NAME/`), `run_gpu.sh` (A100 / lightning.gpu path for 18–20
  qubits), `environment.yml` (conda env `qft-vqe`).
- **`configs/controls.yaml`**: the 21-method controls + HVA + FFT +
  TrueFracQFT causal-attribution sweep.
- **`PAPERS.md`**: source-verified literature collection (2016–2026); every
  entry checked against its arXiv/journal listing.
- **`PAPERS.md` — published per-model VQE baselines**: the eight reference
  papers scored by `Oussama Benchmarking/` integrated as a new section
  (re-verified against the arXiv API on 2026-06-11; summaries grounded in the
  abstracts). The module's ninth reference (XXZ, arXiv:2511.16721) was already
  listed. Two source-mapping caveats noted inline: the module's Kitaev row
  cites arXiv:2504.07499, which is an SSH-model experiment (the Kitaev-chain
  VQE in the set is arXiv:2408.15179), and the XY (exact circuit) and TFIM
  (classically trained Pauli-path) references are not strictly quantum-VQE
  papers. `Oussama Benchmarking/` itself left untouched.

### Changed

- `build_qnode` and `apply_ansatz`/`count_params` accept an optional `model`
  argument (required only by HVA). `runner.py` threads the model through and
  uses small-angle initialization for HVA.
- README: methods/ansatz lists updated; |+⟩^n-initialization caveat added to
  the 53% headline claim; deprecation notice on the affected FracQFT tables;
  new HPC + 20-qubit section.
- `plotting.py` style maps (`METHOD_COLORS`/`METHOD_MARKERS`/method ordering)
  extended to the 10 new methods so existing plot types render new campaign
  data without KeyError.
