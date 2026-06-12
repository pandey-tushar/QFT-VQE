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
- **Failure rows can no longer crash a campaign** (`qft_vqe/runner.py`): both
  failure paths called `count_params` while building the FAIL row, so an
  ansatz/model error (e.g. HVA with an unregistered model) re-raised inside
  the exception handler and killed the whole run mid-campaign. Now wrapped;
  such rows record `n_params = -1` with the original error message.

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
- **KitaevChain Hamiltonian** (`qft_vqe/hamiltonians.py`): 1D p-wave chain
  after Jordan-Wigner, open boundaries — −(t+Δ)/2 XX − (t−Δ)/2 YY + (μ/2) Z.
  The chemical-potential coefficient is μ/2, *not* μ: verified matrix-identical
  (atol 1e−12) to an independent fermionic ED of
  H = Σ[−t(c†c+h.c.) + Δ(cc+h.c.)] − μΣ(n−1/2), so the topological transition
  sits at the literature |μ| = 2t (a −μ Z coefficient would silently rescale it
  to |μ| = t). Validated: sparse path ≡ dense path; Δ=μ=0 matches the analytic
  open-chain tight-binding energy; t=Δ shows the Majorana parity doublet
  (E₁−E₀ ≈ 1.5e−3 at n=10, μ=t vs bulk gap E₂−E₀ ≈ 1.1).
- **Per-model parameter sweeps** (`qft_vqe/runner.py`, `sweeps:` config block):
  one swept parameter per model, expanded at job-build time. Swept runs gain a
  `__mu0.5`-style run_key tag (legacy keys unchanged — existing raw CSVs remain
  resumable) and `sweep_param`/`sweep_value` columns in raw + summary CSVs;
  aggregation groups per sweep value (`dropna=False` keeps non-swept models).
  Pre-sweep raw CSVs still aggregate. `standard_only.yaml` ships the two
  physics-meaningful scans (KitaevChain μ across μ_c = 2t, 13 values;
  XXZModel Jz across the Heisenberg point, 9 values — XXZ at Jz = 1 is
  term-identical to HeisenbergXXX, an in-data anchor), growing it to 1,560
  runs; `test.yaml` carries a ready-to-uncomment HPC-scale μ-sweep with the
  job-count consequence stated inline. Scale-factor parameters (TightBinding
  t, Heisenberg/XY J) are deliberately not swept, and no TFIM h-sweep is
  configured — that remains out of scope per the 2026-06-11 decisions.
- **Sweep figures** (`qft_vqe/plotting.py`, `plot_sweep` → `13_sweep_*.png`):
  mean ± std error vs swept parameter, one figure per (model, param), one
  panel per chain size; lines = methods, or ansatze when only one method ran
  (the standard_only case). Known transitions marked (μ_c = 2t, Heisenberg
  point — positions assume canonical t = 1 / Jxy = 1; override via the
  `transitions` arg). `save_all_plots` now splits swept from fixed rows, so
  the pre-existing plots no longer average over sweep values and the
  convergence plot (which reconstructs untagged run keys) never sees swept
  rows; pre-sweep CSVs are unaffected.
- **HVA support for KitaevChain** (`qft_vqe/ansatze.py`): layer groups
  (`xx_all`, `yy_all`, `z_all`) — XX and YY get separate parameters because
  their Hamiltonian weights differ (−(t+Δ)/2 vs −(t−Δ)/2), and no even/odd
  brickwork is needed since all XX bonds mutually commute (likewise YY, Z), so
  each group is an exact exponential. Reference state |1…1⟩ (exact μ → +∞
  ground state). Validated: θ = 0 reproduces ⟨1…1|H|1…1⟩ = −nμ/2 exactly and
  sits 0.2% from E_exact at μ = 20; end-to-end runner trial converges in the
  topological phase.
- **KitaevChain in the standard configs** (μ = 1.0, t = Δ = 1, topological
  phase): added to `models:` in `test.yaml`, `controls.yaml`,
  `full_benchmark.yaml`, `standard_only.yaml`, `quick_test_lightning.yaml`,
  and to `hamiltonian_params:` everywhere (one-line opt-in for the curated
  subsets `aqft_quick`/`medium_benchmark`/`quick_test`). Job-count comments
  updated; two stale ones corrected along the way (`full_benchmark` said
  5 sizes/4500 runs with 4 sizes configured → 4320; `standard_only` said ~60
  runs → 360, now 1,560 with the phase scans; `aqft_quick` said 6 methods/180
  runs with 11 methods configured → 330). `controls.yaml` header notes FFT-* is a control only for
  KitaevChain (DST-I diagonalizes hopping, not p-wave pairing).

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
