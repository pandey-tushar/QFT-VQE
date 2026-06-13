# Changelog

All notable changes to this project are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased] — 2026-06-13

NISQ / shot-noise track: a forward-gradient optimizer (QUIVER) and finite-shot
support, plus the SPSA best-iterate correction.

### Added

- **QUIVER optimizer** (`src/optimizers.py`): forward-gradient + Adam with an
  adaptive number of random directions V (Coyle et al., arXiv:2606.09734).
  Estimates the gradient from V central finite-difference directional
  derivatives and re-derives V after a warmup from the running gradient
  magnitude. Gradient-free (no parameter-shift), so it runs under finite shots
  where adjoint differentiation is unavailable. The paper's companion lever —
  adaptive shots-per-direction M — is intentionally omitted (evaluation is exact
  or at a fixed/swept shot count), so no noise-variance estimate is tracked.
  Unlike SPSA/L_BFGS_B, QUIVER is **not** capped at 150 iterations: it is
  Adam-based and keeps converging, so it honors the configured `max_iter` in
  full (capping silently under-trains it).
- **Finite-shot (NISQ) optimization** (`src/circuits.py`, `src/runner.py`):
  `shots: N` runs every evaluation at N samples via `qml.set_shots` (the
  device-level `shots=` is deprecated in PennyLane 0.45); `device_seed` makes
  the shot noise reproducible per run. `shots_sweep: [..]` makes shots a swept
  dimension (one job group per value, `__shots<N>` run-key tag + a `shots` CSV
  column), mirroring Hamiltonian `sweeps:`. The optimizer sees noisy energies
  but the final parameters are re-scored exactly, so the recorded error is
  optimization quality, not residual shot noise. `L_BFGS_B` drops its adjoint
  gradient under shots and finite-differences the noisy circuit (collapses — the
  intended NISQ control).
- **Shot-aware plotting** (`src/plotting.py`): `python -m src.plotting` facets a
  shots sweep per shot count (`shots<N>/` subdirectories, so no plot silently
  averages across shot counts) and adds an error-vs-shots view
  (`14_shots_<model>.png`). Convergence-curve lookup now reconstructs the
  `__shots<N>` run-key tag so shot-swept curves are found.

### Changed

- **SPSA reports the best iterate, seeded per run** (`src/optimizers.py`):
  constant-gain SPSA random-walks rather than settling, so `final_energy` /
  `final_params` now report the best iterate visited (not the last), and the
  perturbation seed is per-run (was a fixed global `_SPSA_SEED = 42`). Archived
  pre-correction SPSA runs are no longer bit-comparable.

### Fixed

- **Raw-CSV column shift on hard worker-process death** (`src/runner.py`): the
  process-pool fallback row (built when a worker dies so `future.result()`
  raises) omitted the `shots` key, shifting every later column left in the
  appended header-less line — silently relabelling the crashed run as a success.
  `_append_raw_row` now pins the column set with `columns=_RAW_COLUMNS`, so a
  missing key writes an explicit NaN in the right column.

## [Unreleased] — 2026-06-12

Scaling upgrades for the ≥14-qubit campaigns, selected from the audit of the
`results/test` campaign. SPSA is intentionally unchanged (constant gains,
150-iteration cap, last-iterate reporting) — its archived runs stay directly
comparable.

### Added

- **Adjoint-gradient L-BFGS-B** (`src/circuits.py`, `src/optimizers.py`,
  `src/runner.py`): `build_qnode(..., diff_method="adjoint")` switches the
  QNode to the autograd interface so `L_BFGS_B` consumes lightning's exact
  adjoint gradient — full parameter gradient for a few statevector passes,
  independent of parameter count (previously scipy finite-differenced it at
  n_params + 1 evaluations per gradient). The runner enables this
  automatically for `L_BFGS_B` rows; COBYLA/SPSA keep the plain
  numpy-interface QNode and reproduce archived results bit-for-bit. Gradients
  validated against central finite differences across all 4 ansätze × 6
  method families at 4q (max deviation ~1e-9, including QubitUnitary-based
  TrueFracQFT and the FFT Givens network).
- **`vqe.reps_scaling` config block** (`src/runner.py`): optional map
  ansatz → factor with reps = ceil(factor · n_sites); unlisted ansätze keep
  the fixed `vqe.reps`. Motivation: fixed shallow depth cannot represent long
  chains, and HVA's parameter count does not grow with n at all. Enable only
  on a fresh data dir — resuming an existing campaign would mix depths
  within one CSV. `build_job_list` validates the block before any jobs run:
  unknown ansatz keys (typos would otherwise be silently ignored) and
  non-positive/non-numeric factors raise ValueError; valid-but-unused keys
  are allowed, matching the shared-config style of the sweeps block.

### Fixed

- **COBYLA MAXFUN warning spam silenced** (`src/optimizers.py`): scipy >= 1.16
  COBYLA (PRIMA) requires maxfun >= n_params + 2 and silently bumps smaller
  budgets, emitting a UserWarning per run — at 16-20q with reps scaling
  (324-440 params > max_iter 300) this flooded SLURM logs. The bumped value
  is now passed explicitly: bit-identical results (verified d = 0.0 against
  scipy's internal bump), no warning.
- **Runner status tag** prints `[OK]` instead of the padded `[OK  ]`.
- **`configs/test1.yaml` / `configs/test2.yaml`** (2-10q / 12-20q, same grid
  otherwise) gain `L_BFGS_B` — 15,120 jobs each, 5,040 per optimizer — and
  `max_iter` raised to 1500 / 4500 (~10x the largest parameter count, so
  COBYLA can actually optimize past its initial simplex at the top sizes;
  it still stops early wherever it converges, and SPSA/L_BFGS_B are
  unaffected by their 150-iteration caps).

### Fixed (plotting)

- **`02_win_rate_heatmap` / `05_improvement_scatter` panel grids**
  (`src/plotting.py`): both sized their subplot row from the 20-method
  `QFT_METHODS` registry instead of the methods present in the data — a
  7-method campaign produced 18–21k-pixel figures that were mostly empty
  axes. Panels now follow the methods-present pattern used everywhere else.
- **Win rates are now matched comparisons** (`plot_win_rate_heatmap`): each
  cell compared every QFT config against every Standard config (a 16×16
  cross product mixing ansaetze and optimizers), contradicting the title's
  "% of ansatz×optimizer configs where QFT wins". Each QFT config is now
  paired with the *same* (ansatz, optimizer) Standard run.
- **`06_relative_improvement` was numerically meaningless**: the baseline
  guard `clip(lower=1e-10)` turned 2q configs where Standard sits at
  numerical precision (1e-14% error, or exactly 0) into ~1e13% "regressions",
  blowing the y-axis to 1e13 and rendering three model columns sub-pixel.
  Configs with Standard error below 1e-3% are now excluded, and the
  aggregate is median ± IQR — the ratio is bounded above by +100% but
  unbounded below, so mean ± std is dominated by a few large regressions.

### Added (HPC scripts)

- **`PLOTS=true` knob** (`run.sh`, `run_gpu.sh`, default `false`): after the
  campaign finishes, renders all figures into `plots/$EXP_NAME/` via
  `python -m src.plotting --no-show` (Agg backend, headless-safe).
  Because completed run_keys are never recomputed, resubmitting a finished
  EXP_NAME with `PLOTS=true` is effectively a plots-only job — no separate
  plotting script needed. A plotting failure prints `[warn]` and does not
  fail the job (campaign data is already on disk by then); a missing summary
  CSV is also a `[warn]`, not an error. The plot CLI needs only the data
  file: `--output-dir` defaults to `plots/<csv stem>/` and
  `--convergence-dir` to the CSV's sibling `convergence/` dir when omitted —
  data in `data/`, figures in `plots/`, never mixed.

### Removed

- **`Oussama Benchmarking/`** (this branch only — the folder lives on in
  `master`, byte-identical). Everything load-bearing was already absorbed:
  the HEA ansatz is ported to `src/ansatze.py` and the eight reference-paper
  baselines are integrated in `PAPERS.md`. Note for later: the module's
  notebook also implements Adam/Powell/Nelder-Mead/GD/QNG optimizers — the
  reference implementation if the project "moves to new optimizers" (QNG is
  the leading candidate per REFERENCE.md).

### Changed

- **Results directory renamed `results/` → `data/`**: `run_experiment.py`
  defaults to `data/`, the HPC scripts write `data/$EXP_NAME/`, and all doc
  examples updated. The CLI flag name (`--results-dir`) and internal
  identifiers are unchanged — they describe the role, not the path. The old
  `results/test` campaign was deleted from the working tree (recoverable from
  git history); historical changelog mentions keep the old name.
- **`reps_scaling` must be nested under `vqe:`** — a top-level block now
  raises ValueError at job-list build instead of being silently ignored
  (`vqe.get("reps_scaling")` would never see it). `configs/test.yaml` now
  ships with the block active.
- **Package renamed `qft_vqe/` → `src/`**: imports are now
  `from src.runner import ...` and the plot CLI is `python -m src.plotting`.
  Relative imports inside the package are unchanged; run from the repo root
  as before (no packaging/install step). Historical changelog entries below
  keep the old paths. The retired standalone `qft_vqe_hpc.py` and the legacy
  `slurm_out/qft-vqe-13657425.out` log were removed in the same sweep.
- **SLURM logs are named after the experiment and survive deleted dirs**
  (`run.sh`, `run_gpu.sh`): SBATCH directives cannot expand variables AND the
  `--output` path must exist at job start, so the log now opens as
  `%x-%j.out` in the submit dir (always present) and is moved into
  `slurm_out/` — recreated by the script — as `$EXP_NAME-<jobid>.out`; the
  open file descriptor follows the inode, so logging continues uninterrupted.
  E.g. `EXP_NAME=test` logs to `slurm_out/test-12345.out`. `slurm_out/`,
  `data/$EXP_NAME/`, and `plots/$EXP_NAME/` are all (re)created at job start,
  so periodically deleting `slurm_out/`/`data/` between campaigns is safe.
  `slurm_out/` is now gitignored (logs are ephemeral). `squeue` still shows
  the static job name unless `-J` is passed.
- **Zero-coefficient Pauli terms are dropped at build time**
  (`src/hamiltonians.py`, both `build_pl_hamiltonian` and
  `term_list_to_sparse`): KitaevChain at t = Δ zeroes every YY term and μ = 0
  additionally zeroes every Z term, yet each zero term still cost a per-term
  device expectation and a full sparse Kronecker product. Dropping them is
  exact — energies are bit-identical (0/200 random-point evaluations differ;
  optimizer trajectories unchanged) — and saves a measured 1.08–1.45× per
  evaluation on Kitaev (growing with n; largest at μ = 0). An all-zero term
  list now raises ValueError instead of building an empty Hamiltonian.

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
