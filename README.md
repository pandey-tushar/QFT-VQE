# QFT-VQE

Benchmarking **QFT-wrapped circuit structures** (QFT → Ansatz → QFT† and variants) against the standard Variational Quantum Eigensolver (VQE) baseline on 1D lattice Hamiltonians — with the controls, physics baselines, and statistical inference needed to attribute any improvement to its actual cause.

The question: **does wrapping a parameterized ansatz with the Quantum Fourier Transform improve ground-state approximation for translationally invariant lattice models?**

> **Two exact facts shape how results here must be read** (both pinned by unit tests):
>
> 1. **`QFT|0…0⟩ = |+⟩⊗ⁿ` exactly** — every controlled phase in the QFT fires on a control qubit still in `|0⟩`. So **QFT-Only-Before is gate-for-gate identical to a single Hadamard layer**: it tests the initial state `|+⟩ⁿ` vs `|0⟩ⁿ`, not Fourier structure (test: `test_qft_only_before_equals_hadamard_layer`; control method: `Hadamard-Before`).
> 2. The qubit QFT (a DFT on the 2ⁿ-dimensional Hilbert space) is **not** the transform that diagonalizes free-fermion chains — that is the **fermionic** Fourier transform / single-particle basis rotation (a DFT on the n modes), provided here as the `FFT-*` methods. See [REFERENCE.md](REFERENCE.md).

## What's tested

- **5 Hamiltonians**: TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing (h is a parameter; `TransverseIsing_h3` kept as a deprecated alias) — each with `boundary: obc | pbc`
- **Chain sizes**: 4–12 qubits dense; 14–16 via sparse Lanczos references + `lightning.qubit`
- **4 ansätze**: EfficientSU2 (linear/circular), RealAmplitudes, **HVA** (Hamiltonian Variational Ansatz with physical reference states — the standard literature baseline)
- **3 optimizers**: COBYLA, SPSA (Spall gain schedules, per-run seeding), L-BFGS-B (**analytic adjoint gradients**) — compared at a **fixed objective-evaluation budget** (`eval_budget`), not iteration counts
- **22 circuit methods** in 5 families:
  - Baseline: `Standard`, `QFT-Sandwich`, `QFT-Only-Before`, `QFT-Only-After`
  - **Controls**: `Hadamard-Before` (provably ≡ QFT-Only-Before), `Hadamard-Sandwich`, `RandomEntangler-Before/-Sandwich` (fixed random Clifford layer — "does *any* entangler help?")
  - AQFT (Coppersmith-truncated): `AQFT2/3-Sandwich`, `AQFT2-Only-Before/After`
  - Fractional: `FracQFT-*-a05` (gate-angle interpolation — *not* a matrix power), `TrueFracQFT-*-a05` (the genuine matrix power QFT^α, ≤12q), `FracQFT-Sandwich-train` (**trainable α**)
  - **Fermionic transform**: `FFT-Sandwich/-Only-Before/-Only-After` — the physically-correct momentum basis change (DST-I eigenbasis for OBC, ring eigenbasis for PBC), implemented as an in-house Givens network
- **10 seeds** per configuration; statistics are **median/IQR + paired Wilcoxon tests, Wilson win-rate CIs, Holm correction** (`analyze_results.py`)

## Quick start

```bash
# 1. Environment (conda; one env per project)
conda env create -f environment.yml
conda activate qft-vqe
#    — or a plain venv:  python -m venv .venv && source .venv/bin/activate
#                        pip install -r requirements.txt

# 2. Validate the physics + pipeline (320+ tests)
pytest tests/ -v -m "not slow"     # ~2 min; drop -m for the full suite

# 3. Smoke experiment (~1 min on a laptop)
python run_experiment.py --config configs/quick_test.yaml

# 4. Statistics + plots
python analyze_results.py --raw results/quick_test_raw.csv
python plot_results.py --results results/quick_test.csv --no-show
```

## Running on Palmetto 2 (Clemson)

```bash
# one-time env setup on a login node
module load anaconda3
conda env create -f environment.yml

# validate the env, then launch (batch jobs auto-route to the work1 partition)
sbatch run_tests.sh
EXP_NAME=controls_v1 CONFIG_NAME=configs/controls_pilot.yaml sbatch run.sh
EXP_NAME=full_v2 sbatch run.sh                                   # full 22-method sweep
EXP_NAME=scaling16 DEVICE=lightning.qubit CHAIN_SIZES="14 16" sbatch run.sh
```

Every knob in [run.sh](run.sh) is an env var (`EXP_NAME`, `CONFIG_NAME`, `DEVICE`, `MODELS`, `CHAIN_SIZES`, `METHODS`, `SEEDS`, `EVAL_BUDGET`, `BOUNDARY`, `TI_H`, …). **Resume after a timeout or preemption by resubmitting the same `EXP_NAME`** — completed `run_key`s are skipped, and Palmetto's automatic requeue of preempted batch jobs composes with this. Don't run two jobs with the same `EXP_NAME` simultaneously (one writer per experiment). `run_gpu.sh` is the `lightning.gpu` (A100) variant — only worthwhile at ~18+ qubits.

## Project structure

```
qft_vqe/                  Core library
  hamiltonians.py         Pauli term builders (OBC/PBC), dense + sparse exact diagonalization
  ansatze.py              EfficientSU2, RealAmplitudes, HVA (AnsatzSpec API, reference states)
  circuits.py             Method registry (22 methods), QFT/AQFT/FracQFT layers, Givens network
  transforms.py           DST-I / ring eigenbases, adjacent-Givens decomposition, true QFT^α
  optimizers.py           COBYLA / SPSA (Spall) / L-BFGS-B with exact evaluation accounting
  runner.py               Batch runner: resume, exact-state cache, fidelity, repro metadata
  analysis.py             Paired Wilcoxon, Wilson CIs, Holm correction, bootstrap CIs
  plotting.py             16 figure families (median/IQR, fidelity, Pareto, win-rate CIs, ...)

configs/                  YAML experiment configs (controls_pilot, tfim_h_sweep, pbc_vs_obc, ...)
tests/                    320+ tests: analytic physics targets, regressions, statistics
run_experiment.py         CLI: run experiments        analyze_results.py  CLI: statistics
plot_results.py           CLI: figures                run.sh / run_gpu.sh / run_tests.sh  SLURM

CHANGELOG.md              Audit trail of every change (what + why, by review finding F1-F10)
docs/PLAN_STATUS.md       Phase status + decision log
REFERENCE.md              Theory, conventions, literature
```

## Key features

- **Validated physics**: every Hamiltonian checked against analytic free-fermion results (TightBinding OBC `E = Σ_{ε<0} −2t cos(kπ/(n+1))`, TFIM Lieb–Schultz–Mattis, Bethe-type small-n values); QFT pinned to the DFT matrix; all transform families verified unitary with exact adjoints; degenerate ground states rejected loudly at startup
- **Cost-fair comparisons**: a single `eval_budget` caps objective evaluations for every optimizer; per-run `n_circuit_evals`, `n_grad_evals`, decomposed `circuit_depth` and `n_2q_gates` are recorded (the QFT adds O(n²) two-qubit gates that iteration counts hide)
- **Free fidelity**: statevector simulation records ground-state fidelity `|⟨ψ_exact|ψ⟩|²` per run, plus per-site and gap-normalized energy errors
- **Resumable + reproducible**: `run_key` encodes model/size/ansatz/optimizer/method/reps/budget/Hamiltonian-hash/seed; exact ground states disk-cached; every run carries the git `code_version` and device; a metadata blob (versions, hostname, SLURM job id) is written per invocation
- **Honest statistics**: `analyze_results.py` reports paired win rates with Wilson CIs and Holm-corrected Wilcoxon p-values — not bare percentages

## Results status

**The pre-2026-06 result tables that previously lived here are deprecated.** Two issues required it (full detail in [CHANGELOG.md](CHANGELOG.md) and `docs/PLAN_STATUS.md`):

1. **F1 — implementation bug:** `FracQFT-*` inverse circuits were not the adjoint of the forward circuits (`‖F_inv·F − I‖ ≈ 0.45` at α=0.5). All pre-fix `FracQFT-Sandwich-a05` / `FracQFT-Only-After-a05` numbers (including the "42% better on Heisenberg" claim) used a mislabeled unitary. Fixed; affected cells must be rerun.
2. **F2/F5 — reinterpretation + statistics:** re-analysis of the 3,769-run legacy sweep with proper paired statistics gives, vs Standard on relative error:

   | Method | n pairs | Win rate (Wilson 95% CI) | Holm p | Verdict |
   |---|---|---|---|---|
   | QFT-Only-Before | 945 | 0.53 [0.50, 0.56] | 0.13 | **not significant** — and provably ≡ `|+⟩ⁿ` initialization |
   | QFT-Sandwich | 940 | 0.41 [0.37, 0.44] | 7×10⁻⁹ | significantly **worse** |
   | QFT-Only-After | 939 | 0.39 [0.35, 0.42] | 6×10⁻¹³ | significantly **worse** |

   The honest summary of the legacy data: *textbook QFT wrapping is neutral-to-harmful on these models.* Whether the AQFT/FracQFT improvements survive the F1 fix, and how they compare against the Hadamard/random-entangler controls, the HVA baseline, and the physically-correct `FFT-*` transform, is exactly what the post-fix campaign (`configs/controls_pilot.yaml` → full sweep) answers.

## Configuration

```yaml
experiment:
  name: my_experiment            # results/<name>.csv; use a fresh name after code upgrades

device: default.qubit            # lightning.qubit at 14q+; lightning.gpu at ~18q+

vqe:
  reps: 2
  max_iter: 400                  # legacy cap, used only without eval_budget
  eval_budget: 1000              # objective-eval cap — the cost-fair knob
  seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

models:     [TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing]
ansatze:    [EfficientSU2_linear, RealAmplitudes, HVA]
optimizers: [COBYLA, SPSA, L_BFGS_B]
methods:    [Standard, QFT-Sandwich, Hadamard-Before, FFT-Sandwich]   # any of the 22
chain_sizes: [4, 6, 8, 10, 12]

controls:
  entangler_seed: 1234           # fixed RandomEntangler circuit per (seed, n)

optimizer_params:                # optional hyperparameter overrides
  SPSA: {a: 0.2, c: 0.1}

hamiltonian_params:
  TightBinding:    {t: 1.0, boundary: obc}
  HeisenbergXXX:   {J: 1.0, boundary: obc}
  XYModel:         {J: 1.0, boundary: obc}
  XXZModel:        {Jxy: 1.0, Jz: 0.5, boundary: obc}
  TransverseIsing: {J: 1.0, h: 3.0, boundary: obc}    # sweep h with configs/tfim_h_sweep.yaml
```

## Output schema

**Raw CSV** (`results/<exp>_raw.csv`) — one row per run:
`run_key, model, n_sites, ansatz, method, optimizer, seed, reps, max_iter, n_params, final_energy, exact_energy, abs_error, rel_error_pct, best_energy, abs_error_best, fidelity, infidelity, gap, gap_normalized_error, abs_error_per_site, circuit_depth, n_2q_gates, n_circuit_evals, n_grad_evals, final_alpha, n_steps, wall_time_s, success, error_msg, pennylane_version, device_name, code_version`

**Summary CSV** (`results/<exp>.csv`) — one row per config: per-seed JSON arrays plus `mean/std/median/iqr_rel_error`, `mean_fidelity`, `median_infidelity`, `mean_n_circuit_evals`, `circuit_depth`, `n_2q_gates`, …

**Stats CSV** (`results/<exp>_stats.csv`, from `analyze_results.py`) — per method vs baseline: win rate + Wilson CI, Wilcoxon p (raw + Holm), median log₁₀ error ratio + bootstrap CI.

**Convergence** (`results/convergence/<run_key>.json`): `{"energies": [...], "eval_indices": [...]}` — energy-vs-cost curves (legacy plain-list files still readable).

## Git policy for results

Only **summary CSVs** are tracked. Raw CSVs, convergence traces, caches, plots, and SLURM logs are regenerable cluster output and are gitignored. To untrack the legacy committed files (run these yourself; `--cached` keeps them on disk):

```bash
git rm -r --cached results/convergence plots
git rm --cached results/*_raw.csv
```

Archive paper-final datasets via a GitHub release or Zenodo at submission time.

## License

MIT — see [LICENSE](LICENSE).
