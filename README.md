# QFT-VQE

Benchmarking the **QFT-Sandwich** circuit structure (QFT → Ansatz → QFT†) and its variants against the standard Variational Quantum Eigensolver (VQE) baseline on 1D lattice Hamiltonians.

The question: **does wrapping a parameterized ansatz with the Quantum Fourier Transform improve ground-state approximation for translationally invariant lattice models?**

## What's tested

- **6 Hamiltonians**: TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing (h/J=3), KitaevChain (1D p-wave superconductor after Jordan-Wigner; open boundaries, topological for |μ| < 2t)
- **Chain sizes**: 4–12 qubits dense; up to **20 qubits** with sparse exact energies + `lightning.qubit`/`lightning.gpu`
- **5 ansatze**: EfficientSU2 (linear / circular entanglement), RealAmplitudes, HEA (hardware-efficient; RY/RZ + CNOT layers, no final rotation layer), **HVA** (Hamiltonian Variational Ansatz, Wiersema et al., PRX Quantum 1, 020319)
- **4 optimizers**: COBYLA, SPSA, L-BFGS-B (exact adjoint gradients on lightning — gradient cost independent of parameter count), QUIVER (forward-gradient + Adam; shot-robust NISQ optimizer)
- **21 circuit methods**:
  - Baseline: Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After
  - AQFT (Coppersmith-truncated): AQFT2-Sandwich, AQFT3-Sandwich, AQFT2-Only-Before, AQFT2-Only-After
  - Fractional QFT^α (α=0.5, gate-angle interpolation): FracQFT-Sandwich-a05, FracQFT-Only-Before-a05, FracQFT-Only-After-a05
  - **Controls**: Hadamard-Before, Hadamard-Sandwich, RandomEntangler-Before, RandomEntangler-Sandwich
  - **Fermionic Fourier transform** (DST-I Givens network): FFT-Sandwich, FFT-Only-Before, FFT-Only-After
  - **True fractional QFT** (matrix power, ≤ 12 qubits): TrueFracQFT-Sandwich-a05, TrueFracQFT-Only-Before-a05, TrueFracQFT-Only-After-a05
- **Seeds** per configuration (statistics with mean ± std)

The controls make the causal question falsifiable: `QFT|0…0⟩ = |+⟩^⊗n` *exactly*, so
`Hadamard-Before` must tie `QFT-Only-Before` seed-for-seed; `RandomEntangler-*` asks
whether any fixed entangling layer does the same job; the `FFT-*` methods are the
physically correct momentum transform for the free-fermion chains (see
[PAPERS.md](PAPERS.md) and [REFERENCE.md](REFERENCE.md)).

## Quick start

```bash
# 1. Set up environment
python -m venv .venv
source .venv/Scripts/activate    # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt

# 2. Smoke test (~3 min)
python run_experiment.py --config configs/quick_test.yaml

# 3. Full benchmark (several hours)
python run_experiment.py --config configs/full_benchmark.yaml

# 4. Generate plots
python -m src.plotting --results data/full_benchmark.csv   # -> plots/full_benchmark/
```

## Project structure

```
src/                      Core library
  hamiltonians.py         Pauli term builders + exact diagonalization (dense ≤12q, sparse eigsh to 20q)
  ansatze.py              EfficientSU2 (linear/circular), RealAmplitudes, HEA, HVA
  circuits.py             QNode builder; method dispatch (QFT/AQFT/FracQFT/controls/FFT/TrueFracQFT)
  transforms.py           Fermionic Fourier transform: DST-I Givens network (Jordan-Wigner)
  optimizers.py           COBYLA, SPSA (custom), L-BFGS-B (adjoint gradients), QUIVER (forward-gradient + Adam); runs each VQE optimization
  runner.py               Batch experiment runner; ProcessPoolExecutor; resumable
  plotting.py             12 plot types + the plot CLI (python -m src.plotting)

configs/                  YAML experiment configs
  quick_test.yaml         320 runs, ~3 min
  aqft_quick.yaml         330 runs, ~30 min — extended methods (AQFT, FracQFT)
  medium_benchmark.yaml   720 runs, ~30-60 min
  full_benchmark.yaml     ~4500 runs, several hours
  controls.yaml           controls + HVA + FFT + TrueFracQFT causal-attribution sweep

run_experiment.py         CLI entry point for running experiments
run.sh / run_gpu.sh       SLURM single-node scripts (Palmetto): CPU 192-core / A100

REFERENCE.md              Theoretical motivation, literature, predictions
PAPERS.md                 Source-verified literature collection (2016–2026)
PERFORMANCE.md            Device/parallelism notes (default.qubit vs lightning.qubit)
CHANGELOG.md              Change audit trail
```

## Key features

- **Resumable**: writes raw CSV every 5 jobs; on restart, skips already-completed runs by `run_key`
- **Per-seed statistics**: one row per (model, n_sites, ansatz, method, optimizer) with JSON arrays for per-seed values plus mean/std/min/max columns
- **Parallel execution**: `ProcessPoolExecutor` for safety with all PennyLane backends
- **HPC mode**: `--hpc` flag for sequential execution inside SLURM array jobs
- **Reproducible**: a per-run seed controls initial parameters, the SPSA/QUIVER perturbation directions, and (under finite shots) the device shot noise

## Headline results

### Baseline 4-method full sweep (3,769 runs, all sizes 4–10q, full grid)

Mean relative error (%) by method × model, averaged over all sizes/ansatze/optimizers/seeds:

| Method | TightBinding | HeisenbergXXX | XYModel | XXZModel | TransverseIsing_h3 |
|---|---|---|---|---|---|
| Standard | 15.69 | 26.77 | 21.41 | 23.81 | **26.56** |
| QFT-Sandwich | **14.77** | 29.75 | 23.34 | 27.09 | 27.86 |
| QFT-Only-Before | 15.72 | **25.26** | **20.89** | **23.11** | 27.55 |
| QFT-Only-After | 15.49 | 29.27 | 24.99 | 27.17 | 28.18 |

- **QFT-Only-Before** beats Standard on 53% of matched configurations
  - ⚠️ **Interpretation caveat:** `QFT|0…0⟩ = |+⟩^⊗n` exactly, so QFT-Only-Before is
    gate-for-gate a single Hadamard layer — this number measures the value of |+⟩^n
    *initialization*, not Fourier structure. The `Hadamard-Before` control now in the
    method set tests this directly (it must tie QFT-Only-Before per seed).
- **QFT-Sandwich** wins TightBinding (free fermions → diagonal in momentum basis)
- **Standard** wins TransverseIsing(h=3) — paramagnetic phase breaks momentum structure
- **L-BFGS-B + EfficientSU2_linear** is the best optimizer/ansatz combo

### Extended sweep with AQFT and Fractional QFT (4q + 6q, L-BFGS-B + EfficientSU2_linear)

> ⚠️ **DEPRECATED — pending rerun.** The `fractional_qft(inverse=True)` used for these
> tables was **not** the adjoint of the forward transform (it negated the angles but kept
> the forward gate order; numerically ‖F_inv·F − I‖ ≈ 0.33–0.45 instead of ~1e-15). All
> `FracQFT-Sandwich-a05` and `FracQFT-Only-After-a05` rows below were therefore computed
> with a mislabeled unitary. The bug is fixed in `src/circuits.py`; these rows stand
> only as a historical record until the corrected rerun. Forward-only
> `FracQFT-Only-Before-a05` rows are unaffected (and the 10× TransverseIsing claim is
> additionally subject to the |+⟩^n-initialization caveat above, since
> `FracQFT-Only-Before` on |0…0⟩ likewise prepares a product state).

Mean rel error (%) — best per model, all methods compared:

| Model | Standard | Best new method | Mean err | vs Standard |
|---|---|---|---|---|
| HeisenbergXXX | 7.03 | **FracQFT-Only-After-a0.5** | **4.09** | 42% better |
| TightBinding | 3.18 | **AQFT2-Only-After** | **2.41** | 24% better |
| TransverseIsing_h3 | 0.34 | **FracQFT-Only-Before-a0.5** | **0.035** | **10× better** |

Best per (model, n_sites):

| Model | n | Winner | Mean err (%) | Std |
|---|---|---|---|---|
| TightBinding | 4 | AQFT2-Only-After | 0.90 | 0.10 |
| TightBinding | 6 | AQFT2-Only-After | 3.91 | 0.93 |
| HeisenbergXXX | 4 | QFT-Sandwich | 1.83 | 1.12 |
| HeisenbergXXX | 6 | FracQFT-Only-After-a0.5 | 5.32 | 1.69 |
| TransverseIsing_h3 | 4 | **AQFT2-Only-Before** | **0.004** | 0.003 |
| TransverseIsing_h3 | 6 | **FracQFT-Only-Before-a0.5** | **0.05** | 0.02 |

- **AQFT2 (Coppersmith-truncated)** wins TightBinding — confirms theory: free-fermion problems don't need high-frequency phases
- **Fractional QFT^0.5 Only-Before** crushes TransverseIsing: 10× better than Standard, std collapses from 0.48 to 0.02
- **Std error shrinks dramatically** with AQFT/Frac variants — much less seed-sensitive than full QFT

See [REFERENCE.md](REFERENCE.md) for theory, [PAPERS.md](PAPERS.md) for the verified
literature collection, `plots/full_benchmark/` and `plots/aqft_quick/` for visualizations.

## Configuration

YAML configs look like:

```yaml
experiment:
  name: full_benchmark

device: default.qubit          # or lightning.qubit (16+ qubits)

vqe:
  reps: 2                      # ansatz layer repetitions (fixed)
  max_iter: 400
  seeds: [0, 1, 2, 3, 4]
  # reps_scaling:              # optional: reps = ceil(factor * n) per ansatz;
  #   HEA: 0.5                 # unlisted ansatze keep the fixed `reps`.
  #   HVA: 1.0                 # Enable only on a fresh results dir.

models:    [TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing_h3, KitaevChain]
ansatze:   [EfficientSU2_linear, EfficientSU2_circular, RealAmplitudes, HEA, HVA]
optimizers: [COBYLA, SPSA, L_BFGS_B, QUIVER]
methods:   [Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After]   # any of the 21 (see configs/controls.yaml)
chain_sizes: [4, 6, 8, 10, 12]

hamiltonian_params:
  TightBinding:       {t: 1.0}
  HeisenbergXXX:      {J: 1.0}
  XYModel:            {J: 1.0}
  XXZModel:           {Jxy: 1.0, Jz: 0.5}
  TransverseIsing_h3: {J: 1.0, h: 3.0}
  KitaevChain:        {t: 1.0, delta: 1.0}   # mu fixed here, or swept (below)

# Optional: sweep one Hamiltonian parameter per model — add a sweeps: block
# to any config. Each value becomes its own job group: run keys gain a
# "__mu0.5" tag, and the raw/summary CSVs gain `sweep_param` / `sweep_value`
# columns (empty for non-swept models). The model's hamiltonian_params entry
# supplies the non-swept parameters. Worth sweeping only where the parameter
# changes the physics (KitaevChain mu through the |mu| = 2t transition,
# XXZModel Jz through the Jz = Jxy point) — sweeping a pure scale factor
# (TightBinding t, Heisenberg J) only re-tests optimizer tolerances.
# configs/standard_only.yaml ships both scans at 4-6 qubits; test.yaml has
# a ready-to-uncomment HPC-scale Kitaev sweep. python -m src.plotting
# picks swept rows up automatically (13_sweep_<model>_<param>.png, with the
# phase transition marked).
sweeps:
  KitaevChain:
    param: mu
    values: [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]

# Optional: finite-shot (NISQ) optimization. `shots: N` runs every circuit
# evaluation at N samples (exact when omitted); `shots_sweep: [..]` makes the
# shot count a swept dimension instead — one job group per value, run keys gain
# a "__shots512" tag and the CSVs gain a `shots` column (exactly like sweeps:).
# The optimizer sees noisy energies, but the final parameters are re-scored
# exactly, so the recorded error reflects optimization quality not residual
# shot noise. QUIVER is the shot-robust optimizer (max_iter honored in full —
# no 150 cap); L_BFGS_B drops its adjoint gradient under shots and collapses
# (the intended NISQ control). `python -m src.plotting` facets a shots sweep per
# shot count (shots<N>/ subdirs) and adds error-vs-shots figures (14_shots_*.png).
shots_sweep: [128, 256, 512, 1024, 2048, 4096]
```

## Command-line options

```
python run_experiment.py \
  --config configs/full_benchmark.yaml \  # YAML config
  --results-dir results \                 # where to write raw + summary CSVs
  --n-workers 8 \                         # parallel worker count (-1 = cpu_count - 1)
  --hpc                                   # sequential mode for SLURM
  --dry-run                               # list jobs without running
```

## HPC (Palmetto / SLURM) and scaling to 20 qubits

One-time setup on the cluster:

```bash
module load anaconda3
conda env create -f environment.yml          # creates env "qft-vqe"
# A100 path only (CUDA 12+):
source activate qft-vqe && pip install "pennylane-lightning[gpu]"
```

Submitting campaigns (every knob is an env-var override; see script headers):

```bash
sbatch run.sh                                              # full 21-method grid, 4-12q, 192-core node
EXP_NAME=controls CONFIG_NAME=configs/controls.yaml sbatch run.sh
EXP_NAME=scaling20 DEVICE=lightning.qubit CHAIN_SIZES="14 16 18 20" \
    METHODS="Standard QFT-Sandwich QFT-Only-Before Hadamard-Before FFT-Sandwich" sbatch run.sh
EXP_NAME=gpu20 CHAIN_SIZES="18 20" sbatch run_gpu.sh       # A100, sequential, recommended for 18-20q
PLOTS=true EXP_NAME=test CONFIG_NAME=configs/test.yaml sbatch run.sh   # + figures in plots/test/; plots-only on finished data
```

Notes for large sizes:

- **Exact energies** switch automatically from dense `eigvalsh` (≤ 12 qubits) to sparse
  Lanczos `eigsh` above 12 — validated against the analytic TightBinding energy at 18q.
  The dense path at 16q would need 68 GB; never raise `sparse_threshold` past ~14.
- **TrueFracQFT-`*`** methods build a dense 2^n unitary and deliberately **raise above
  12 qubits** — exclude them from `METHODS` for `CHAIN_SIZES > 12` (the scripts'
  examples already do).
- **Results isolation:** the SLURM scripts write to `data/$EXP_NAME/` so existing
  CSVs and `data/convergence/` files are never overwritten. Resume after timeout or
  preemption by resubmitting the **same** `EXP_NAME` — completed `run_key`s are skipped.
- One A100 simulates one statevector at a time (`run_gpu.sh` uses `--hpc` sequential
  mode); the 192-core CPU node is far faster for ≤ 12q sweeps.

## Output schema

**Raw CSV** (`data/{exp}_raw.csv`): one row per (model, n_sites, ansatz, method, optimizer, seed)
- `run_key`, `final_energy`, `exact_energy`, `rel_error_pct`, `wall_time_s`, `success`, ...

**Summary CSV** (`data/{exp}.csv`): one row per config (5 seeds aggregated)
- per-seed arrays (JSON): `seeds`, `rel_errors_pct`, `abs_errors`, `final_energies`, `wall_times_s`
- aggregates: `mean_rel_error`, `std_rel_error`, `min_rel_error`, `max_rel_error`, `mean_wall_time_s`

**Plots** (`plots/{exp}/`): 12 PNG+PDF visualizations including scaling, win-rate heatmaps, error distributions, speed-vs-accuracy tradeoff, and convergence curves.

## License

MIT — see [LICENSE](LICENSE).
