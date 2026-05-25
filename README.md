# QFT-VQE

Benchmarking the **QFT-Sandwich** circuit structure (QFT → Ansatz → QFT†) and its variants against the standard Variational Quantum Eigensolver (VQE) baseline on 1D lattice Hamiltonians.

The question: **does wrapping a parameterized ansatz with the Quantum Fourier Transform improve ground-state approximation for translationally invariant lattice models?**

## What's tested

- **5 Hamiltonians**: TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing (h/J=3)
- **5 chain sizes**: 4, 6, 8, 10, 12 qubits
- **3 ansatze**: EfficientSU2 (linear / circular entanglement), RealAmplitudes
- **3 optimizers**: COBYLA, SPSA, L-BFGS-B
- **11 circuit methods**:
  - Baseline: Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After
  - AQFT (Coppersmith-truncated): AQFT2-Sandwich, AQFT3-Sandwich, AQFT2-Only-Before, AQFT2-Only-After
  - Fractional QFT^α (α=0.5): FracQFT-Sandwich-a05, FracQFT-Only-Before-a05, FracQFT-Only-After-a05
- **5 random seeds** per configuration (statistics with mean ± std)

Up to 4,500 independent VQE runs per full sweep.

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
python plot_results.py --results results/full_benchmark.csv
```

## Project structure

```
qft_vqe/                  Core library
  hamiltonians.py         Pauli term builders + exact diagonalization for all 5 models
  ansatze.py              EfficientSU2 (linear/circular), RealAmplitudes
  circuits.py             QNode builder; wraps ansatz with QFT for each method
  optimizers.py           COBYLA, SPSA (custom), L-BFGS-B; runs each VQE optimization
  runner.py               Batch experiment runner; ProcessPoolExecutor; resumable
  plotting.py             12 plot types: scaling, win-rate, distributions, tradeoffs, ...

configs/                  YAML experiment configs
  quick_test.yaml         320 runs, ~3 min
  aqft_quick.yaml         330 runs, ~30 min — extended methods (AQFT, FracQFT)
  medium_benchmark.yaml   720 runs, ~30-60 min
  full_benchmark.yaml     ~4500 runs, several hours

run_experiment.py         CLI entry point for running experiments
plot_results.py           CLI entry point for generating plots

REFERENCE.md              Theoretical motivation, literature, predictions
PERFORMANCE.md            Device/parallelism notes (default.qubit vs lightning.qubit)
```

## Key features

- **Resumable**: writes raw CSV every 5 jobs; on restart, skips already-completed runs by `run_key`
- **Per-seed statistics**: one row per (model, n_sites, ansatz, method, optimizer) with JSON arrays for per-seed values plus mean/std/min/max columns
- **Parallel execution**: `ProcessPoolExecutor` for safety with all PennyLane backends
- **HPC mode**: `--hpc` flag for sequential execution inside SLURM array jobs
- **Reproducible**: random seeds control initial parameters; SPSA seed is fixed independently for reproducible perturbations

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
- **QFT-Sandwich** wins TightBinding (free fermions → diagonal in momentum basis)
- **Standard** wins TransverseIsing(h=3) — paramagnetic phase breaks momentum structure
- **L-BFGS-B + EfficientSU2_linear** is the best optimizer/ansatz combo

### Extended sweep with AQFT and Fractional QFT (4q + 6q, L-BFGS-B + EfficientSU2_linear)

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

See [REFERENCE.md](REFERENCE.md) for theory, `plots/full_benchmark/` and `plots/aqft_quick/` for visualizations.

## Configuration

YAML configs look like:

```yaml
experiment:
  name: full_benchmark

device: default.qubit          # or lightning.qubit (16+ qubits)

vqe:
  reps: 2                      # ansatz layer repetitions
  max_iter: 400
  seeds: [0, 1, 2, 3, 4]

models:    [TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing_h3]
ansatze:   [EfficientSU2_linear, EfficientSU2_circular, RealAmplitudes]
optimizers: [COBYLA, SPSA, L_BFGS_B]
methods:   [Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After]
chain_sizes: [4, 6, 8, 10, 12]

hamiltonian_params:
  TightBinding:       {t: 1.0}
  HeisenbergXXX:      {J: 1.0}
  XYModel:            {J: 1.0}
  XXZModel:           {Jxy: 1.0, Jz: 0.5}
  TransverseIsing_h3: {J: 1.0, h: 3.0}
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

## Output schema

**Raw CSV** (`results/{exp}_raw.csv`): one row per (model, n_sites, ansatz, method, optimizer, seed)
- `run_key`, `final_energy`, `exact_energy`, `rel_error_pct`, `wall_time_s`, `success`, ...

**Summary CSV** (`results/{exp}.csv`): one row per config (5 seeds aggregated)
- per-seed arrays (JSON): `seeds`, `rel_errors_pct`, `abs_errors`, `final_energies`, `wall_times_s`
- aggregates: `mean_rel_error`, `std_rel_error`, `min_rel_error`, `max_rel_error`, `mean_wall_time_s`

**Plots** (`plots/{exp}/`): 12 PNG+PDF visualizations including scaling, win-rate heatmaps, error distributions, speed-vs-accuracy tradeoff, and convergence curves.

## License

MIT — see [LICENSE](LICENSE).
