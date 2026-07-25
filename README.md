# QFT-VQE

Benchmarking the **QFT-Sandwich** circuit structure (QFT → Ansatz → QFT†) and its variants against the standard Variational Quantum Eigensolver (VQE) baseline on 1D lattice Hamiltonians.

The question: **does wrapping a parameterized ansatz with the Quantum Fourier Transform improve ground-state approximation for translationally invariant lattice models?**

> **This repository now hosts two campaigns.** (1) the original **1D QFT-Sandwich benchmark**
> (documented in the rest of this README), and (2) a **2D fermionic-transform campaign** in
> [`2D Experiments/`](2D%20Experiments/). **Current headline across both:** a Fourier
> change-of-variables gives at most a small, *landscape-driven* edge in 1D and **no genuine
> advantage** in 2D. The textbook QFT is **not** an eigenbasis, and the *exact* fermionic
> transform (FFFT) — while it perfectly diagonalises the hopping — **does not help interacting
> VQE**. See [Campaigns](#campaigns).

## Campaigns

**1D — QFT-Sandwich benchmark (this README, below).** Does wrapping a 1D ansatz with the QFT
help? *Result:* only a modest, **landscape-driven** edge (`QFT-Only-Before` beats Standard on
~53% of matched configs, concentrated on TightBinding/TFIM), and the mechanism is **not**
eigenbasis rotation — the QFT leaves 89–97% of the Hamiltonian off-diagonal. Fuller
per-model analysis lives in [`Oussama Benchmarking/`](Oussama%20Benchmarking/)
(`1D_RESULTS.md`, `qft_vqe_analysis.ipynb`, report).

**2D — fermionic transform (FFFT) → [`2D Experiments/`](2D%20Experiments/).** Uses the *exact*
fermionic Fourier transform (FFFT), not the heuristic QFT. Status:

- ✅ **Phase 0 validated:** FFFT + Givens VQE reaches the exact 2D tight-binding ground energy
  (`rel_error ≤ 1e-11`) on 2×2 and 2×3; the QUIVER optimiser is wired in.
- ✅ **RQ1 tested on 2×2 and the non-degenerate 2×3, with a matched Fermi-sea reference:**
  **FFFT gives no VQE advantage** — plain `none` wins at every `U/t` (≈10–12× on 2×3), and
  FFFT gets *worse* as `U` grows. The earlier 2×2 "advantage" was traced entirely to
  **reference placement**. **RQ1 is null** — a legitimate negative result. *Mechanism:* FFFT
  diagonalises the hopping, but the on-site `U` goes **dense** in momentum space, so it is
  essentially bound to hurt as `U` grows.
- Detail: [`2D Experiments/RESULTS.md`](2D%20Experiments/RESULTS.md), the report
  [`2D Experiments/2D_phase0_hubbard_report.pdf`](2D%20Experiments/2D_phase0_hubbard_report.pdf),
  and the single notebook [`2D Experiments/code/phase0.ipynb`](2D%20Experiments/code/phase0.ipynb).

---

## What's tested

- **5 Hamiltonians**: TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing (h/J=3)
- **5 chain sizes**: 4, 6, 8, 10, 12 qubits (the completed full sweep covered 4–10q)
- **4 ansatze**: EfficientSU2 (linear / circular entanglement), RealAmplitudes, HVA (experimental)
- **4 optimizers**: COBYLA, SPSA, L-BFGS-B, QUIVER (noise-robust, for finite-shot/NISQ runs)
- **13 circuit methods**:
- Baseline: Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After
- AQFT (Coppersmith-truncated): AQFT2-Sandwich, AQFT3-Sandwich, AQFT2-Only-Before, AQFT2-Only-After
- Fractional QFT^α (α=0.5): FracQFT-Sandwich-a05, FracQFT-Only-Before-a05, FracQFT-Only-After-a05
- Fermionic FT: FFFT-Sandwich
- Hamiltonian-rotated: QFT-HRotated
- **5–10 random seeds** per configuration (statistics with mean ± std)

Up to 4,500 independent VQE runs per full sweep.

## Quick start

```bash
# 1. Set up environment
python -m venv .venv
source .venv/Scripts/activate # Linux/Mac: source .venv/bin/activate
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
2D Experiments/         2D fermionic-transform (FFFT) campaign — Phase 0 + RQ1 (see its own README/RESULTS)
Oussama Benchmarking/   1D results write-up (1D_RESULTS.md, qft_vqe_analysis.ipynb, report)

qft_vqe/ Core library (1D)
hamiltonians.py Pauli term builders + exact diagonalization for all 5 models
ansatze.py EfficientSU2 (linear/circular), RealAmplitudes, HVA
circuits.py QNode builder; wraps ansatz with QFT for each method
optimizers.py COBYLA, SPSA, L-BFGS-B, QUIVER (forward-gradient + Adam); runs each VQE optimization
runner.py Batch experiment runner; ProcessPoolExecutor; resumable
plotting.py 12 plot types: scaling, win-rate, distributions, tradeoffs, ...

configs/ YAML experiment configs
quick_test.yaml 320 runs, ~3 min
aqft_quick.yaml 330 runs, ~30 min — extended methods (AQFT, FracQFT)
medium_benchmark.yaml 720 runs, ~30-60 min
full_benchmark.yaml ~4500 runs, several hours
quiver_shotnoise.yaml local shot-noise smoke test (QUIVER vs COBYLA vs L-BFGS-B)
scaling_hpc.yaml HPC noiseless scaling sweep (Case 1, see HPC.md)
shotnoise_hpc.yaml HPC shot-noise optimizer sweep (Case 2, see HPC.md)

scripts/ SLURM submit scripts for HPC (see HPC.md)

run_experiment.py CLI entry point for running experiments
plot_results.py CLI entry point for generating plots

REFERENCE.md Theoretical motivation, literature, predictions
PERFORMANCE.md Device/parallelism notes (default.qubit vs lightning.qubit)
FINDINGS.md Canonical per-Hamiltonian findings table (1D)
HYPOTHESIS.md Working hypothesis (1D — see its status note)
HPC.md Cluster runbook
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
- **QFT-Sandwich** wins TightBinding — the free-fermion case. *(Caveat, established by the 2D
  work: the textbook QFT is **not** the momentum eigenbasis here — it leaves ~90% of the
  tight-binding Hamiltonian off-diagonal; the exact fermionic transform (FFFT) is the true
  eigenbasis. So this 1D win is a **landscape / optimiser** effect, not diagonalisation. See
  [`2D Experiments/`](2D%20Experiments/).)*
- **Standard** wins TransverseIsing(h=3) — paramagnetic phase breaks momentum structure
- **L-BFGS-B + EfficientSU2_linear** is the best optimizer/ansatz combo

### Extended sweep with AQFT and Fractional QFT

The extended AQFT/FracQFT sweep results are conditional (n=4/6, L-BFGS-B + EfficientSU2_linear only) and are maintained with full caveats in [FINDINGS.md](FINDINGS.md) — see that table for the canonical, caveated numbers before citing anything from this sweep. In that setting, truncated (AQFT2) and fractional (α=0.5) variants beat both Standard and full QFT, but the variants are closely bunched and the gains shrink at larger sizes.

### Shot-noise study (NISQ optimizers)

10 seeds, n=4, 1024 shots (optimization under finite shots, final params scored exactly):

| Optimizer | Mean rel error | Seed std |
|---|---|---|
| QUIVER | **3.23%** | **0.96%** |
| COBYLA | 31.96% | ~11–12% |
| L-BFGS-B | 102.0% (collapses — shot noise destroys its numerical gradients) | ~11–12% |

Tradeoff: QUIVER costs ~30× COBYLA wall time. See [HPC.md](HPC.md) for the two-track (noiseless scaling vs shot-noise) experimental design.

See [REFERENCE.md](REFERENCE.md) for theory, `plots/full_benchmark/` and `plots/aqft_quick/` for visualizations.

## Configuration

YAML configs look like:

```yaml
experiment:
name: full_benchmark

device: default.qubit # or lightning.qubit (16+ qubits)

vqe:
reps: 2 # ansatz layer repetitions
max_iter: 150 # SPSA/L-BFGS-B/QUIVER capped at 150 internally
seeds: [0, 1, 2, 3, 4]
# shots: 1024 # optional: finite-shot (NISQ) optimization; omit for exact

models: [TightBinding, HeisenbergXXX, XYModel, XXZModel, TransverseIsing_h3]
ansatze: [EfficientSU2_linear, EfficientSU2_circular, RealAmplitudes]
optimizers: [COBYLA, SPSA, L_BFGS_B]
methods: [Standard, QFT-Sandwich, QFT-Only-Before, QFT-Only-After]
chain_sizes: [4, 6, 8, 10]

hamiltonian_params:
TightBinding: {t: 1.0}
HeisenbergXXX: {J: 1.0}
XYModel: {J: 1.0}
XXZModel: {Jxy: 1.0, Jz: 0.5}
TransverseIsing_h3: {J: 1.0, h: 3.0}
```

## Command-line options

```
python run_experiment.py \
--config configs/full_benchmark.yaml \ # YAML config
--results-dir results \ # where to write raw + summary CSVs
--n-workers 8 \ # parallel worker count (-1 = cpu_count - 1)
--hpc # sequential mode for SLURM
--dry-run # list jobs without running
```

## Output schema

**Raw CSV** (`results/{exp}_raw.csv`): one row per (model, n_sites, ansatz, method, optimizer, seed)
- `run_key`, `final_energy`, `exact_energy`, `rel_error_pct`, `wall_time_s`, `success`, ...

**Summary CSV** (`results/{exp}.csv`): one row per config (per-seed values aggregated)
- per-seed arrays (JSON): `seeds`, `rel_errors_pct`, `abs_errors`, `final_energies`, `wall_times_s`
- aggregates: `mean_rel_error`, `std_rel_error`, `min_rel_error`, `max_rel_error`, `mean_wall_time_s`

**Plots** (`plots/{exp}/`): 12 PNG+PDF visualizations including scaling, win-rate heatmaps, error distributions, speed-vs-accuracy tradeoff, and convergence curves.

## License

MIT — see [LICENSE](LICENSE).
