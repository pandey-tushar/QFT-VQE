# Running QFT-VQE on HPC (Palmetto 2 / SLURM)

Runbook for scaling the experiments on a cluster. Plain Python + a resumable
CSV runner — no notebook, no special glue.

There are **two studies**, deliberately separated because they answer different
questions and need different optimizers:

| Case | Question | Optimizer | Submit |
|---|---|---|---|
| **1. Scaling** | Do the QFT/FFFT/Frac methods help at 14-16q? | L-BFGS-B (fast, exact) | `sbatch scripts/run_scaling.slurm` |
| **2. Shot-noise** | Which optimizer survives real NISQ noise? | QUIVER vs L-BFGS-B vs COBYLA | `sbatch scripts/run_shotnoise.slurm` |

Both jobs are **resumable** — if they hit the wall-time limit, just `sbatch`
again; completed `run_key`s are skipped via the raw CSV.

## Why two cases

A local n=4, single-seed smoke test settled the noiseless-optimizer question, and a
follow-up 10-seed study confirmed the shot-noise story:

| | noiseless (exact, single-seed smoke) | 1024 shots, exact-scored (10-seed study) |
|---|---|---|
| QUIVER | 1.37% | **3.23%** (robust) |
| COBYLA | — | 31.96% |
| L-BFGS-B | 1.35% | **102.0%** (collapses) |

- **Noiseless** favors gradient methods → use **L-BFGS-B** for the scaling sweep.
  It's ~5× faster and the question there is about the *circuit*, not the optimizer.
- **Shot noise** destroys L-BFGS-B's numerical gradient → **QUIVER** (forward-gradient
  + Adam, averages over V random directions) is the noise-robust choice, beating both
  COBYLA and L-BFGS-B by a wide margin. That's the NISQ/hardware story.

So Case 1 does **not** waste cycles running QUIVER, and Case 2 is where QUIVER earns
its keep.

## How parallelism works

- One fat node, `ProcessPoolExecutor` across all cores (`--n-workers
  $SLURM_CPUS_PER_TASK`, default 64). Each VQE run is one task.
- **Do NOT pass `--hpc`** — that forces sequential, only for SLURM *array* jobs.
- One BLAS thread per worker (the scripts export `OMP_NUM_THREADS=1` etc.).

## Device choice

| Qubits | Device | Used by |
|---|---|---|
| ≤ 12 | `default.qubit` | Case 2 (shot noise) |
| 14-16 | `lightning.qubit` | Case 1 (scaling) |
| 20+ | `lightning.gpu` (CUDA 12+) | edit `device:` in the config |

## Shot-noise protocol (Case 2)

Every optimizer **optimizes under finite shots** (`shots: 1024` in the config), but
the final parameters are **scored exactly** (`shots=None`) so the recorded error
reflects optimization quality, not residual measurement noise on the final eval.
Set `shots:` in the config to change the measurement budget.

## Cost note on QUIVER (Case 2 only)

QUIVER does **2·V circuit evals per step**, with V adapting up toward `n_params`.
Several × slower than L-BFGS-B per run — hence Case 2 stays at ≤12q and gets the
longer (48h) wall-time budget. Knob: cap `Vmax` in `qft_vqe/optimizers.py`
`_run_quiver` (but note V-averaging is part of QUIVER's noise robustness, so don't
cap it too hard).

## After a run

```bash
python plot_results.py --results results/scaling_hpc.csv   --output-dir plots/scaling_hpc   --no-show
python plot_results.py --results results/shotnoise_hpc.csv --output-dir plots/shotnoise_hpc --no-show
```

Raw per-seed data: `results/<name>_raw.csv`. Seed-aggregated summary
(mean/std/min/max per config): `results/<name>.csv`.

## Adapting to your cluster

- Module name in the scripts (`module load anaconda3`) may differ — swap in your
  cluster's Python/conda module.
- `--mem`, `--time`, `--cpus-per-task` are sized for one Palmetto node; tune to your
  allocation.
- To add **KitaevChain**: merge it into `qft_vqe/hamiltonians.py`, then add
  `KitaevChain` to the `models:` list and its params under `hamiltonian_params:`.
