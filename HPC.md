# Running QFT-VQE on HPC (Palmetto 2 / SLURM)

This is the runbook for scaling the QUIVER sweep to 10–16+ qubits on a cluster.
The framework is plain Python + a CSV runner — no notebook, no special HPC glue.

## TL;DR

```bash
git clone <repo> && cd QFT-VQE
sbatch scripts/run_hpc.slurm                       # default: configs/quiver_hpc.yaml
# or a custom config / results dir:
sbatch scripts/run_hpc.slurm configs/quiver_hpc.yaml results
```

The job is **resumable**: if it hits the wall-time limit, just `sbatch` again — the
runner skips every `run_key` already present in the raw CSV.

## How parallelism works

- **One fat node, many processes.** `run_experiment.py` uses a `ProcessPoolExecutor`
  with `--n-workers` set to `$SLURM_CPUS_PER_TASK` (64 in the provided script).
  Each VQE run is one task; workers pull from the queue.
- **Do NOT pass `--hpc`.** That flag forces *sequential* execution and exists only
  for SLURM *array* jobs (one array index = one run). For a single multi-core node,
  the process pool is what you want.
- **One BLAS thread per worker.** The script exports `OMP_NUM_THREADS=1` etc. so the
  64 worker processes don't fight over cores via nested numpy threading.

## Device choice by system size

| Qubits | Device | Why |
|---|---|---|
| ≤ 12 | `default.qubit` | NumPy is fine; no C++ startup cost |
| 14–16 | `lightning.qubit` | C++ backend wins above ~14q; process-safe |
| 20+ | `lightning.gpu` | needs CUDA 12+; set `device: lightning.gpu` |

`configs/quiver_hpc.yaml` uses `lightning.qubit` and chain sizes `[10, 12, 14, 16]`.
Edit `chain_sizes` / `device` there to push further.

## Cost note on QUIVER

QUIVER does **2·V circuit evaluations per step**, where the number of random
directions `V` adapts upward toward `n_params`. This makes it several times more
expensive per run than L-BFGS-B. At 14–16q this is the dominant cost. Two knobs if
runs are too slow (in `qft_vqe/optimizers.py`, `_run_quiver`):
- `Vmax` — cap the number of directions (defaults to `n_params`; try 8–16).
- `max_iter` — currently capped at 150 in `run_optimization`.

L-BFGS-B is included as a **control** in every sweep so QUIVER's win/loss is always
measured against our prior champion, not just COBYLA.

## After the run

```bash
python plot_results.py --results results/quiver_hpc.csv --output-dir plots/quiver_hpc --no-show
```

Raw per-seed data is in `results/quiver_hpc_raw.csv`; the seed-aggregated summary
(mean/std/min/max per config) is `results/quiver_hpc.csv`.

## Adjusting for your cluster

- Module names in `scripts/run_hpc.slurm` (`module load anaconda3`) may differ —
  swap in your cluster's Python/conda module.
- `--mem`, `--time`, and `--cpus-per-task` are sized for a single Palmetto node;
  tune to your allocation.
