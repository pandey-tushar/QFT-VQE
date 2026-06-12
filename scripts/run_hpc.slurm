#!/bin/bash
#SBATCH --job-name=qft-vqe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128gb
#SBATCH --time=24:00:00
#SBATCH --output=qft_vqe_%j.out
#SBATCH --error=qft_vqe_%j.err

# ============================================================
# QFT-VQE HPC submit script (Palmetto 2 / Clemson RCD)
# Usage:   sbatch scripts/run_hpc.slurm
#
# Single fat node + ProcessPoolExecutor across all allocated cores.
# (Do NOT pass --hpc here; that forces sequential. --hpc is only for
#  SLURM *array* jobs where each array task is one run.)
#
# Resumable: if the job times out, just `sbatch` again — completed
# run_keys are skipped via the raw CSV.
# ============================================================

set -euo pipefail

CONFIG="${1:-configs/quiver_hpc.yaml}"
RESULTS_DIR="${2:-results}"

# --- Environment -------------------------------------------------------
# Adjust module names to your cluster. On Palmetto:
#   module load anaconda3   (or miniforge)
module load anaconda3 2>/dev/null || true

# Create / activate venv on first run
if [ ! -d ".venv" ]; then
    python -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
else
    source .venv/bin/activate
fi

# Keep numpy/BLAS from oversubscribing — one core per worker process.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1

NWORKERS="${SLURM_CPUS_PER_TASK:-64}"

echo "Config:   $CONFIG"
echo "Workers:  $NWORKERS"
echo "Node:     $(hostname)"
echo "Started:  $(date)"

python run_experiment.py \
    --config "$CONFIG" \
    --results-dir "$RESULTS_DIR" \
    --n-workers "$NWORKERS"

echo "Finished: $(date)"
