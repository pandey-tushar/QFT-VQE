#!/bin/bash
#SBATCH --job-name=qftvqe-scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128gb
#SBATCH --time=24:00:00
#SBATCH --output=scaling_%j.out
#SBATCH --error=scaling_%j.err

# ============================================================
# CASE 1: noiseless scaling study (do our methods help at 14-16q?)
# Optimizer: L-BFGS-B (fast, accurate in exact simulation).
# Usage:  sbatch scripts/run_scaling.slurm
# Resumable: re-submit after a timeout; completed run_keys are skipped.
# ============================================================
set -euo pipefail

module load anaconda3 2>/dev/null || true
if [ ! -d ".venv" ]; then
    python -m venv .venv && source .venv/bin/activate
    pip install --upgrade pip && pip install -r requirements.txt
else
    source .venv/bin/activate
fi

# One BLAS thread per worker process (avoid oversubscription).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
NWORKERS="${SLURM_CPUS_PER_TASK:-64}"

echo "CASE 1 scaling | workers=$NWORKERS | node=$(hostname) | start=$(date)"
python run_experiment.py \
    --config configs/scaling_hpc.yaml \
    --results-dir results \
    --n-workers "$NWORKERS"
echo "Finished: $(date)"
