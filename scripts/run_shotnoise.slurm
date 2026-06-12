#!/bin/bash
#SBATCH --job-name=qftvqe-shotnoise
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128gb
#SBATCH --time=48:00:00
#SBATCH --output=shotnoise_%j.out
#SBATCH --error=shotnoise_%j.err

# ============================================================
# CASE 2: shot-noise NISQ optimizer study (QUIVER vs L-BFGS-B vs COBYLA).
# Optimizes under 1024 shots, scores final params exactly.
# QUIVER does 2*V evals/step so this is slower than Case 1 -- longer
# wall-time budget (48h) reflects that.
# Usage:  sbatch scripts/run_shotnoise.slurm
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

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
NWORKERS="${SLURM_CPUS_PER_TASK:-64}"

echo "CASE 2 shotnoise | workers=$NWORKERS | node=$(hostname) | start=$(date)"
python run_experiment.py \
    --config configs/shotnoise_hpc.yaml \
    --results-dir results \
    --n-workers "$NWORKERS"
echo "Finished: $(date)"
