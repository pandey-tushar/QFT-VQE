#!/bin/bash
#SBATCH --job-name=qft-vqe-tests
#SBATCH --output=slurm_out/%x-%j.out
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4gb
set -euo pipefail

# Validate the Palmetto environment BEFORE launching a campaign:
#   sbatch run_tests.sh          (full suite incl. slow end-to-end tests)
#   FAST=1 sbatch run_tests.sh   (skip slow tests, ~2 min)

module load anaconda3
source activate qft-vqe
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p slurm_out
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ -n "${FAST:-}" ]]; then
  python -u -m pytest tests/ -v -m "not slow"
else
  python -u -m pytest tests/ -v
fi
