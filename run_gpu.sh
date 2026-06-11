#!/bin/bash
#SBATCH --job-name=qft-vqe-gpu
#SBATCH --output=slurm_out/%x-%j.out
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8gb
#SBATCH --gpus=a100:1
##SBATCH -A <account>            # uncomment if your allocation requires -A
set -euo pipefail

# a100 variant of run.sh (mirrors mzm-visibility/run_gpu.sh). Same env-var
# overrides as run.sh:  EXP_NAME=gpu16 CHAIN_SIZES="16" sbatch run_gpu.sh
#
# ONE-TIME SETUP (lightning.gpu needs the CUDA plugin, not in requirements.txt):
#   module load anaconda3 && conda activate qft-vqe
#   pip install "pennylane-lightning[gpu]"
#
# REALITY CHECK: lightning.gpu only beats CPU at ~20+ qubits. For <=12q sweeps,
# run.sh (192 CPU cores, default.qubit) is far faster — one a100 can't
# parallelize thousands of tiny jobs. Use this to validate the GPU path or for
# 18q+ single runs.

EXP_NAME="${EXP_NAME:-gpu_run}"
CONFIG_NAME="${CONFIG_NAME:-}"
DEVICE="${DEVICE:-lightning.gpu}"
MODELS=(${MODELS:-TightBinding HeisenbergXXX XYModel XXZModel TransverseIsing})
CHAIN_SIZES=(${CHAIN_SIZES:-14 16})
ANSATZE=(${ANSATZE:-EfficientSU2_linear RealAmplitudes HVA})
OPTIMIZERS=(${OPTIMIZERS:-COBYLA L_BFGS_B})
METHODS=(${METHODS:-Standard QFT-Sandwich QFT-Only-Before Hadamard-Before FFT-Sandwich})
SEEDS=(${SEEDS:-0 1 2 3 4})
REPS="${REPS:-2}"
MAX_ITER="${MAX_ITER:-400}"
EVAL_BUDGET="${EVAL_BUDGET:-1000}"
TI_H="${TI_H:-3.0}"
XXZ_JZ="${XXZ_JZ:-0.5}"
BOUNDARY="${BOUNDARY:-obc}"

# ----------------------------------------------------------------------------
module load anaconda3
# module load cuda            # uncomment if lightning.gpu can't find the CUDA runtime
source activate qft-vqe
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p slurm_out configs/generated
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# All workers share the single a100, so keep the pool small to limit GPU contention.
N_WORKERS=${N_WORKERS:-${SLURM_CPUS_PER_TASK:-4}}

if [[ -z "$CONFIG_NAME" ]]; then
  list() { local IFS=,; echo "[$*]"; }
  CONFIG_NAME=configs/generated/$EXP_NAME.yaml
  BUDGET_LINE=""
  [[ -n "$EVAL_BUDGET" ]] && BUDGET_LINE="eval_budget: $EVAL_BUDGET, "
  cat > "$CONFIG_NAME" <<EOF
experiment: {name: $EXP_NAME}
device: $DEVICE
vqe: {reps: $REPS, max_iter: $MAX_ITER, ${BUDGET_LINE}seeds: $(list "${SEEDS[@]}")}
models: $(list "${MODELS[@]}")
ansatze: $(list "${ANSATZE[@]}")
optimizers: $(list "${OPTIMIZERS[@]}")
methods: $(list "${METHODS[@]}")
chain_sizes: $(list "${CHAIN_SIZES[@]}")
hamiltonian_params:
  TightBinding: {t: 1.0, boundary: $BOUNDARY}
  HeisenbergXXX: {J: 1.0, boundary: $BOUNDARY}
  XYModel: {J: 1.0, boundary: $BOUNDARY}
  XXZModel: {Jxy: 1.0, Jz: $XXZ_JZ, boundary: $BOUNDARY}
  TransverseIsing: {J: 1.0, h: $TI_H, boundary: $BOUNDARY}
EOF
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -u run_experiment.py --config "$CONFIG_NAME" --n-workers "$N_WORKERS"
