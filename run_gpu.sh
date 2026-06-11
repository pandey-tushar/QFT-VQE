#!/bin/bash
#SBATCH --job-name=qft-vqe-gpu
#SBATCH --output=slurm_out/%x-%j.out
#SBATCH --time=24:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8gb
#SBATCH --gpus=a100:1
##SBATCH -A <account>            # uncomment if your allocation requires -A
set -euo pipefail

# ============================================================================
# A100 variant of run.sh — the recommended path for 18-20 qubits.
#
#   EXP_NAME=gpu_check sbatch run_gpu.sh                  # 14-16q cross-check vs CPU
#   EXP_NAME=gpu20 CHAIN_SIZES="18 20" sbatch run_gpu.sh  # the 20-qubit runs
#
# ONE-TIME SETUP (lightning.gpu is not in requirements.txt):
#   module load anaconda3 && source activate qft-vqe
#   pip install "pennylane-lightning[gpu]"               # needs CUDA 12+
#
# REALITY CHECK: one A100 cannot parallelize thousands of small jobs — for
# <=12q sweeps the 192-core CPU node (run.sh) is far faster. Use this script
# to validate the GPU path at 14-16q against run.sh results, then for the
# 18-20q runs where statevector size makes the GPU win.
#
# TrueFracQFT-* methods are excluded from the default METHODS here: they
# build a dense 2^n unitary and raise above 12 qubits by design.
# ============================================================================

EXP_NAME="${EXP_NAME:-gpu_run}"            # -> results/$EXP_NAME/
CONFIG_NAME="${CONFIG_NAME:-}"
DEVICE="${DEVICE:-lightning.gpu}"
MODELS=(${MODELS:-TightBinding HeisenbergXXX XYModel XXZModel TransverseIsing_h3})
CHAIN_SIZES=(${CHAIN_SIZES:-14 16})
ANSATZE=(${ANSATZE:-EfficientSU2_linear RealAmplitudes HVA})
OPTIMIZERS=(${OPTIMIZERS:-COBYLA L_BFGS_B})
METHODS=(${METHODS:-Standard QFT-Sandwich QFT-Only-Before QFT-Only-After
         AQFT2-Sandwich AQFT3-Sandwich AQFT2-Only-Before AQFT2-Only-After
         FracQFT-Sandwich-a05 FracQFT-Only-Before-a05 FracQFT-Only-After-a05
         Hadamard-Before Hadamard-Sandwich
         RandomEntangler-Before RandomEntangler-Sandwich
         FFT-Sandwich FFT-Only-Before FFT-Only-After})
SEEDS=(${SEEDS:-0 1 2 3 4})
REPS="${REPS:-2}"
MAX_ITER="${MAX_ITER:-400}"
TI_H="${TI_H:-3.0}"
XXZ_JZ="${XXZ_JZ:-0.5}"

# ----------------------------------------------------------------------------
module load anaconda3
# module load cuda               # uncomment if lightning.gpu can't find CUDA
source activate qft-vqe
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p slurm_out configs/generated
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

if [[ -z "$CONFIG_NAME" ]]; then
  list() { local IFS=,; echo "[$*]"; }
  CONFIG_NAME=configs/generated/$EXP_NAME.yaml
  cat > "$CONFIG_NAME" <<EOF
experiment: {name: $EXP_NAME}
device: $DEVICE
vqe: {reps: $REPS, max_iter: $MAX_ITER, seeds: $(list "${SEEDS[@]}")}
models: $(list "${MODELS[@]}")
ansatze: $(list "${ANSATZE[@]}")
optimizers: $(list "${OPTIMIZERS[@]}")
methods: $(list "${METHODS[@]}")
chain_sizes: $(list "${CHAIN_SIZES[@]}")
hamiltonian_params:
  TightBinding: {t: 1.0}
  HeisenbergXXX: {J: 1.0}
  XYModel: {J: 1.0}
  XXZModel: {Jxy: 1.0, Jz: $XXZ_JZ}
  TransverseIsing_h3: {J: 1.0, h: $TI_H}
EOF
  echo "[setup] Generated config: $CONFIG_NAME"
fi

# One GPU = one statevector at a time: run jobs sequentially (--hpc).
echo "[setup] Experiment $EXP_NAME -> results/$EXP_NAME/ on $(hostname)"
python -u run_experiment.py \
  --config "$CONFIG_NAME" \
  --results-dir "results/$EXP_NAME" \
  --hpc
