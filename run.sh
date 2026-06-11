#!/bin/bash
#SBATCH --job-name=qft-vqe
#SBATCH --output=slurm_out/%x-%j.out
#SBATCH --time=12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem-per-cpu=4gb
##SBATCH -A <account>            # uncomment if your allocation requires -A
set -euo pipefail

# Palmetto 2 batch jobs route to the default `work1` partition automatically.
# Every knob below is env-var overridable (mzm-visibility convention), e.g.:
#   EXP_NAME=controls_v1 CONFIG_NAME=configs/controls_pilot.yaml sbatch run.sh
#   EXP_NAME=scaling16 DEVICE=lightning.qubit CHAIN_SIZES="14 16" sbatch run.sh
# Resume after timeout/preemption: resubmit the SAME EXP_NAME — completed
# run_keys are skipped. Do NOT run two jobs with the same EXP_NAME at once
# (single writer per experiment). Palmetto auto-requeues preempted batch jobs,
# which plays nicely with the resume mechanism.
#
# --cpus-per-task=192 = the biggest nodes (103 of them). --mem-per-cpu=4gb => 768 GB.
# (8 GB/core would be 1.5 TB, likely > the node's RAM => never schedules; this run needs <25 GB.)

EXP_NAME="${EXP_NAME:-full_v2}"            # -> results/<EXP_NAME>.csv (use a unique name)
CONFIG_NAME="${CONFIG_NAME:-}"             # optional: existing YAML config; skips generation below
DEVICE="${DEVICE:-default.qubit}"          # default.qubit (<=12q) | lightning.qubit (14q+) | lightning.gpu (20q+)
MODELS=(${MODELS:-TightBinding HeisenbergXXX XYModel XXZModel TransverseIsing})
CHAIN_SIZES=(${CHAIN_SIZES:-4 6 8 10 12})
ANSATZE=(${ANSATZE:-EfficientSU2_linear EfficientSU2_circular RealAmplitudes HVA})
OPTIMIZERS=(${OPTIMIZERS:-COBYLA SPSA L_BFGS_B})
METHODS=(${METHODS:-Standard QFT-Sandwich QFT-Only-Before QFT-Only-After
         Hadamard-Before Hadamard-Sandwich RandomEntangler-Before RandomEntangler-Sandwich
         AQFT2-Sandwich AQFT3-Sandwich AQFT2-Only-Before AQFT2-Only-After
         FracQFT-Sandwich-a05 FracQFT-Only-Before-a05 FracQFT-Only-After-a05
         FFT-Sandwich FFT-Only-Before FFT-Only-After
         TrueFracQFT-Sandwich-a05 TrueFracQFT-Only-Before-a05 TrueFracQFT-Only-After-a05
         FracQFT-Sandwich-train})
SEEDS=(${SEEDS:-0 1 2 3 4 5 6 7 8 9})
REPS="${REPS:-2}"
MAX_ITER="${MAX_ITER:-400}"
EVAL_BUDGET="${EVAL_BUDGET:-1000}"         # objective-eval cap (cost-fair); empty = legacy caps
TI_H="${TI_H:-3.0}"                        # TransverseIsing field h
XXZ_JZ="${XXZ_JZ:-0.5}"                    # XXZ anisotropy Jz
BOUNDARY="${BOUNDARY:-obc}"                # obc | pbc

# ----------------------------------------------------------------------------
module load anaconda3
source activate qft-vqe
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p slurm_out configs/generated
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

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

python -u run_experiment.py --config "$CONFIG_NAME" --n-workers "${SLURM_CPUS_PER_TASK:-$(nproc)}"
