#!/bin/bash
#SBATCH --job-name=qft-vqe
# Boots in the submit dir (slurm_out/ may not exist yet); moved by the script.
#SBATCH --output=%x-%j.out
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=192
#SBATCH --mem-per-cpu=4gb
##SBATCH -A <account>            # uncomment if your allocation requires -A
set -euo pipefail

# ============================================================================
# QFT-VQE single-node campaign runner (Palmetto 2, default partition work1).
#
# Every knob is an env-var override; with none set this runs the full method
# grid at 4-12 qubits on the 192-core node:
#   sbatch run.sh
#   EXP_NAME=controls CONFIG_NAME=configs/controls.yaml sbatch run.sh
#   EXP_NAME=scaling20 DEVICE=lightning.qubit CHAIN_SIZES="14 16 18 20" \
#       METHODS="Standard QFT-Sandwich QFT-Only-Before Hadamard-Before FFT-Sandwich" \
#       sbatch run.sh
#   PLOTS=true EXP_NAME=test CONFIG_NAME=configs/test.yaml sbatch run.sh
#
# Notes:
#   * Results are isolated per experiment under results/$EXP_NAME/ so legacy
#     CSVs/convergence files in results/ are never touched or overwritten.
#   * Resume after timeout/preemption: resubmit the SAME EXP_NAME — completed
#     run_keys are skipped. Do not run two jobs with one EXP_NAME at once.
#   * PLOTS=true renders figures into results/$EXP_NAME/plots/; on a finished
#     EXP_NAME it is effectively plots-only (completed run_keys are skipped).
#   * slurm_out/ and results/ are recreated at job start — safe to delete.
#   * TrueFracQFT-* methods build a dense 2^n unitary and raise above 12
#     qubits — exclude them from METHODS for CHAIN_SIZES > 12.
#   * 18-20 qubits is faster on the A100 path: see run_gpu.sh.
# ============================================================================

EXP_NAME="${EXP_NAME:-full_grid}"          # -> results/$EXP_NAME/
CONFIG_NAME="${CONFIG_NAME:-}"             # existing YAML; skips generation below
DEVICE="${DEVICE:-default.qubit}"          # default.qubit (<=12q) | lightning.qubit (14q+) | lightning.gpu
MODELS=(${MODELS:-TightBinding HeisenbergXXX XYModel XXZModel TransverseIsing_h3})
CHAIN_SIZES=(${CHAIN_SIZES:-4 6 8 10 12})
ANSATZE=(${ANSATZE:-EfficientSU2_linear EfficientSU2_circular RealAmplitudes HVA})
OPTIMIZERS=(${OPTIMIZERS:-COBYLA SPSA L_BFGS_B})
METHODS=(${METHODS:-Standard QFT-Sandwich QFT-Only-Before QFT-Only-After
         AQFT2-Sandwich AQFT3-Sandwich AQFT2-Only-Before AQFT2-Only-After
         FracQFT-Sandwich-a05 FracQFT-Only-Before-a05 FracQFT-Only-After-a05
         Hadamard-Before Hadamard-Sandwich
         RandomEntangler-Before RandomEntangler-Sandwich
         FFT-Sandwich FFT-Only-Before FFT-Only-After
         TrueFracQFT-Sandwich-a05 TrueFracQFT-Only-Before-a05 TrueFracQFT-Only-After-a05})
SEEDS=(${SEEDS:-0 1 2 3 4})
REPS="${REPS:-2}"
MAX_ITER="${MAX_ITER:-400}"
TI_H="${TI_H:-3.0}"                        # TransverseIsing field h
XXZ_JZ="${XXZ_JZ:-0.5}"                    # XXZ anisotropy Jz
PLOTS="${PLOTS:-false}"                    # true -> figures in results/$EXP_NAME/plots/

# ----------------------------------------------------------------------------
module load anaconda3
source activate qft-vqe
cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p slurm_out configs/generated "results/$EXP_NAME"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Move the boot log (see --output above) to slurm_out/$EXP_NAME-<jobid>.out;
# the open fd follows the inode, so logging continues. No-op outside SLURM.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
  _boot_log="${SLURM_JOB_NAME:-}-${SLURM_JOB_ID}.out"
  if [[ -f "$_boot_log" ]]; then
    mv "$_boot_log" "slurm_out/${EXP_NAME}-${SLURM_JOB_ID}.out"
  fi
fi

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

echo "[setup] Experiment $EXP_NAME -> results/$EXP_NAME/ on $(hostname)"
python -u run_experiment.py \
  --config "$CONFIG_NAME" \
  --results-dir "results/$EXP_NAME" \
  --n-workers "${SLURM_CPUS_PER_TASK:-$(nproc)}"

if [[ "$PLOTS" == "true" ]]; then
  # summary CSV = the non-_raw csv, named by the config's experiment.name
  SUMMARY_CSV=""
  for f in "results/$EXP_NAME/"*.csv; do
    if [[ -e "$f" && "$f" != *_raw.csv ]]; then SUMMARY_CSV="$f"; break; fi
  done
  if [[ -z "$SUMMARY_CSV" ]]; then
    echo "[warn]  PLOTS=true but no summary CSV in results/$EXP_NAME/ — skipping plots"
  elif mkdir -p "results/$EXP_NAME/plots" && python -u -m src.plotting \
      --results "$SUMMARY_CSV" \
      --output-dir "results/$EXP_NAME/plots" \
      --convergence-dir "results/$EXP_NAME/convergence" \
      --no-show; then
    echo "[done]  Plots saved: results/$EXP_NAME/plots/"
  else
    echo "[warn]  Plot generation failed — campaign data is unaffected"
  fi
fi
