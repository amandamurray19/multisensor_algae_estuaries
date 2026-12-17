#!/bin/bash
#SBATCH --job-name=hab_regression
#SBATCH --account=carlsonlab
#SBATCH --partition=common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --array=0-5
#SBATCH --time=24:00:00
#SBATCH --output=/hpc/home/alm75/ondemand/algae_fm2/07_28_26_modeling/regression/logs_50_fin/tune_%A_%a.out
#SBATCH --error=/hpc/home/alm75/ondemand/algae_fm2/07_28_26_modeling/regression/logs_50_fin/tune_%A_%a.err

set -uo pipefail

echo "Starting task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "Time: $(date)"

# ============================================================
# Paths
# ============================================================
SCRIPT_DIR="/hpc/home/alm75/ondemand/algae_fm2/07_28_26_modeling/regression"
RESULTS_DIR="${SCRIPT_DIR}/results_50_fin"
mkdir -p "${RESULTS_DIR}"
mkdir -p "${SCRIPT_DIR}/logs_50_fin"

# ============================================================
# One task per (dataset, target) combination
# array index = dataset_idx * N_TARGETS + target_idx
#   0 = A / cell_count    1 = A / microcystin
#   2 = B / cell_count    3 = B / microcystin
#   4 = C / cell_count    5 = C / microcystin
# ============================================================
TARGETS=(cell_count_log_fin microcystin_log_fin)
DATA_PATHS=(
    "/hpc/home/alm75/ondemand/algae_fm2/07_28_26_download/embeddings_50pct_native_0729_C.csv"
)

N_TARGETS=${#TARGETS[@]}
TARGET=${TARGETS[$(( SLURM_ARRAY_TASK_ID % N_TARGETS ))]}
DATA_PATH=${DATA_PATHS[$(( SLURM_ARRAY_TASK_ID / N_TARGETS ))]}

# short tag for output filenames:
# embeddings_50pct_native_0729_A.csv -> native_0729_A
DATA_TAG=$(basename "${DATA_PATH}" .csv)
DATA_TAG=${DATA_TAG#embeddings_50pct_}

if [[ ! -f "${DATA_PATH}" ]]; then
    echo "ERROR: data file not found: ${DATA_PATH}" >&2
    exit 1
fi

N_TRIALS=400

echo "Target:   ${TARGET}"
echo "Dataset:  ${DATA_TAG} (${DATA_PATH})"

# ============================================================
# Environment
# ============================================================
# conda's shell hooks reference unset vars, so relax -u around them
set +u
source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /hpc/dctrl/alm75/storage/conda_envs/thor
set -u
echo "Using python: $(which python)"

# ============================================================
# Run
# ============================================================
cd "${SCRIPT_DIR}"
python tune_xgb_regression.py \
    --target "${TARGET}" \
    --data_path "${DATA_PATH}" \
    --n_trials "${N_TRIALS}" \
    --output "${RESULTS_DIR}/xgb_regression_${TARGET}_${DATA_TAG}_best_non_norm.txt" \
    --study_db "${RESULTS_DIR}/xgb_regression_${TARGET}_${DATA_TAG}_study_non_norm.db"

echo "Finished at: $(date)"