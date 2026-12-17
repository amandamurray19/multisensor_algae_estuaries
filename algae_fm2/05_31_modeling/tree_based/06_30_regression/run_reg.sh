#!/bin/bash
#SBATCH --job-name=hab_regression
#SBATCH --account=carlsonlab
#SBATCH --partition=common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --array=0-1
#SBATCH --time=24:00:00
#SBATCH --output=/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/06_30_regression/logs/tune_%A_%a.out
#SBATCH --error=/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/06_30_regression/logs/tune_%A_%a.err

echo "Starting task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "Time: $(date)"

# ============================================================
# Paths
# ============================================================
SCRIPT_DIR="/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/06_30_regression"
RESULTS_DIR="${SCRIPT_DIR}/results"
mkdir -p "${RESULTS_DIR}"
mkdir -p "${SCRIPT_DIR}/logs"

# ============================================================
# One task per target variable
# array index 0 = cell_count, 1 = microcystin
# ============================================================
TARGETS=(cell_count_log_fin microcystin_log_fin)
TARGET=${TARGETS[$SLURM_ARRAY_TASK_ID]}

# Set this to the embeddings CSV you want to use
DATA_PATH="/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalB_3.csv"

N_TRIALS=400

echo "Target: ${TARGET}"
echo "Data path: ${DATA_PATH}"

# ============================================================
# Environment
# ============================================================
source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /hpc/dctrl/alm75/storage/conda_envs/thor
echo "Using python: $(which python)"

# ============================================================
# Run
# ============================================================
cd "${SCRIPT_DIR}"

python tune_xgb_regression.py \
    --target "${TARGET}" \
    --data_path "${DATA_PATH}" \
    --n_trials "${N_TRIALS}" \
    --output "${RESULTS_DIR}/xgb_regression_${TARGET}_best_non_norm.txt" \
    --study_db "${RESULTS_DIR}/xgb_regression_${TARGET}_study_non_norm.db"

echo "Finished at: $(date)"