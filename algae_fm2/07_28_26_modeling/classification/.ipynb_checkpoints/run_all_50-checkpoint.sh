#!/bin/bash
#SBATCH --job-name=hab_optuna_tune
#SBATCH --account=carlsonlab
#SBATCH --partition=common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --array=0-11
#SBATCH --time=24:00:00
#SBATCH --output=/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/06_30_experiments/logs_50/tune_%A_%a.out
#SBATCH --error=/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/06_30_experiments/logs_50/tune_%A_%a.err

echo "Starting task ${SLURM_ARRAY_TASK_ID} on $(hostname)"
echo "Time: $(date)"

# ============================================================
# Paths
# ============================================================
SCRIPT_DIR="/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/06_30_experiments"
RESULTS_DIR="${SCRIPT_DIR}/results_50"
mkdir -p "${RESULTS_DIR}"
mkdir -p "${SCRIPT_DIR}/logs_50"

# ============================================================
# 2D sweep: model script x data path
# Flat array index = model_idx * N_DATA_PATHS + data_idx
# ============================================================
SCRIPTS=(tune_xgb_50.py tune_xgb_with_sensor_50.py tune_lgbm_50.py)

DATA_PATHS=(
    "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalA.csv"
    "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalB_3.csv"
    "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalB_4.csv"
    "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalC_2.csv"
    "/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/tree_based/embeddings_50pct_proposalC.csv"
)

N_DATA_PATHS=${#DATA_PATHS[@]}

MODEL_IDX=$(( SLURM_ARRAY_TASK_ID / N_DATA_PATHS ))
DATA_IDX=$(( SLURM_ARRAY_TASK_ID % N_DATA_PATHS ))

SCRIPT=${SCRIPTS[$MODEL_IDX]}
DATA_PATH=${DATA_PATHS[$DATA_IDX]}

SCRIPT_NAME=${SCRIPT%.py}
DATA_NAME=$(basename "${DATA_PATH}" .csv)
NAME="${SCRIPT_NAME}_${DATA_NAME}"

N_TRIALS=400

echo "Model script: ${SCRIPT}"
echo "Data path: ${DATA_PATH}"
echo "Run name: ${NAME}"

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

python "${SCRIPT}" \
    --n_trials "${N_TRIALS}" \
    --output "${RESULTS_DIR}/${NAME}_best.txt" \
    --study_db "${RESULTS_DIR}/${NAME}_study.db" \
    --data_path "${DATA_PATH}"

echo "Finished at: $(date)"