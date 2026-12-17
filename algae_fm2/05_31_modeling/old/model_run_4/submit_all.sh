#!/bin/bash
# submit_cv.sh — model_run_4 CV, 9 experiments
# Usage: bash submit_cv.sh
# Single experiment: bash submit_cv.sh exp01_frozen_nodense

SCRIPT_DIR="/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/model_run_4"
TRAIN_PY="${SCRIPT_DIR}/train_cv.py"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

EXPERIMENTS=(
    "exp01_frozen_nodense"
    "exp02_frozen_dense"
    "exp03_frozen_dense_uncertainty"
    "exp04_frozen_nodense_sensor_emb"
    "exp05_unfrozen_nodense"
    "exp06_unfrozen_dense"
    "exp07_unfrozen_dense_uncertainty"
    "exp08_unfrozen_dense_downweight_reg"
    "exp09_unfrozen_dense_sensor_emb"
)

if [ $# -eq 1 ]; then
    EXPERIMENTS=("$1")
fi

for EXP in "${EXPERIMENTS[@]}"; do
    echo "Submitting ${EXP} (CV)..."
    sbatch <<SBATCH
#!/bin/bash
#SBATCH --job-name=cv_${EXP}
#SBATCH --account=carlsonlab
#SBATCH --partition=carlsonlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:2
#SBATCH --time=72:00:00
#SBATCH --output=${LOG_DIR}/cv_${EXP}_%j.out
#SBATCH --error=${LOG_DIR}/cv_${EXP}_%j.err

echo "Starting CV ${EXP} on \$(hostname)"
echo "Time: \$(date)"

source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /hpc/dctrl/alm75/storage/conda_envs/thor

echo "Using python: \$(which python)"
python ${TRAIN_PY} --experiment ${EXP}
echo "Finished CV ${EXP} at: \$(date)"
SBATCH
    echo "  Submitted ${EXP}"
    sleep 1
done

echo ""
echo "All CV jobs submitted. Check with: squeue -u \$USER"