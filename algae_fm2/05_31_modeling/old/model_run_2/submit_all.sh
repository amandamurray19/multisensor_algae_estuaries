#!/bin/bash
# submit_all.sh — model_run_2, 20 experiments
# Usage: bash submit_all.sh
# Single experiment: bash submit_all.sh exp01_frozen_nodense

SCRIPT_DIR="/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/model_run_2"
TRAIN_PY="${SCRIPT_DIR}/train.py"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

EXPERIMENTS=(
    "exp01_frozen_nodense"
    "exp02_unfrozen_nodense"
    "exp03_frozen_dense"
    "exp04_unfrozen_dense"
    "exp05_frozen_dense_uncertainty"
    "exp06_unfrozen_dense_uncertainty"
    "exp07_sensor_emb"
    "exp08_estuary_emb"
    "exp09_sensor_estuary_emb"
    "exp10_focal_loss"
    "exp11_label_smoothing"
    "exp12_huber_loss"
    "exp13_binary_only"
    "exp14_cellcount_only"
    "exp15_microcystin_only"
    "exp16_regression_upweight"
    "exp17_regression_downweight"
    "exp18_uncertainty_regression_only"
    "exp19_dense_focal_estuary_unfrozen"
    "exp20_dense_huber_uncertainty"
)

if [ $# -eq 1 ]; then
    EXPERIMENTS=("$1")
fi

for EXP in "${EXPERIMENTS[@]}"; do
    echo "Submitting ${EXP}..."

    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=${EXP}
#SBATCH --account=carlsonlab
#SBATCH --partition=carlsonlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:2
#SBATCH --time=72:00:00
#SBATCH --output=${LOG_DIR}/${EXP}_%j.out
#SBATCH --error=${LOG_DIR}/${EXP}_%j.err

echo "Starting ${EXP} on \$(hostname)"
echo "Time: \$(date)"

source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /hpc/dctrl/alm75/storage/conda_envs/thor

echo "Using python: \$(which python)"

python ${TRAIN_PY} --experiment ${EXP}

echo "Finished ${EXP} at: \$(date)"
EOF

    echo "  Submitted ${EXP}"
    sleep 1
done

echo ""
echo "All jobs submitted. Check with: squeue -u \$USER"