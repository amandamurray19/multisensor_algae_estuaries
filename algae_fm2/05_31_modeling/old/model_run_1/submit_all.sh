#!/bin/bash
# submit_all.sh — submits all 12 experiments as separate SLURM jobs
# Usage: bash submit_all.sh
# To submit a single experiment: bash submit_all.sh exp01_multitask_frozen_withls

SCRIPT_DIR="/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/model_run_1"
TRAIN_PY="${SCRIPT_DIR}/train_updated.py"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

EXPERIMENTS=(
    "exp01_multitask_frozen_withls"
    "exp02_multitask_all_embed"
    "exp03_multitask_full_finetune"
    "exp04_sensor_emb_frozen"
    "exp05_sensor_emb_unfrozen"
    "exp06_estuary_emb_frozen"
    "exp07_estuary_emb_unfrozen"
    "exp08_dense_frozen"
    "exp09_dense_unfrozen"
    "exp10_uncertainty_frozen"
    "exp11_balanced_sampling"
    "exp12_kitchen_sink"
)

# If an argument is given, only submit that experiment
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
    sleep 1  # small delay to avoid scheduler flood
done

echo ""
echo "All jobs submitted. Check status with: squeue -u \$USER"
