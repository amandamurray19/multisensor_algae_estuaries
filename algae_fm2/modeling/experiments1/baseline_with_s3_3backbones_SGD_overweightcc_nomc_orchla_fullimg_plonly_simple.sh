#!/bin/bash
#SBATCH --job-name=thor_multitask
#SBATCH --account=carlsonlab
#SBATCH --partition=carlsonlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=80G
#SBATCH --gres=gpu:1
#SBATCH --time=72:00:00
#SBATCH --output=logs/thor_%j.out
#SBATCH --error=logs/thor_%j.err

# ===============================
# Setup
# ===============================
mkdir -p logs

echo "Starting job on $(hostname)"
echo "Time: $(date)"

# ===============================
# Activate environment
# ===============================
source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh

conda activate /hpc/dctrl/alm75/storage/conda_envs/thor

echo "Using python: $(which python)"

# ===============================
# Run script
# ===============================
python baseline_with_s3_3backbones_SGD_overweightcc_nomc_orchla_fullimg_plonly_simple.py

echo "Finished at: $(date)"