#!/bin/bash
#SBATCH --job-name=exp13_estuary_emb_balanced
#SBATCH --account=carlsonlab
#SBATCH --partition=carlsonlab-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gres=gpu:2
#SBATCH --time=72:00:00
#SBATCH --output=/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/model_run_1/logs/exp13_estuary_emb_balanced_%j.out
#SBATCH --error=/hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/model_run_1/logs/exp13_estuary_emb_balanced_%j.err

echo "Starting exp13_estuary_emb_balanced on $(hostname)"
echo "Time: $(date)"

source /opt/apps/rhel9/Anaconda3-2024.02/etc/profile.d/conda.sh
conda activate /hpc/dctrl/alm75/storage/conda_envs/thor

echo "Using python: $(which python)"

python /hpc/home/alm75/ondemand/algae_fm2/05_31_modeling/model_run_1/train.py \
    --experiment exp13_estuary_emb_balanced_frozen

echo "Finished at: $(date)"