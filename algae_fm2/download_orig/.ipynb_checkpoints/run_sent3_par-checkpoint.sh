#!/bin/bash
#SBATCH --job-name=s3_efr_dl
#SBATCH --account=carlsonlab
#SBATCH --partition=common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=50G
#SBATCH --time=72:00:00
#SBATCH --output=logs/s3_dl_%j.out
#SBATCH --error=logs/s3_dl_%j.err

mkdir -p logs

python sentinel_3_dowload_script_par.py \
  --input /hpc/dctrl/alm75/storage/algae_fm/combined_data_1027.csv \
  --out /work/alm75/algae_fm/sentinel_3
