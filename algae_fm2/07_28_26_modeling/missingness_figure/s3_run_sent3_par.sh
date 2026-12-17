#!/bin/bash
#SBATCH --job-name=s3_efr_dl
#SBATCH --account=carlsonlab
#SBATCH --partition=common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=50G
#SBATCH --time=72:00:00
#SBATCH --output=logs/s3_dl_%j.out
#SBATCH --error=logs/s3_dl_%j.err

mkdir -p logs
export S3_USER="amanda.murray@duke.edu"
export S3_PASSWORD='Froggy19!ismypass'

python s3_dowload_script_par_addit.py \
  --input /hpc/home/alm75/ondemand/algae_fm2/07_28_26_modeling/missingness_figure/missingness_discussion.csv \
  --out /work/alm75/algae_052826/missingness/sentinel_3_official
