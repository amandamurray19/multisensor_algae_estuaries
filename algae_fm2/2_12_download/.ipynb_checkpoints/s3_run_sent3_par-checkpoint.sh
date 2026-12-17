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

python sentinel_3_dowload_script_par_addit.py \
  --input /hpc/home/alm75/ondemand/algae_fm2/2_12_download/csvs/data_for_sourcing_2_16.csv \
  --out /work/alm75/algae_fm/sentinel_3