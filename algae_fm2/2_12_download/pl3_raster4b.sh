#!/bin/bash
#SBATCH --job-name=s3_efr_dl
#SBATCH --account=carlsonlab
#SBATCH --partition=common
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=500G
#SBATCH --time=72:00:00
#SBATCH --output=logs/s3_dl_%j.out
#SBATCH --error=logs/s3_dl_%j.err

mkdir -p logs

python pl3_raster_crop_pl_4b.py