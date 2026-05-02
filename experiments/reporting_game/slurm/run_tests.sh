#!/bin/bash
#SBATCH --job-name=mfull_reporting_test
#SBATCH --partition=amd
#SBATCH --time=00:20:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --output=/scratch/ww3y23/repulink_runs/slurm_logs/%x_%j.out
#SBATCH --error=/scratch/ww3y23/repulink_runs/slurm_logs/%x_%j.err

set -euo pipefail
export PYTHONNOUSERSITE=1
source /scratch/ww3y23/miniconda3/bin/activate repulink
cd /iridisfs/home/ww3y23/repos/Repulink
mkdir -p /scratch/ww3y23/repulink_runs/official_20260430/reporting_game
python -m pytest experiments/reporting_game/tests -q
python -m experiments.reporting_game.smoke \
  --out-dir "/scratch/ww3y23/repulink_runs/official_20260430/reporting_game/smoke_${SLURM_JOB_ID:-local}"

