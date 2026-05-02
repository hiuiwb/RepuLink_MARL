#!/bin/bash
#SBATCH --job-name=rep_endorse_test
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
mkdir -p /scratch/ww3y23/repulink_runs/official_20260430/endorsement_game
python -m py_compile experiments/endorsement_game/scales/N50/e5_endorsement_accountability/plot_results.py
python -m py_compile experiments/endorsement_game/scales/N50/e5_bepp_budget_cap_diagnostic/plot_results.py
bash -n experiments/endorsement_game/scales/N50/e5_endorsement_accountability/slurm/run_variant.sh
bash -n experiments/endorsement_game/scales/N50/e5_endorsement_accountability/slurm/run_plot.sh
bash -n experiments/endorsement_game/scales/N50/e5_endorsement_accountability/slurm/submit_sweep.sh
bash -n experiments/endorsement_game/scales/N50/e5_bepp_budget_cap_diagnostic/slurm/run_plot.sh
bash -n experiments/endorsement_game/scales/N50/e5_bepp_budget_cap_diagnostic/slurm/submit_sweep.sh
python -m pytest experiments/endorsement_game/tests -q
python -m experiments.endorsement_game.smoke \
  --out-dir "/scratch/ww3y23/repulink_runs/official_20260430/endorsement_game/smoke_${SLURM_JOB_ID:-local}"
