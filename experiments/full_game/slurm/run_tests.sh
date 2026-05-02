#!/bin/bash
#SBATCH --job-name=mfull_full_test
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
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPYCACHEPREFIX="/scratch/ww3y23/repulink_runs/pycache/full_game_tests_${SLURM_JOB_ID:-manual}"
source /scratch/ww3y23/miniconda3/bin/activate repulink
cd /iridisfs/home/ww3y23/repos/Repulink
mkdir -p /scratch/ww3y23/repulink_runs/official_20260430/full_game
python -m pytest experiments/full_game/tests -q
python -m py_compile experiments/full_game/scales/N50/e1_5way_ablation/plot_results.py
python -m py_compile experiments/full_game/scales/N50/e3_berp_tau_sweep/plot_results.py
python -m py_compile experiments/full_game/scales/N50/e6_robustness/plot_results.py
python -m py_compile experiments/full_game/scales/e7_scalability/plot_results.py
python -m py_compile experiments/full_game/scales/e7b_fixed_degree_budget/plot_results.py
bash -n experiments/full_game/scales/N50/e1_5way_ablation/slurm/run_variant.sh
bash -n experiments/full_game/scales/N50/e1_5way_ablation/slurm/run_plot.sh
bash -n experiments/full_game/scales/N50/e1_5way_ablation/slurm/submit_sweep.sh
bash -n experiments/full_game/scales/N50/e3_berp_tau_sweep/slurm/run_variant.sh
bash -n experiments/full_game/scales/N50/e3_berp_tau_sweep/slurm/run_plot.sh
bash -n experiments/full_game/scales/N50/e3_berp_tau_sweep/slurm/submit_sweep.sh
bash -n experiments/full_game/scales/N50/e6_robustness/slurm/run_variant.sh
bash -n experiments/full_game/scales/N50/e6_robustness/slurm/run_plot.sh
bash -n experiments/full_game/scales/N50/e6_robustness/slurm/submit_sweep.sh
bash -n experiments/full_game/scales/e7_scalability/slurm/run_variant.sh
bash -n experiments/full_game/scales/e7_scalability/slurm/run_plot.sh
bash -n experiments/full_game/scales/e7_scalability/slurm/submit_sweep.sh
bash -n experiments/full_game/scales/e7b_fixed_degree_budget/slurm/run_variant.sh
bash -n experiments/full_game/scales/e7b_fixed_degree_budget/slurm/run_plot.sh
bash -n experiments/full_game/scales/e7b_fixed_degree_budget/slurm/submit_sweep.sh
python -m experiments.full_game.smoke \
  --out-dir "/scratch/ww3y23/repulink_runs/official_20260430/full_game/smoke_${SLURM_JOB_ID:-local}"
