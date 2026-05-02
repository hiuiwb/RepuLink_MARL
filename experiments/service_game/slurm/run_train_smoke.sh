#!/bin/bash
#SBATCH --job-name=mfull_service_train
#SBATCH --partition=amd
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=/scratch/ww3y23/repulink_runs/slurm_logs/%x_%j.out
#SBATCH --error=/scratch/ww3y23/repulink_runs/slurm_logs/%x_%j.err

set -euo pipefail
export PYTHONNOUSERSITE=1
source /scratch/ww3y23/miniconda3/bin/activate repulink
cd /iridisfs/home/ww3y23/repos/Repulink
python -m experiments.service_game.train \
  --mechanism "${MECH:-full}" \
  --env "${ENV_NAME:-er_N50_p0.1}" \
  --seed "${SEED:-0}" \
  --total-steps "${STEPS:-20000}" \
  --rollout "${ROLLOUT:-256}" \
  --horizon "${HORIZON:-50}" \
  --gamma-pen "${GAMMA_PEN:-0.10}" \
  --gamma-rew "${GAMMA_REW:-0.1}" \
  --penalty-budget "${PENALTY_BUDGET:-0.20}" \
  --max-loss-fraction "${MAX_LOSS_FRACTION:-none}" \
  --mu-pen0 "${MU_PEN0:-0.0}" \
  --mu-rew0 "${MU_REW0:-0.0}" \
  --rater-penalty "${RATER_PENALTY:-0.0}" \
  --tag "${TAG:-smoke_full_s${SEED:-0}}" \
  --out-dir "${OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/train}" \
  --device cpu
