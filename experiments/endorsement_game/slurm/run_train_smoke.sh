#!/bin/bash
#SBATCH --job-name=rep_endorse_smoke
#SBATCH --partition=amd
#SBATCH --time=00:30:00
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
python -m experiments.endorsement_game.train \
  --mechanism "${MECH:-bepp}" \
  --env "${ENV_NAME:-er_N50_p0.1}" \
  --seed "${SEED:-0}" \
  --total-steps "${STEPS:-512}" \
  --rollout "${ROLLOUT:-128}" \
  --horizon "${HORIZON:-50}" \
  --gamma-pen "${GAMMA_PEN:-0.1}" \
  --gamma-rew "${GAMMA_REW:-0.1}" \
  --penalty-budget "${PENALTY_BUDGET:-0.20}" \
  --max-loss-fraction "${MAX_LOSS_FRACTION:-none}" \
  --rater-penalty "0.0" \
  --report-reliability-mode "none" \
  --good-service-payoff "0.0" \
  --bad-service-payoff "0.0" \
  --reward-routing "${REWARD_ROUTING:-head_split}" \
  --tag "${TAG:-smoke_endorse_${MECH:-bepp}_s${SEED:-0}}" \
  --out-dir "${OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}" \
  --device cpu
