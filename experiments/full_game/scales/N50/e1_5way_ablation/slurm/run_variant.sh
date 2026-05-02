#!/bin/bash
#SBATCH --job-name=rep_e1_n50_5w
#SBATCH --partition=amd
#SBATCH --time=02:30:00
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

CONDITION="${CONDITION:-repulink}"
SEED="${SEED:-0}"
ENV_NAME="${ENV_NAME:-er_N50_p0.1}"
BAD_SERVICE_PAYOFF="${BAD_SERVICE_PAYOFF:-0.01}"
GOOD_SERVICE_PAYOFF="${GOOD_SERVICE_PAYOFF:-0.0}"
REWARD_ROUTING="${REWARD_ROUTING:-head_split}"
AUDIT_RATE="${AUDIT_RATE:-0.25}"
AUDIT_ETA="${AUDIT_ETA:-3.0}"
RATER_PENALTY="${RATER_PENALTY:-0.05}"
BERP_POSITIVE_SOURCE="${BERP_POSITIVE_SOURCE:-high_q}"
BERP_Q_THRESHOLD="${BERP_Q_THRESHOLD:-0.7}"

case "$CONDITION" in
  forward)
    MECH="forward"
    REPORT_RELIABILITY_MODE="none"
    EFFECTIVE_RATER_PENALTY="0.0"
    ;;
  bepp)
    MECH="bepp"
    REPORT_RELIABILITY_MODE="none"
    EFFECTIVE_RATER_PENALTY="0.0"
    ;;
  berp)
    MECH="berp"
    REPORT_RELIABILITY_MODE="none"
    EFFECTIVE_RATER_PENALTY="0.0"
    ;;
  bepp_berp)
    MECH="full"
    REPORT_RELIABILITY_MODE="none"
    EFFECTIVE_RATER_PENALTY="0.0"
    ;;
  repulink)
    MECH="full"
    REPORT_RELIABILITY_MODE="downweight_penalty"
    EFFECTIVE_RATER_PENALTY="$RATER_PENALTY"
    ;;
  *)
    echo "unknown CONDITION=$CONDITION" >&2
    exit 2
    ;;
esac

ENV_LABEL="${ENV_NAME//./p}"
PAYOFF_LABEL="${BAD_SERVICE_PAYOFF//./p}"
AUDIT_LABEL="${AUDIT_RATE//./p}"
SOURCE_LABEL="${BERP_POSITIVE_SOURCE//./p}"
THRESH_LABEL="${BERP_Q_THRESHOLD//./p}"
DEFAULT_TAG="e1_N50_5way_${SOURCE_LABEL}_tau${THRESH_LABEL}_${ENV_LABEL}_p${PAYOFF_LABEL}_ar${AUDIT_LABEL}_${CONDITION}_s${SEED}"

python -m experiments.full_game.train \
  --mechanism "$MECH" \
  --env "$ENV_NAME" \
  --seed "$SEED" \
  --total-steps "${STEPS:-20000}" \
  --rollout "${ROLLOUT:-256}" \
  --horizon "${HORIZON:-50}" \
  --gamma-pen "${GAMMA_PEN:-0.10}" \
  --gamma-rew "${GAMMA_REW:-0.1}" \
  --beta "${BETA:-0.1}" \
  --lambda- "${LAMBDA_REW:-0.3}" \
  --penalty-budget "${PENALTY_BUDGET:-0.20}" \
  --max-loss-fraction "${MAX_LOSS_FRACTION:-none}" \
  --mu-pen0 "${MU_PEN0:-0.0}" \
  --mu-rew0 "${MU_REW0:-0.0}" \
  --rater-penalty "$EFFECTIVE_RATER_PENALTY" \
  --report-reliability-mode "$REPORT_RELIABILITY_MODE" \
  --audit-rate "$AUDIT_RATE" \
  --audit-eta "$AUDIT_ETA" \
  --min-report-reliability "${MIN_REPORT_RELIABILITY:-0.05}" \
  --good-service-payoff "$GOOD_SERVICE_PAYOFF" \
  --bad-service-payoff "$BAD_SERVICE_PAYOFF" \
  --reward-routing "$REWARD_ROUTING" \
  --reward-scale "${REWARD_SCALE:-10.0}" \
  --edge-cost "${EDGE_COST:-0.005}" \
  --berp-positive-source "$BERP_POSITIVE_SOURCE" \
  --berp-q-threshold "$BERP_Q_THRESHOLD" \
  --policy-arch "${POLICY_ARCH:-shared}" \
  --policy-hidden "${POLICY_HIDDEN:-128}" \
  --ppo-lr "${PPO_LR:-0.0003}" \
  --ppo-gamma "${PPO_GAMMA:-0.99}" \
  --ppo-gae-lambda "${PPO_GAE_LAMBDA:-0.95}" \
  --ppo-clip-eps "${PPO_CLIP_EPS:-0.2}" \
  --ppo-epochs "${PPO_EPOCHS:-4}" \
  --ppo-minibatches "${PPO_MINIBATCHES:-4}" \
  --ppo-entropy-start "${PPO_ENTROPY_START:-0.01}" \
  --ppo-entropy-end "${PPO_ENTROPY_END:-0.001}" \
  --ppo-value-coef "${PPO_VALUE_COEF:-0.5}" \
  --ppo-max-grad-norm "${PPO_MAX_GRAD_NORM:-0.5}" \
  --tag "${TAG:-$DEFAULT_TAG}" \
  --out-dir "${OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}" \
  --device cpu
