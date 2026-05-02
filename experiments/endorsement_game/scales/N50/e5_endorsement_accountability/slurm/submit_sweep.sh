#!/bin/bash
# Submit the official N50 E5 endorsement-accountability sweep.

set -euo pipefail

SEEDS=(${SEEDS:-0 1 2 3 4})
CONDITIONS=(${CONDITIONS:-forward bepp berp bepp_berp})
ENV_NAME="${ENV_NAME:-er_N50_p0.1}"
BERP_POSITIVE_SOURCE="${BERP_POSITIVE_SOURCE:-high_q}"
BERP_Q_THRESHOLD="${BERP_Q_THRESHOLD:-0.7}"
GAMMA_PEN="${GAMMA_PEN:-0.10}"
PENALTY_BUDGET="${PENALTY_BUDGET:-0.20}"
MAX_LOSS_FRACTION="${MAX_LOSS_FRACTION:-none}"
STEPS="${STEPS:-20000}"
ROLLOUT="${ROLLOUT:-256}"
HORIZON="${HORIZON:-50}"
REWARD_ROUTING="${REWARD_ROUTING:-head_split}"
TRAIN_OUT_DIR="${TRAIN_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}"
ANALYSIS_OUT_DIR="${ANALYSIS_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e5_endorsement_accountability}"
TAG_PREFIX="${TAG_PREFIX:-e5_clean_N50_endorse_}"
SUBMIT_PLOT="${SUBMIT_PLOT:-1}"
TRAIN_DEPENDENCY="${TRAIN_DEPENDENCY:-}"

SBATCH_ARGS=()
if [[ -n "$TRAIN_DEPENDENCY" ]]; then
  SBATCH_ARGS+=(--dependency="$TRAIN_DEPENDENCY")
fi

mkdir -p "$ANALYSIS_OUT_DIR"
MANIFEST="$ANALYSIS_OUT_DIR/job_manifest.csv"
printf "job_id,condition,seed,tag,env,gamma_pen,penalty_budget,max_loss_fraction,berp_positive_source,berp_q_threshold,reward_routing,steps,rollout,horizon,train_out_dir,analysis_out_dir,partition,requested_time,requested_mem,requested_cpus,submitted_at\n" > "$MANIFEST"

job_ids=()
count=0
for seed in "${SEEDS[@]}"; do
  for condition in "${CONDITIONS[@]}"; do
    env_label="${ENV_NAME//./p}"
    source_label="${BERP_POSITIVE_SOURCE//./p}"
    thresh_label="${BERP_Q_THRESHOLD//./p}"
    budget_label="${PENALTY_BUDGET//./p}"
    cap_label="${MAX_LOSS_FRACTION//./p}"
    gamma_label="${GAMMA_PEN//./p}"
    tag="${TAG_PREFIX}${source_label}_tau${thresh_label}_${env_label}_g${gamma_label}_b${budget_label}_c${cap_label}_${condition}_s${seed}"
    job_msg=$(
      CONDITION="$condition" \
      SEED="$seed" \
      ENV_NAME="$ENV_NAME" \
      BERP_POSITIVE_SOURCE="$BERP_POSITIVE_SOURCE" \
      BERP_Q_THRESHOLD="$BERP_Q_THRESHOLD" \
      GAMMA_PEN="$GAMMA_PEN" \
      PENALTY_BUDGET="$PENALTY_BUDGET" \
      MAX_LOSS_FRACTION="$MAX_LOSS_FRACTION" \
      STEPS="$STEPS" \
      ROLLOUT="$ROLLOUT" \
      HORIZON="$HORIZON" \
      REWARD_ROUTING="$REWARD_ROUTING" \
      TAG="$tag" \
      OUT_DIR="$TRAIN_OUT_DIR" \
        sbatch "${SBATCH_ARGS[@]}" experiments/endorsement_game/scales/N50/e5_endorsement_accountability/slurm/run_variant.sh
    )
    job_id=$(awk '{print $4}' <<< "$job_msg")
    job_ids+=("$job_id")
    submitted_at=$(date -Iseconds)
    printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,amd,02:30:00,12G,4,%s\n" \
      "$job_id" "$condition" "$seed" "$tag" "$ENV_NAME" \
      "$GAMMA_PEN" "$PENALTY_BUDGET" "$MAX_LOSS_FRACTION" \
      "$BERP_POSITIVE_SOURCE" "$BERP_Q_THRESHOLD" "$REWARD_ROUTING" \
      "$STEPS" "$ROLLOUT" "$HORIZON" "$TRAIN_OUT_DIR" "$ANALYSIS_OUT_DIR" \
      "$submitted_at" >> "$MANIFEST"
    echo "condition=${condition} seed=${seed} env=${ENV_NAME} -> ${job_msg}"
    count=$((count + 1))
  done
done

echo "submitted ${count} official N50 E5 endorsement-accountability jobs"
echo "  conditions: ${CONDITIONS[*]}"
echo "  seeds: ${SEEDS[*]}"
echo "  env: ${ENV_NAME}"
echo "  gamma_pen: ${GAMMA_PEN}"
echo "  penalty_budget: ${PENALTY_BUDGET}"
echo "  max_loss_fraction: ${MAX_LOSS_FRACTION}"
echo "  tag prefix: ${TAG_PREFIX}"
echo "  train out dir: ${TRAIN_OUT_DIR}"
echo "  analysis out dir: ${ANALYSIS_OUT_DIR}"
echo "  job manifest: ${MANIFEST}"

if [[ "$SUBMIT_PLOT" == "1" ]]; then
  dep_ids=$(IFS=:; echo "${job_ids[*]}")
  job_ids_csv=$(IFS=,; echo "${job_ids[*]}")
  plot_msg=$(
    RESULTS_ROOT="$TRAIN_OUT_DIR" \
    OUT_DIR="$ANALYSIS_OUT_DIR" \
    TAG_PREFIX="$TAG_PREFIX" \
    JOB_MANIFEST="$MANIFEST" \
    TRAIN_JOB_IDS="$job_ids_csv" \
      sbatch --dependency="afterok:${dep_ids}" \
      experiments/endorsement_game/scales/N50/e5_endorsement_accountability/slurm/run_plot.sh
  )
  echo "plot dependency afterok:${dep_ids} -> ${plot_msg}"
fi
