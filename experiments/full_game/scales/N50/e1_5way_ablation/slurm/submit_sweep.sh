#!/bin/bash
# Submit the official N50 E1 five-way full-game ablation.

set -euo pipefail

SEEDS=(${SEEDS:-0 1 2 3 4})
CONDITIONS=(${CONDITIONS:-forward bepp berp bepp_berp repulink})
ENV_NAME="${ENV_NAME:-er_N50_p0.1}"
BAD_SERVICE_PAYOFF="${BAD_SERVICE_PAYOFF:-0.01}"
GOOD_SERVICE_PAYOFF="${GOOD_SERVICE_PAYOFF:-0.0}"
AUDIT_RATE="${AUDIT_RATE:-0.25}"
RATER_PENALTY="${RATER_PENALTY:-0.05}"
AUDIT_ETA="${AUDIT_ETA:-3.0}"
BERP_POSITIVE_SOURCE="${BERP_POSITIVE_SOURCE:-high_q}"
BERP_Q_THRESHOLD="${BERP_Q_THRESHOLD:-0.7}"
STEPS="${STEPS:-20000}"
ROLLOUT="${ROLLOUT:-256}"
HORIZON="${HORIZON:-50}"
REWARD_ROUTING="${REWARD_ROUTING:-head_split}"
TRAIN_OUT_DIR="${TRAIN_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}"
ANALYSIS_OUT_DIR="${ANALYSIS_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e1_5way_ablation}"
SUBMIT_PLOT="${SUBMIT_PLOT:-1}"
TRAIN_DEPENDENCY="${TRAIN_DEPENDENCY:-}"

SBATCH_ARGS=()
if [[ -n "$TRAIN_DEPENDENCY" ]]; then
  SBATCH_ARGS+=(--dependency="$TRAIN_DEPENDENCY")
fi

mkdir -p "$ANALYSIS_OUT_DIR"
MANIFEST="$ANALYSIS_OUT_DIR/job_manifest.csv"
printf "job_id,condition,seed,tag,env,bad_service_payoff,audit_rate,rater_penalty,audit_eta,berp_positive_source,berp_q_threshold,reward_routing,steps,rollout,horizon,train_out_dir,analysis_out_dir,partition,requested_time,requested_mem,requested_cpus,submitted_at\n" > "$MANIFEST"

job_ids=()
count=0
for seed in "${SEEDS[@]}"; do
  for condition in "${CONDITIONS[@]}"; do
    env_label="${ENV_NAME//./p}"
    payoff_label="${BAD_SERVICE_PAYOFF//./p}"
    audit_label="${AUDIT_RATE//./p}"
    source_label="${BERP_POSITIVE_SOURCE//./p}"
    thresh_label="${BERP_Q_THRESHOLD//./p}"
    tag="e1_N50_5way_${source_label}_tau${thresh_label}_${env_label}_p${payoff_label}_ar${audit_label}_${condition}_s${seed}"
    job_msg=$(
      CONDITION="$condition" \
      SEED="$seed" \
      ENV_NAME="$ENV_NAME" \
      BAD_SERVICE_PAYOFF="$BAD_SERVICE_PAYOFF" \
      GOOD_SERVICE_PAYOFF="$GOOD_SERVICE_PAYOFF" \
      AUDIT_RATE="$AUDIT_RATE" \
      RATER_PENALTY="$RATER_PENALTY" \
      AUDIT_ETA="$AUDIT_ETA" \
      BERP_POSITIVE_SOURCE="$BERP_POSITIVE_SOURCE" \
      BERP_Q_THRESHOLD="$BERP_Q_THRESHOLD" \
      STEPS="$STEPS" \
      ROLLOUT="$ROLLOUT" \
      HORIZON="$HORIZON" \
      REWARD_ROUTING="$REWARD_ROUTING" \
      TAG="$tag" \
      OUT_DIR="$TRAIN_OUT_DIR" \
        sbatch "${SBATCH_ARGS[@]}" experiments/full_game/scales/N50/e1_5way_ablation/slurm/run_variant.sh
    )
    job_id=$(awk '{print $4}' <<< "$job_msg")
    job_ids+=("$job_id")
    submitted_at=$(date -Iseconds)
    printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,amd,02:30:00,12G,4,%s\n" \
      "$job_id" "$condition" "$seed" "$tag" "$ENV_NAME" "$BAD_SERVICE_PAYOFF" \
      "$AUDIT_RATE" "$RATER_PENALTY" "$AUDIT_ETA" "$BERP_POSITIVE_SOURCE" \
      "$BERP_Q_THRESHOLD" "$REWARD_ROUTING" "$STEPS" "$ROLLOUT" "$HORIZON" \
      "$TRAIN_OUT_DIR" "$ANALYSIS_OUT_DIR" "$submitted_at" >> "$MANIFEST"
    echo "condition=${condition} seed=${seed} env=${ENV_NAME} -> ${job_msg}"
    count=$((count + 1))
  done
done

echo "submitted ${count} official N50 E1 five-way jobs"
echo "  conditions: ${CONDITIONS[*]}"
echo "  seeds: ${SEEDS[*]}"
echo "  env: ${ENV_NAME}"
echo "  BERP positive source: ${BERP_POSITIVE_SOURCE}"
echo "  BERP q threshold: ${BERP_Q_THRESHOLD}"
echo "  train out dir: ${TRAIN_OUT_DIR}"
echo "  analysis out dir: ${ANALYSIS_OUT_DIR}"
echo "  job manifest: ${MANIFEST}"

if [[ "$SUBMIT_PLOT" == "1" ]]; then
  dep_ids=$(IFS=:; echo "${job_ids[*]}")
  job_ids_csv=$(IFS=,; echo "${job_ids[*]}")
  plot_msg=$(
    RESULTS_ROOT="$TRAIN_OUT_DIR" \
    OUT_DIR="$ANALYSIS_OUT_DIR" \
    JOB_MANIFEST="$MANIFEST" \
    TRAIN_JOB_IDS="$job_ids_csv" \
      sbatch --dependency="afterok:${dep_ids}" \
      experiments/full_game/scales/N50/e1_5way_ablation/slurm/run_plot.sh
  )
  echo "plot dependency afterok:${dep_ids} -> ${plot_msg}"
fi
