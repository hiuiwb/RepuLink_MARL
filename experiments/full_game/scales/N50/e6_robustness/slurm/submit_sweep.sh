#!/bin/bash
# Submit the official N50 E6 full-game robustness sweeps.

set -euo pipefail

SEEDS=(${SEEDS:-0 1 2 3 4})
CONDITIONS=(${CONDITIONS:-forward bepp_berp repulink})
AUDIT_RATES=(${AUDIT_RATES:-0.05 0.10 0.25 0.50})
BAD_SERVICE_PAYOFFS=(${BAD_SERVICE_PAYOFFS:-0.005 0.01 0.02})
ENV_NAME="${ENV_NAME:-er_N50_p0.1}"
DEFAULT_BAD_SERVICE_PAYOFF="${DEFAULT_BAD_SERVICE_PAYOFF:-0.01}"
DEFAULT_AUDIT_RATE="${DEFAULT_AUDIT_RATE:-0.25}"
GOOD_SERVICE_PAYOFF="${GOOD_SERVICE_PAYOFF:-0.0}"
RATER_PENALTY="${RATER_PENALTY:-0.05}"
AUDIT_ETA="${AUDIT_ETA:-3.0}"
BERP_POSITIVE_SOURCE="${BERP_POSITIVE_SOURCE:-high_q}"
BERP_Q_THRESHOLD="${BERP_Q_THRESHOLD:-0.7}"
STEPS="${STEPS:-20000}"
ROLLOUT="${ROLLOUT:-256}"
HORIZON="${HORIZON:-50}"
REWARD_ROUTING="${REWARD_ROUTING:-head_split}"
TAG_PREFIX="${TAG_PREFIX:-e6_N50_robust_}"
TRAIN_OUT_DIR="${TRAIN_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}"
ANALYSIS_OUT_DIR="${ANALYSIS_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e6_robustness}"
SUBMIT_PLOT="${SUBMIT_PLOT:-1}"
TRAIN_DEPENDENCY="${TRAIN_DEPENDENCY:-}"

SBATCH_ARGS=()
if [[ -n "$TRAIN_DEPENDENCY" ]]; then
  SBATCH_ARGS+=(--dependency="$TRAIN_DEPENDENCY")
fi

label_value() {
  local value="$1"
  echo "${value//./p}"
}

submit_one() {
  local sweep_name="$1"
  local sweep_value="$2"
  local seed="$3"
  local condition="$4"
  local audit_rate="$5"
  local payoff="$6"
  local env_label payoff_label audit_label source_label thresh_label value_label tag job_msg job_id submitted_at

  env_label="$(label_value "$ENV_NAME")"
  payoff_label="$(label_value "$payoff")"
  audit_label="$(label_value "$audit_rate")"
  source_label="$(label_value "$BERP_POSITIVE_SOURCE")"
  thresh_label="$(label_value "$BERP_Q_THRESHOLD")"
  value_label="$(label_value "$sweep_value")"
  tag="${TAG_PREFIX}${sweep_name}_v${value_label}_${source_label}_tau${thresh_label}_${env_label}_p${payoff_label}_ar${audit_label}_${condition}_s${seed}"

  job_msg=$(
    CONDITION="$condition" \
    SEED="$seed" \
    ENV_NAME="$ENV_NAME" \
    BAD_SERVICE_PAYOFF="$payoff" \
    GOOD_SERVICE_PAYOFF="$GOOD_SERVICE_PAYOFF" \
    AUDIT_RATE="$audit_rate" \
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
      sbatch "${SBATCH_ARGS[@]}" experiments/full_game/scales/N50/e6_robustness/slurm/run_variant.sh
  )
  job_id=$(awk '{print $4}' <<< "$job_msg")
  job_ids+=("$job_id")
  submitted_at=$(date -Iseconds)
  printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,amd,02:30:00,12G,4,%s\n" \
    "$job_id" "$sweep_name" "$sweep_value" "$condition" "$seed" "$tag" "$ENV_NAME" \
    "$payoff" "$audit_rate" "$RATER_PENALTY" "$AUDIT_ETA" "$BERP_POSITIVE_SOURCE" \
    "$BERP_Q_THRESHOLD" "$REWARD_ROUTING" "$STEPS" "$ROLLOUT" "$HORIZON" \
    "$TRAIN_OUT_DIR" "$ANALYSIS_OUT_DIR" "$submitted_at" >> "$MANIFEST"
  echo "sweep=${sweep_name} value=${sweep_value} condition=${condition} seed=${seed} -> ${job_msg}"
  count=$((count + 1))
}

mkdir -p "$ANALYSIS_OUT_DIR"
MANIFEST="$ANALYSIS_OUT_DIR/job_manifest.csv"
printf "job_id,sweep_name,sweep_value,condition,seed,tag,env,bad_service_payoff,audit_rate,rater_penalty,audit_eta,berp_positive_source,berp_q_threshold,reward_routing,steps,rollout,horizon,train_out_dir,analysis_out_dir,partition,requested_time,requested_mem,requested_cpus,submitted_at\n" > "$MANIFEST"

job_ids=()
count=0

for audit_rate in "${AUDIT_RATES[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for condition in "${CONDITIONS[@]}"; do
      submit_one "audit" "$audit_rate" "$seed" "$condition" "$audit_rate" "$DEFAULT_BAD_SERVICE_PAYOFF"
    done
  done
done

for payoff in "${BAD_SERVICE_PAYOFFS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for condition in "${CONDITIONS[@]}"; do
      submit_one "payoff" "$payoff" "$seed" "$condition" "$DEFAULT_AUDIT_RATE" "$payoff"
    done
  done
done

echo "submitted ${count} official N50 E6 robustness jobs"
echo "  conditions: ${CONDITIONS[*]}"
echo "  audit rates: ${AUDIT_RATES[*]}"
echo "  bad service payoffs: ${BAD_SERVICE_PAYOFFS[*]}"
echo "  seeds: ${SEEDS[*]}"
echo "  env: ${ENV_NAME}"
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
      experiments/full_game/scales/N50/e6_robustness/slurm/run_plot.sh
  )
  echo "plot dependency afterok:${dep_ids} -> ${plot_msg}"
fi
