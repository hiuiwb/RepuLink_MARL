#!/bin/bash
# Submit the official E7 full-game scalability sweep.

set -euo pipefail

SCALES=(${SCALES:-N50 N200 N500})
SEEDS=(${SEEDS:-0 1 2 3 4})
CONDITIONS=(${CONDITIONS:-forward bepp_berp repulink})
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
ANALYSIS_OUT_DIR="${ANALYSIS_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/scalability/e7_scalability}"
SUBMIT_PLOT="${SUBMIT_PLOT:-1}"
TRAIN_DEPENDENCY="${TRAIN_DEPENDENCY:-}"

SBATCH_ARGS=()
if [[ -n "$TRAIN_DEPENDENCY" ]]; then
  SBATCH_ARGS+=(--dependency="$TRAIN_DEPENDENCY")
fi

scale_env() {
  local scale="$1"
  case "$scale" in
    N50) echo "er_N50_p0.1" ;;
    N200) echo "er_N200_p0.1" ;;
    N500) echo "er_N500_p0.1" ;;
    *) echo "unknown SCALE=$scale" >&2; exit 2 ;;
  esac
}

scale_cpus() {
  local scale="$1"
  case "$scale" in
    N50) echo "4" ;;
    N200) echo "8" ;;
    N500) echo "8" ;;
    *) echo "8" ;;
  esac
}

scale_mem() {
  local scale="$1"
  case "$scale" in
    N50) echo "12G" ;;
    N200) echo "24G" ;;
    N500) echo "48G" ;;
    *) echo "24G" ;;
  esac
}

scale_time() {
  local scale="$1"
  case "$scale" in
    N50) echo "02:30:00" ;;
    N200) echo "04:00:00" ;;
    N500) echo "08:00:00" ;;
    *) echo "04:00:00" ;;
  esac
}

label_value() {
  local value="$1"
  echo "${value//./p}"
}

mkdir -p "$ANALYSIS_OUT_DIR"
MANIFEST="$ANALYSIS_OUT_DIR/job_manifest.csv"
printf "job_id,scale,n,condition,seed,tag,env,bad_service_payoff,audit_rate,rater_penalty,audit_eta,berp_positive_source,berp_q_threshold,reward_routing,steps,rollout,horizon,train_out_dir,analysis_out_dir,partition,requested_time,requested_mem,requested_cpus,submitted_at\n" > "$MANIFEST"

job_ids=()
count=0
for scale in "${SCALES[@]}"; do
  env_name="$(scale_env "$scale")"
  n_value="${scale#N}"
  train_out_dir="/scratch/ww3y23/repulink_runs/official_20260430/scales/${scale}/train"
  cpus="$(scale_cpus "$scale")"
  mem="$(scale_mem "$scale")"
  time_limit="$(scale_time "$scale")"
  for seed in "${SEEDS[@]}"; do
    for condition in "${CONDITIONS[@]}"; do
      env_label="$(label_value "$env_name")"
      payoff_label="$(label_value "$BAD_SERVICE_PAYOFF")"
      audit_label="$(label_value "$AUDIT_RATE")"
      source_label="$(label_value "$BERP_POSITIVE_SOURCE")"
      thresh_label="$(label_value "$BERP_Q_THRESHOLD")"
      tag="e7_${scale}_scale_${source_label}_tau${thresh_label}_${env_label}_p${payoff_label}_ar${audit_label}_${condition}_s${seed}"
      job_msg=$(
        SCALE="$scale" \
        CONDITION="$condition" \
        SEED="$seed" \
        ENV_NAME="$env_name" \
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
        OUT_DIR="$train_out_dir" \
          sbatch "${SBATCH_ARGS[@]}" \
            --job-name="rep_e7_${scale}_${condition}" \
            --cpus-per-task="$cpus" \
            --mem="$mem" \
            --time="$time_limit" \
            experiments/full_game/scales/e7_scalability/slurm/run_variant.sh
      )
      job_id=$(awk '{print $4}' <<< "$job_msg")
      job_ids+=("$job_id")
      submitted_at=$(date -Iseconds)
      printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,amd,%s,%s,%s,%s\n" \
        "$job_id" "$scale" "$n_value" "$condition" "$seed" "$tag" "$env_name" \
        "$BAD_SERVICE_PAYOFF" "$AUDIT_RATE" "$RATER_PENALTY" "$AUDIT_ETA" \
        "$BERP_POSITIVE_SOURCE" "$BERP_Q_THRESHOLD" "$REWARD_ROUTING" "$STEPS" \
        "$ROLLOUT" "$HORIZON" "$train_out_dir" "$ANALYSIS_OUT_DIR" "$time_limit" \
        "$mem" "$cpus" "$submitted_at" >> "$MANIFEST"
      echo "scale=${scale} condition=${condition} seed=${seed} -> ${job_msg}"
      count=$((count + 1))
    done
  done
done

echo "submitted ${count} official E7 scalability jobs"
echo "  scales: ${SCALES[*]}"
echo "  conditions: ${CONDITIONS[*]}"
echo "  seeds: ${SEEDS[*]}"
echo "  analysis out dir: ${ANALYSIS_OUT_DIR}"
echo "  job manifest: ${MANIFEST}"

if [[ "$SUBMIT_PLOT" == "1" ]]; then
  dep_ids=$(IFS=:; echo "${job_ids[*]}")
  job_ids_csv=$(IFS=,; echo "${job_ids[*]}")
  plot_msg=$(
    OUT_DIR="$ANALYSIS_OUT_DIR" \
    JOB_MANIFEST="$MANIFEST" \
    TRAIN_JOB_IDS="$job_ids_csv" \
      sbatch --dependency="afterok:${dep_ids}" \
      experiments/full_game/scales/e7_scalability/slurm/run_plot.sh
  )
  echo "plot dependency afterok:${dep_ids} -> ${plot_msg}"
fi
