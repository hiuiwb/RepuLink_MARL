#!/bin/bash
# Submit the official N50 E4 BEPP service-accountability sweep.

set -euo pipefail

SEEDS=(${SEEDS:-0 1 2 3 4})
CONDITIONS=(${CONDITIONS:-forward berp bepp bepp_berp})
BAD_SERVICE_PAYOFFS=(${BAD_SERVICE_PAYOFFS:-0.005 0.01 0.02})
ENV_NAME="${ENV_NAME:-er_N50_p0.1}"
GOOD_SERVICE_PAYOFF="${GOOD_SERVICE_PAYOFF:-0.0}"
BERP_POSITIVE_SOURCE="${BERP_POSITIVE_SOURCE:-high_q}"
BERP_Q_THRESHOLD="${BERP_Q_THRESHOLD:-0.7}"
STEPS="${STEPS:-20000}"
ROLLOUT="${ROLLOUT:-256}"
HORIZON="${HORIZON:-50}"
REWARD_ROUTING="${REWARD_ROUTING:-head_split}"
TRAIN_OUT_DIR="${TRAIN_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}"
ANALYSIS_OUT_DIR="${ANALYSIS_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e4_bepp_service_accountability}"
SUBMIT_PLOT="${SUBMIT_PLOT:-1}"
TRAIN_DEPENDENCY="${TRAIN_DEPENDENCY:-}"

SBATCH_ARGS=()
if [[ -n "$TRAIN_DEPENDENCY" ]]; then
  SBATCH_ARGS+=(--dependency="$TRAIN_DEPENDENCY")
fi

mkdir -p "$ANALYSIS_OUT_DIR"
MANIFEST="$ANALYSIS_OUT_DIR/job_manifest.csv"
printf "job_id,condition,seed,tag,env,bad_service_payoff,good_service_payoff,berp_positive_source,berp_q_threshold,reward_routing,steps,rollout,horizon,train_out_dir,analysis_out_dir,partition,requested_time,requested_mem,requested_cpus,submitted_at\n" > "$MANIFEST"

job_ids=()
count=0
for payoff in "${BAD_SERVICE_PAYOFFS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for condition in "${CONDITIONS[@]}"; do
      env_label="${ENV_NAME//./p}"
      payoff_label="${payoff//./p}"
      source_label="${BERP_POSITIVE_SOURCE//./p}"
      thresh_label="${BERP_Q_THRESHOLD//./p}"
      tag="e4_N50_beppsvc_${source_label}_tau${thresh_label}_${env_label}_p${payoff_label}_${condition}_s${seed}"
      job_msg=$(
        CONDITION="$condition" \
        SEED="$seed" \
        ENV_NAME="$ENV_NAME" \
        BAD_SERVICE_PAYOFF="$payoff" \
        GOOD_SERVICE_PAYOFF="$GOOD_SERVICE_PAYOFF" \
        BERP_POSITIVE_SOURCE="$BERP_POSITIVE_SOURCE" \
        BERP_Q_THRESHOLD="$BERP_Q_THRESHOLD" \
        STEPS="$STEPS" \
        ROLLOUT="$ROLLOUT" \
        HORIZON="$HORIZON" \
        REWARD_ROUTING="$REWARD_ROUTING" \
        TAG="$tag" \
        OUT_DIR="$TRAIN_OUT_DIR" \
          sbatch "${SBATCH_ARGS[@]}" experiments/service_game/scales/N50/e4_bepp_service_accountability/slurm/run_variant.sh
      )
      job_id=$(awk '{print $4}' <<< "$job_msg")
      job_ids+=("$job_id")
      submitted_at=$(date -Iseconds)
      printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,amd,02:30:00,12G,4,%s\n" \
        "$job_id" "$condition" "$seed" "$tag" "$ENV_NAME" "$payoff" \
        "$GOOD_SERVICE_PAYOFF" "$BERP_POSITIVE_SOURCE" "$BERP_Q_THRESHOLD" \
        "$REWARD_ROUTING" "$STEPS" "$ROLLOUT" "$HORIZON" \
        "$TRAIN_OUT_DIR" "$ANALYSIS_OUT_DIR" "$submitted_at" >> "$MANIFEST"
      echo "payoff=${payoff} condition=${condition} seed=${seed} env=${ENV_NAME} -> ${job_msg}"
      count=$((count + 1))
    done
  done
done

echo "submitted ${count} official N50 E4 BEPP service-accountability jobs"
echo "  conditions: ${CONDITIONS[*]}"
echo "  bad-service payoffs: ${BAD_SERVICE_PAYOFFS[*]}"
echo "  seeds: ${SEEDS[*]}"
echo "  env: ${ENV_NAME}"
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
      experiments/service_game/scales/N50/e4_bepp_service_accountability/slurm/run_plot.sh
  )
  echo "plot dependency afterok:${dep_ids} -> ${plot_msg}"
fi

