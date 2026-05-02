#!/bin/bash
# Submit the N50 E5 BEPP budget/cap diagnostic sweep.

set -euo pipefail

SEEDS=(${SEEDS:-0 1 2 3 4})
GAMMAS=(${GAMMAS:-0.10 0.30})
BUDGETS=(${BUDGETS:-0.05 0.10 0.20 none})
CAPS=(${CAPS:-0.25 0.50 none})
ENV_NAME="${ENV_NAME:-er_N50_p0.1}"
STEPS="${STEPS:-20000}"
ROLLOUT="${ROLLOUT:-256}"
HORIZON="${HORIZON:-50}"
REWARD_ROUTING="${REWARD_ROUTING:-head_split}"
TRAIN_OUT_DIR="${TRAIN_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}"
ANALYSIS_OUT_DIR="${ANALYSIS_OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e5_bepp_budget_cap_diagnostic}"
SUBMIT_PLOT="${SUBMIT_PLOT:-1}"
TRAIN_DEPENDENCY="${TRAIN_DEPENDENCY:-}"

SBATCH_ARGS=()
if [[ -n "$TRAIN_DEPENDENCY" ]]; then
  SBATCH_ARGS+=(--dependency="$TRAIN_DEPENDENCY")
fi

mkdir -p "$ANALYSIS_OUT_DIR"
MANIFEST="$ANALYSIS_OUT_DIR/job_manifest.csv"
printf "job_id,gamma_pen,condition,penalty_budget,max_loss_fraction,seed,tag,env,reward_routing,steps,rollout,horizon,train_out_dir,analysis_out_dir,partition,requested_time,requested_mem,requested_cpus,submitted_at\n" > "$MANIFEST"

label_value() {
  local value="$1"
  value="${value//./p}"
  echo "$value"
}

condition_for_gamma() {
  local gamma="$1"
  case "$gamma" in
    0.10|0.1) echo "bepp_g0p10" ;;
    0.30|0.3) echo "bepp_g0p30" ;;
    *)
      echo "unsupported gamma=$gamma" >&2
      exit 2
      ;;
  esac
}

job_ids=()
count=0
for seed in "${SEEDS[@]}"; do
  for gamma in "${GAMMAS[@]}"; do
    condition="$(condition_for_gamma "$gamma")"
    gamma_label="$(label_value "$gamma")"
    for budget in "${BUDGETS[@]}"; do
      budget_label="$(label_value "$budget")"
      for cap in "${CAPS[@]}"; do
        cap_label="$(label_value "$cap")"
        env_label="${ENV_NAME//./p}"
        tag="e5b_N50_bepp_budget_cap_${env_label}_g${gamma_label}_b${budget_label}_c${cap_label}_s${seed}"
        job_msg=$(
          CONDITION="$condition" \
          SEED="$seed" \
          ENV_NAME="$ENV_NAME" \
          STEPS="$STEPS" \
          ROLLOUT="$ROLLOUT" \
          HORIZON="$HORIZON" \
          REWARD_ROUTING="$REWARD_ROUTING" \
          PENALTY_BUDGET="$budget" \
          MAX_LOSS_FRACTION="$cap" \
          TAG="$tag" \
          OUT_DIR="$TRAIN_OUT_DIR" \
            sbatch "${SBATCH_ARGS[@]}" experiments/endorsement_game/scales/N50/e5_endorsement_accountability/slurm/run_variant.sh
        )
        job_id=$(awk '{print $4}' <<< "$job_msg")
        job_ids+=("$job_id")
        submitted_at=$(date -Iseconds)
        printf "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,amd,02:30:00,12G,4,%s\n" \
          "$job_id" "$gamma" "$condition" "$budget" "$cap" "$seed" "$tag" \
          "$ENV_NAME" "$REWARD_ROUTING" "$STEPS" "$ROLLOUT" "$HORIZON" \
          "$TRAIN_OUT_DIR" "$ANALYSIS_OUT_DIR" "$submitted_at" >> "$MANIFEST"
        echo "gamma=${gamma} budget=${budget} cap=${cap} seed=${seed} -> ${job_msg}"
        count=$((count + 1))
      done
    done
  done
done

echo "submitted ${count} N50 E5 BEPP budget/cap diagnostic jobs"
echo "  gammas: ${GAMMAS[*]}"
echo "  budgets: ${BUDGETS[*]}"
echo "  caps: ${CAPS[*]}"
echo "  seeds: ${SEEDS[*]}"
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
      experiments/endorsement_game/scales/N50/e5_bepp_budget_cap_diagnostic/slurm/run_plot.sh
  )
  echo "plot dependency afterok:${dep_ids} -> ${plot_msg}"
fi
