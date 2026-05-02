#!/bin/bash
#SBATCH --job-name=rep_e6_rob_plot
#SBATCH --partition=amd
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=6G
#SBATCH --output=/scratch/ww3y23/repulink_runs/slurm_logs/%x_%j.out
#SBATCH --error=/scratch/ww3y23/repulink_runs/slurm_logs/%x_%j.err

set -euo pipefail
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/${USER}_matplotlib_${SLURM_JOB_ID:-repulink}}"
source /scratch/ww3y23/miniconda3/bin/activate repulink
cd /iridisfs/home/ww3y23/repos/Repulink

OUT_DIR="${OUT_DIR:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e6_robustness}"
mkdir -p "$OUT_DIR"

if [[ -n "${TRAIN_JOB_IDS:-}" ]] && command -v sacct >/dev/null 2>&1; then
  sacct -P -n -j "$TRAIN_JOB_IDS" \
    --format=JobID,JobName,State,Elapsed,ElapsedRaw,MaxRSS,ReqMem,AllocCPUS,NNodes,ExitCode \
    > "$OUT_DIR/runtime_sacct_raw.txt" || true
fi

python -m experiments.full_game.scales.N50.e6_robustness.plot_results \
  --results-root "${RESULTS_ROOT:-/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train}" \
  --late-frac "${LATE_FRAC:-0.2}" \
  --tag-prefix "${TAG_PREFIX:-e6_N50_robust_}" \
  --job-manifest "${JOB_MANIFEST:-$OUT_DIR/job_manifest.csv}" \
  --runtime-sacct "${RUNTIME_SACCT:-$OUT_DIR/runtime_sacct_raw.txt}" \
  --out-dir "$OUT_DIR"
