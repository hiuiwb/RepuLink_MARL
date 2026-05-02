# N50 E2 Reporting-Accountability SR Ablation Results

Status: submitted.

Training root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train`

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e2_sr_ablation`

Conditions:

- `no_sr`: no reporting reliability filter and no rater penalty.
- `downweight`: reliability-adjusted trustworthiness only.
- `downweight_penalty`: reliability-adjusted trustworthiness plus direct rater penalty.

Audit rates:

- `0.05`
- `0.10`
- `0.25`
- `0.50`

Submitted jobs:

- training: `897222` to `897281`
- aggregation/plotting: `897282`

The aggregation job depends on all 60 training jobs and will write:

- `job_manifest.csv`
- `runtime_sacct_raw.txt`
- `runtime_summary.csv`
- `seed_level.csv`
- `summary.csv`
- `trajectory_mean_std.csv`
- per-metric figures under `figures/`
