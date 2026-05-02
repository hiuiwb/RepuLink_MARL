# N50 E5 Endorsement Accountability Results

Status: completed and aggregated on 2026-05-01.

This endorsement-game run fixes provider quality and truthful reporting.
Only endorsement selection is strategic; SR is intentionally inactive.
The clean ablation uses Forward, BEPP, BERP, and BEPP+BERP.

Selected parameters:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- steps: `20000`
- rollout: `256`
- horizon: `50`
- reward routing: `head_split`
- `gamma_pen=0.10`
- `penalty_budget=0.20`
- `max_loss_fraction=none`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`
- tag prefix: `e5_clean_N50_endorse_`

Training root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train`

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e5_endorsement_accountability`

## Late-Window Summary

| condition | honest endorse | neg reports | neg channel | pi chain | rho | endorse vol | rep gap | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Forward | 0.5372 | 8.9548 | 4.7517 | 0.0000 | 0.0000 | 19.2047 | 0.0341 | 5 |
| BEPP | 0.6834 | 5.9859 | 2.9933 | 0.0038 | 0.0000 | 18.6801 | 0.0378 | 5 |
| BERP | 0.9121 | 1.4150 | 0.8178 | 0.0000 | 0.0903 | 15.9445 | 0.0070 | 5 |
| BEPP+BERP | 0.9194 | 1.3182 | 0.7640 | 0.0013 | 0.0913 | 16.2277 | 0.0071 | 5 |

## Time-To-Threshold

| condition | honest endorse >= 0.80 | honest endorse >= 0.90 | neg reports <= 2.0 | neg channel <= 1.0 |
| --- | --- | --- | --- | --- |
| Forward |  |  |  |  |
| BEPP |  |  |  |  |
| BERP | 12288 | 17408 | 16384 | 17152 |
| BEPP+BERP | 12032 | 16896 | 16128 | 16896 |

## Interpretation

BEPP is active and meaningful: compared with Forward, it raises honest endorsement from 0.5372 to 0.6834 and reduces negative reports from 8.9548 to 5.9859. This supports the claim that BEPP provides downside accountability for endorsing bad providers.

BERP is the main positive endorsement-selection signal: it raises honest endorsement to 0.9121 and reduces negative reports to 1.4150. This confirms that positive reward propagation is necessary for strong endorsement learning.

BEPP+BERP is the best overall condition. It slightly improves over BERP alone in both honest endorsement (0.9194 vs. 0.9121) and negative reports (1.3182 vs. 1.4150), and reaches all thresholds earlier. The endorsement-game conclusion should therefore be: BERP drives positive selection, while BEPP adds accountability and marginally improves the combined mechanism.

## Runtime

- Test job: `897707`, completed.
- Training jobs: `897710`--`897729`, completed.
- Plot job: `897730`, completed.
- Training wall time per seed-condition was about 85--101 seconds on the `amd` partition with 4 CPUs and 12G requested memory.
- Plot wall time was 14 seconds with 1 CPU and 6G requested memory.

## Artifacts

- `raw_combined.csv`
- `seed_level.csv`
- `summary.csv`
- `trajectory_mean_std.csv`
- `time_to_thresholds.csv`
- `job_manifest.csv`
- `runtime_summary.csv`
- one metric per figure under `figures/`
