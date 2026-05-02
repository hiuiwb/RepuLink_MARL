# Official Metric Schema

Status: active.

All official experiments should record the following eight metric blocks by
default. These are scalar or low-cost trajectory metrics, so they can be kept in
every seed CSV, `seed_level.csv`, `summary.csv`, and `trajectory_mean_std.csv`
without rerunning experiments for common analyses. Heavy matrix snapshots
(`T`, `E`, full reputation vectors per step, or per-edge channels) should remain
optional diagnostics because they become expensive at larger graph scales.

Recording a metric does not mean it should be plotted in every scenario. For
the full-game MARL ablation, paper-facing plots should focus on realized
behavior, reporting reliability where SR is enabled, endorsement quality, and
BEPP/BERP signal diagnostics. Reputation-ranking metrics such as AUC and
precision@top-k are intended for exogenous-quality or ranking experiments,
because in the full game agents may all learn good behavior and the latent
quality label is no longer the right target. Reward-head metrics are retained
as learning diagnostics, not as mechanism-performance plots.

## 1. Service Behavior

Purpose: verify whether the service-game incentives suppress bad service.

Required columns:

- `good_service_rate`
- `bad_service_rate`
- `service_good_action_rate`
- `mean_service_payoff`
- `mean_reward_service`

## 2. Reporting Behavior

Purpose: verify whether the reporting game creates truthful reporting.

Required columns:

- `truthful_rating_rate`
- `dishonest_rating_rate`
- `malicious_reporting_rate`
- `positive_reports_per_agent`
- `negative_reports_per_agent`
- `truthful_rating_action_rate`
- `mean_reward_rating`

## 3. Strategic-Reporting Reliability

Purpose: validate the SR module and audit-driven reliability update.

Required columns:

- `mean_report_reliability`
- `mean_report_reliability_good_quality`
- `mean_report_reliability_bad_quality`
- `mean_report_reliability_truthful_action`
- `mean_report_reliability_dishonest_action`
- `audit_reports_per_agent`
- `audit_mismatch_rate`

## 4. BEPP Negative Accountability

Purpose: show that reliable negative evidence creates backward endorsement
penalties.

Required columns:

- `mean_pi_chain`
- `mean_pi_self_raw`
- `mean_pi_chain_good_quality`
- `mean_pi_chain_bad_quality`
- `mean_neg_channel`
- `max_neg_channel`
- `penalty_mass_raw`
- `penalty_mass_used`
- `penalty_budget_used`
- `penalty_clip_rate`

## 5. BERP Positive Incentives

Purpose: show that reliable positive evidence creates backward endorsement
rewards without allowing low-reliability collusive reward creation.

Required columns:

- `mean_rho`
- `mean_rho_self`
- `mean_rho_good_quality`
- `mean_rho_bad_quality`
- `mean_pos_channel`
- `max_pos_channel`
- `mean_pos_berp_channel`
- `max_pos_berp_channel`

## 6. Endorsement Dynamics

Purpose: explain whether agents learn useful endorsement behavior and whether
the endorsement layer is stable.

Required columns:

- `honest_endorse_rate`
- `total_endorse_per_agent`
- `endorse_action_density`
- `endorsement_density`
- `endorsement_churn_rate`
- `mean_reward_endorse`

## 7. Reputation Quality and Matrix Validity

Purpose: verify that reputation ranks good nodes higher while preserving model
invariants.

Required columns:

- `R_good_mass`
- `R_bad_mass`
- `mean_R_good`
- `mean_R_bad`
- `reputation_gap`
- `reputation_auc_good`
- `precision_at_top_10pct`
- `precision_at_top_20pct`
- `reputation_entropy`
- `reputation_gini`
- `mean_alpha`
- `trust_min`
- `trust_max`
- `trust_row_sum_abs_error`

## 8. Learning, Reproducibility, and Scalability

Purpose: keep enough information to diagnose unstable learning and report
scalability.

Required training columns:

- `mean_reward`
- `policy_loss`
- `value_loss`
- `entropy`
- `kl_to_init`
- all command-level parameters written in each row
- per-seed `config_seed*.txt`

Required runtime artifacts:

- `job_manifest.csv`
- `runtime_requested.csv`
- `runtime_sacct_raw.txt` when Slurm accounting is available
- `runtime_sacct_parsed.csv` when Slurm accounting is available
- `runtime_summary.csv`

Required result artifacts:

- raw seed CSVs
- `raw_combined.csv`
- `seed_level.csv`
- `summary.csv`
- `trajectory_mean_std.csv`
- one figure per metric, exported as `.png` and `.pdf` for paper-facing plots
