# Official RepuLink-SR Experiment Plan

Status: active plan.

This plan restarts the experiment campaign from the finalized model and the new
`experiments/` package. The old `evaluation/` directory is now archival only.

## Final Model Assumptions

- Reporting reliability:
  `q_i = q_min + (1 - q_min) exp(-eta m_i / (a_i + c))`.
- Trustworthiness:
  `T = QF + (I_N - Q)U`.
- Negative BEPP channel:
  `omega_i^- = R_i q_i`.
- Positive BERP channel:
  `omega_i^+ = R_i q_i 1{q_i >= tau_B}`.
- Default SR mode:
  `downweight_penalty`.
- Default BERP threshold:
  `tau_B = 0.7`.

## Official Roots

All new runs should write outside the old `marl_full` scratch root and should
be separated by graph scale:

- training:
  `/scratch/ww3y23/repulink_runs/official_20260430/scales/<scale>/train`
- analysis:
  `/scratch/ww3y23/repulink_runs/official_20260430/scales/<scale>/analysis`
- Slurm logs:
  `/scratch/ww3y23/repulink_runs/slurm_logs`

Repo-local experiment scripts are likewise organized by scale, e.g.,
`experiments/full_game/scales/N50/e1_5way_ablation`.

## Default Configuration

Unless explicitly varied:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- total steps: `20000`
- rollout: `256`
- horizon: `50`
- bad service payoff: `0.01`
- good service payoff: `0.0`
- audit rate: `0.25`
- audit eta: `3.0`
- rater penalty: `0.05`
- reward routing: `head_split`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`

For the full tunable parameter space and selection protocol, see
`experiments/PARAMETERS.md`. For the default metrics recorded by each official
run, see `experiments/METRICS.md`.

## Metrics

Every official run records the eight metric blocks defined in
`experiments/METRICS.md`: service behavior, reporting behavior, SR reliability,
BEPP accountability, BERP incentives, endorsement dynamics, reputation quality,
and learning/runtime/scalability.

Primary behavior metrics:

- bad service rate;
- dishonest rating rate;
- honest endorsement rate;
- total endorsement volume;
- mean reporting reliability.

Mechanism diagnostics:

- rater penalty `psi`;
- BEPP chain penalty `pi`;
- BERP reward `rho`;
- penalty budget usage and clipping;
- learning stability across seeds.

## E0. Validation

Goal: verify that copied code under `experiments/` is runnable and matches the
paper semantics.

Run:

- `experiments/full_game/tests`
- `experiments/service_game/tests`
- `experiments/reporting_game/tests`
- `experiments/reporting_accountability_game/tests`

Acceptance:

- all tests pass under the `repulink` conda environment;
- no import reaches into `evaluation.marl_full`;
- smoke runs write to the official scratch root.

## E1. Main Full-Game Five-Way Ablation

Goal: main paper comparison showing why each component is needed.

Conditions:

- `forward`: Forward Only, no SR, no BEPP, no BERP;
- `bepp`: BEPP only, no SR;
- `berp`: BERP only, no SR;
- `bepp_berp`: BEPP+BERP, no SR;
- `repulink`: RepuLink, i.e., BEPP+BERP+SR.

Expected interpretation:

- forward cannot control strategic service or reporting;
- BEPP isolates negative accountability;
- BERP isolates positive reward propagation;
- BEPP+BERP shows the backward propagation mechanisms without SR;
- RepuLink shows the complete mechanism with BEPP, BERP, and SR.

Outputs:

- late-window summary table;
- seed-level CSV;
- trajectories for bad service, dishonest reporting, endorsement quality, and
  reporting reliability;
- signal plots for `psi`, `pi`, and `rho`.

## E2. Reporting Accountability Game

Goal: isolate the strategic-reporting module.

Conditions:

- no SR;
- downweight only;
- downweight plus rater penalty.

Sweeps:

- audit rate: `0.05 0.10 0.25 0.50`;
- rater penalty: `0.00 0.01 0.05`;
- audit eta: `1.0 3.0 5.0` if needed.

Expected interpretation:

- downweighting protects propagation but may not create truthful incentives;
- downweight plus penalty makes truthful reporting stable.

## E3. BERP Positive-Gate Threshold Sweep

Goal: justify the default positive-report reliability gate
`tau_B = 0.7` in
`omega_i^+ = R_i q_i 1{q_i >= tau_B}`.

Conditions:

- `berp_sr`: BERP+SR, retained as a diagnostic comparison;
- `repulink`: full RepuLink, used for paper-facing threshold trajectories.

Sweep:

- `tau_B`: `0.6 0.7 0.8 0.9`.

Expected interpretation:

- low `tau_B` may admit positive reward signals too early;
- high `tau_B` may delay useful positive incentives;
- `tau_B=0.7` should be a robust default in the stable high-performance
  region.

## E4. Service Game / BEPP

Goal: isolate negative service accountability.

Conditions:

- forward;
- BERP only;
- BEPP only;
- BEPP+BERP.

Sweeps:

- bad service payoff: `0.005 0.01 0.02`;
- BEPP discount/sensitivity only if needed for robustness.

Expected interpretation:

- BEPP suppresses bad service when negative evidence is reliable;
- BERP alone should not be treated as a substitute for negative
  accountability;
- this service-game run uses truthful feedback, while strategic-reporting
  stress is handled by full-game robustness runs.

## E5. Endorsement Accountability Game

Goal: isolate endorsement selection and BEPP accountability with fixed provider
quality and truthful reports.

Conditions:

- forward;
- BEPP only;
- BERP only;
- BEPP+BERP.

Selected formal parameters:

- `gamma_pen=0.10`;
- `penalty_budget=0.20`;
- `max_loss_fraction=none`;
- `tau_B=0.7`.

Expected interpretation:

- BEPP reduces endorsement toward bad providers and provides downside
  accountability, but remains weaker than a positive selection incentive;
- BERP rewards endorsements toward good providers and drives the main
  endorsement-selection improvement;
- BEPP+BERP combines positive selection with downside accountability and is the
  paper-facing endorsement-game mechanism.

Completed diagnostic:

- `e5_bepp_budget_cap_diagnostic` was retained as an internal diagnostic;
- it showed that relaxing the stabilizers improves BEPP, but BEPP remains
  primarily an accountability term rather than a standalone positive
  endorsement-selection incentive;
- the clean formal E5 run therefore uses the four-condition ablation above.

## E6. Robustness

Goal: show the main result is stable beyond one configuration.

Vary:

- audit rate: `0.05 0.10 0.25 0.50`;
- bad service payoff: `0.005 0.01 0.02`;
- graph family/density: ER first, then selected supported alternatives;
- scale: `N=50`, then larger supported sizes.

Initial N50 conditions:

- forward;
- BEPP+BERP without SR;
- RepuLink.

Expected interpretation:

- full+SR degrades gracefully as audit weakens;
- the qualitative ordering from E1 remains stable.

## E7. Scalability

Goal: measure runtime and memory as graph size increases.

Vary:

- scale: `N=50`, then larger supported sizes such as `N=100` and `N=200`;
- keep the main mechanism set small, usually `forward` and `repulink`, unless
  a specific module-level scalability question is being tested.

Expected interpretation:

- training and aggregation resource use should be recorded for each scale;
- paper-facing scalability figures should use lightweight scalar logs only.

## E8. Paper Artifacts

For every official run:

- preserve raw seed CSVs;
- preserve `seed_level.csv`, `summary.csv`, and `trajectory_mean_std.csv`;
- preserve `job_manifest.csv`, `runtime_sacct_raw.txt` when available, and
  `runtime_summary.csv` for requested/observed runtime resources;
- preserve figures as `.png` and `.pdf`;
- record Slurm job IDs and exact command environments;
- write or update a result note under `experiments/`;
- mark failed or diagnostic runs explicitly as non-paper evidence.

Plotting standard:

- use `experiments.common.plot_style`;
- figure size `(7, 5)`;
- font size `16`;
- bold labels, ticks, legends, and titles;
- full rectangular border;
- one chart per figure file; do not combine multiple subplots into one image;
- annotate special points when they are needed for interpretation, such as the
  selected `tau_B`, best robust setting, or sharp audit-rate transition.

Planned paper artifacts:

- main 5-way ablation table;
- main full-game trajectory figure;
- reporting accountability audit-rate figure;
- BERP gate sensitivity figure;
- BEPP service-accountability figure;
- endorsement-accountability figure;
- robustness or scalability table.
