# Tunable Parameters and Selection Protocol

Status: active.

This file defines the official tunable parameter space. The main paper results
must use parameters selected through this protocol, not ad hoc values chosen
after inspecting a target result.

Current locked BEPP defaults are promoted from the E5 endorsement-accountability
diagnostic: `gamma_pen=0.10`, `penalty_budget=0.20`, and
`max_loss_fraction=None`.

## Parameter Classes

### Model and Mechanism Parameters

| parameter | meaning | default | candidate values / range | role |
|---|---|---:|---|---|
| `mechanism` | reputation mechanism | `full` | `forward`, `bepp`, `berp`, `full` | ablation, not optimized |
| `report_reliability_mode` | SR mode | `downweight_penalty` | `none`, `downweight`, `downweight_penalty` | ablation |
| `gamma_pen` | BEPP propagation discount | `0.10` | `0.03`, `0.10`, `0.30` | selected by E5 |
| `gamma_rew` | BERP propagation discount | `0.1` | `0.05`, `0.1`, `0.2` | tune |
| `beta` | negative-feedback penalty sensitivity | `0.1` | `0.03`, `0.1`, `0.3` | tune if BEPP weak/unstable |
| `lambda_` | positive-feedback reward sensitivity | `0.3` | `0.1`, `0.3`, `0.5` | tune if BERP weak/unstable |
| `penalty_budget` | cap on BEPP penalty mass | `0.20` | `0.05`, `0.10`, `0.20`, `None` | selected by E5 |
| `max_loss_fraction` | per-node penalty safety cap | `None` | `0.25`, `0.50`, `None` | selected by E5 |
| `rater_penalty` | direct SR rater penalty `lambda_F` | `0.05` | `0.00`, `0.01`, `0.03`, `0.05`, `0.10` | tune |
| `audit_rate` | probability a report is audited | `0.25` | `0.05`, `0.10`, `0.25`, `0.50`, `1.00` | robustness and tune |
| `audit_eta` | q sensitivity to audit mismatches | `3.0` | `1.0`, `3.0`, `5.0` | tune |
| `min_report_reliability` | lower bound `q_min` | `0.05` | `0.01`, `0.05`, `0.10` | tune only if needed |
| `berp_positive_source` | positive BERP evidence source | `high_q` | `reported`, `audited_positive`, `high_q` | ablation/diagnostic |
| `berp_q_threshold` | BERP reliability gate `tau_B` | `0.7` | `0.6`, `0.7`, `0.8`, `0.9` | tune |
| `berp_state_mode` | BERP diagnostic routing | `full` | `full`, `rho_only`, `e_update_only` | diagnostic, not official |
| `mu_pen0`, `mu_rew0` | legacy direct self terms | `0.0` | keep `0.0` | deprecated diagnostic only |

### Game and Incentive Parameters

| parameter | meaning | default | candidate values / range | role |
|---|---|---:|---|---|
| `game` | enabled strategic heads | by folder | `full_game`, `service_game`, `reporting_game`, `reporting_accountability_game` | experiment design |
| `bad_service_payoff` | payoff for bad service | `0.01` | `0.005`, `0.01`, `0.02` | robustness |
| `good_service_payoff` | payoff for good service | `0.0` | usually `0.0`; optional positive values | robustness if needed |
| `edge_cost` | endorsement/action cost | `0.005` | `0.001`, `0.005`, `0.01` | tune only if endorsement volume is unrealistic |
| `reward_scale` | reputation-change reward scale | `10.0` | `5.0`, `10.0`, `20.0` | tune if learning unstable |
| `reward_routing` | PPO reward routing | `head_split` | `total`, `head_split` | ablation/diagnostic |
| `exogenous_service` | service behavior scripted externally | `False` | `False`, `True` | diagnostic |

### Graph and Scenario Parameters

| parameter | meaning | default | candidate values / range | role |
|---|---|---:|---|---|
| `env` | graph scenario string | `er_N50_p0.1` | ER, BA, SBM, WS encoded strings | robustness |
| `N` | number of nodes | `50` | `50`, `100`, larger if runtime allows | scale |
| ER `p` | ER edge probability | `0.1` | `0.05`, `0.1`, `0.2` | robustness |
| BA `m` | BA attachment count | `4` | `2`, `4`, `6` | robustness |
| SBM `p_in`, `p_out` | community graph probabilities | `0.15`, `0.02` | selected sparse/dense cases | robustness |
| WS `k`, `beta` | small-world graph parameters | `6`, `0.1` | selected cases | robustness |
| `flip_fraction` | fraction of adversarial quality flips | `0.0` | `0.0`, `0.1`, `0.2` | stress test |
| `seed` | random seed | `0..4` | at least five seeds for official runs | replication |

### Training Parameters

| parameter | meaning | default | candidate values / range | role |
|---|---|---:|---|---|
| `total_steps` | PPO environment steps | `20000` | `10000`, `20000`, `40000` | budget/stability |
| `rollout` | rollout length | `256` | `128`, `256`, `512` | tune if unstable |
| `horizon` | episode horizon | `50` | `25`, `50`, `100` | robustness if needed |
| `policy_arch` | policy architecture | `shared` | `shared`, `separate_actor` | diagnostic |
| `policy_hidden` | hidden width | `128` | `64`, `128`, `256` | tune if learning unstable |
| `ppo_lr` | PPO learning rate | `3e-4` | `1e-4`, `3e-4`, `1e-3` | tune if learning unstable |
| `ppo_gamma` | PPO reward discount | `0.99` | `0.95`, `0.99` | tune if needed |
| `ppo_gae_lambda` | GAE lambda | `0.95` | `0.90`, `0.95`, `0.98` | tune if needed |
| `ppo_clip_eps` | PPO clipping epsilon | `0.2` | `0.1`, `0.2`, `0.3` | tune if unstable |
| `ppo_epochs` | PPO epochs per rollout | `4` | `2`, `4`, `8` | tune if unstable |
| `ppo_minibatches` | minibatches per rollout | `4` | `2`, `4`, `8` | tune if unstable |
| `ppo_entropy_start` | initial entropy coefficient | `0.01` | `0.005`, `0.01`, `0.02` | tune if exploration weak |
| `ppo_entropy_end` | final entropy coefficient | `0.001` | `0.0005`, `0.001`, `0.005` | tune if exploration weak |
| `ppo_value_coef` | value loss weight | `0.5` | keep default unless unstable | training only |
| `ppo_max_grad_norm` | gradient clipping | `0.5` | `0.5`, `1.0` | training only |

## Selection Protocol

Use a staged protocol so parameter tuning does not contaminate the final
comparisons.

1. **Sanity check.** Run smoke tests and short training for each game. Reject any
   configuration with NaNs, invalid stochastic matrices, or reputation vectors
   outside the non-negative simplex.
2. **Coarse search.** Use small sweeps or Latin-hypercube samples over the most
   important mechanism parameters: `gamma_pen`, `gamma_rew`, `penalty_budget`,
   `rater_penalty`, `audit_eta`, and `berp_q_threshold`. Use 2--3 seeds and
   shorter budgets when screening.
3. **Successive halving.** Promote promising settings from short runs to full
   `20000`-step runs. Drop settings with high variance, large penalty clipping,
   or collapse in reporting reliability.
4. **Robust threshold choice.** Prefer stable middle values over a one-seed
   numerical optimum. For example, `tau_B=0.7` is retained because it is robust
   across BERP and full mechanisms.
5. **Lock defaults.** Once selected, freeze the default parameter set before
   running E1 main ablations. Later experiments vary only the parameter named by
   that experiment.
6. **Confirm with official seeds.** Final reported settings use at least seeds
   `0 1 2 3 4`; add more seeds only for noisy comparisons.

## Ranking Objective

Raw metrics must always be reported. A scalar objective may be used only for
screening:

```text
J = 0.35 * (1 - bad_service_rate)
  + 0.30 * (1 - dishonest_rating_rate)
  + 0.20 * honest_endorse_rate
  + 0.15 * mean_report_reliability
  - 0.05 * penalty_clip_rate
```

Tie-breakers:

- lower standard deviation across seeds;
- lower penalty clipping;
- smaller direct rater penalty if performance is statistically tied;
- simpler/middle threshold values, especially for `tau_B`.

## Data Retention

Every official experiment must preserve:

- the eight metric blocks defined in `experiments/METRICS.md`;
- `seed_level.csv`: one row per seed and condition;
- `summary.csv`: mean/std over seeds and late-window metrics;
- `trajectory_mean_std.csv`: per-step or per-iteration mean/std trajectories;
- `job_manifest.csv`: condition, seed, tag, Slurm job id, requested partition,
  CPUs, memory, time limit, and command-level parameters;
- `runtime_sacct_raw.txt`: raw Slurm accounting output when available;
- `runtime_summary.csv`: requested and observed runtime resources, including
  state, elapsed time, elapsed seconds, requested memory, maximum RSS, allocated
  CPUs, node count, and exit code when Slurm accounting provides them;
- raw training CSVs under the official training root;
- `config.txt` or `config_seed*.txt` for every run;
- `results.md` with job IDs, exact command, interpretation, and status.

Archived or failed runs must be marked as diagnostic/non-paper evidence.

## Plotting Standard

All official plots should use `experiments.common.plot_style`.

Required style:

- frame size `(7, 5)`;
- font size `16`;
- bold labels, ticks, legends, and titles;
- full rectangular border on all four sides;
- high-resolution export at `300` DPI;
- both `.png` and `.pdf` when used in the paper.
- one chart per file; avoid multi-panel/subplot figures in the official result
  directory unless a paper layout explicitly requires a composite later.

Special points should be annotated when they are interpretation-critical, for
example:

- selected `tau_B`;
- best robust parameter setting;
- phase transition / collapse point;
- statistically tied best settings;
- sharp changes in audit-rate sensitivity.
