# E7b Fixed-Degree Long-Budget Scalability

Status: submitted/running on 2026-05-01.

Goal: separate two effects observed in E7:

- graph scale, measured by `N`;
- graph density and training budget.

E7 used `er_N{N}_p0.1`, which increases the expected degree as `N` grows.
E7b fixes expected ER degree at approximately 5 by using `p ~= 5/(N-1)`,
then tests whether longer PPO budgets recover RepuLink behavior at larger
scales.

Scales:

- `N50`: `er_N50_p0.1`
- `N200`: `er_N200_p0.025`
- `N500`: `er_N500_p0.01`

Training budgets:

- `200000` steps
- `1000000` steps

Conditions:

- `forward`
- `bepp_berp`
- `repulink`

Seeds:

- `0 1 2 3 4`

Fixed settings:

- rollout: `256`
- horizon: `50`
- bad service payoff: `0.01`
- good service payoff: `0.0`
- audit rate: `0.25`
- rater penalty: `0.05`
- audit eta: `3.0`
- reward routing: `head_split`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`
- BEPP penalty discount: `0.10`
- BEPP penalty budget: `0.20`
- BEPP per-node loss cap: `none`

Resource plan:

- `N50`, 200k: 4 CPUs, 12G, 2 hours
- `N50`, 1000k: 4 CPUs, 12G, 4 hours
- `N200`, 200k: 8 CPUs, 24G, 3 hours
- `N200`, 1000k: 8 CPUs, 24G, 6 hours
- `N500`, 200k: 8 CPUs, 64G, 5 hours
- `N500`, 1000k: 8 CPUs, 64G, 18 hours

Slurm submission:

- full-game validation job: `898230`
- training jobs: `898232`--`898321` (`90` jobs total), each with
  `afterok:898230`
- plotting job: `898322`, with `afterok` dependency on all training jobs

Interpretation:

If RepuLink recovers at larger `N` under fixed degree and longer budgets, the
E7 degradation is mainly a learning-budget and graph-density artifact. If it
still fails, we need a scale-aware mechanism or sparse/sampled training design
before claiming large-scale MARL convergence.
