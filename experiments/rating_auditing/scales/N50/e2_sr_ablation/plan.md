# N50 E2 Reporting-Accountability SR Ablation

Status: ready.

Goal: isolate strategic-reporting accountability by comparing no SR,
downweight-only SR, and downweight-plus-penalty SR under different audit rates.

Conditions:

- `no_sr`: no reporting reliability filter and no rater penalty.
- `downweight`: uses `T = QF + (I_N-Q)U`, but no direct rater penalty.
- `downweight_penalty`: uses `T = QF + (I_N-Q)U` and direct rater penalty.

Audit-rate sweep:

- `0.05`
- `0.10`
- `0.25`
- `0.50`

Default configuration:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- steps: `20000`
- rollout: `256`
- horizon: `50`
- mechanism: `full`
- audit eta: `3.0`
- rater penalty: `0.05`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`
- reward routing: `head_split`

Primary outputs:

- dishonest and truthful rating rates;
- mean reporting reliability;
- audit mismatch rate;
- rater penalty signal;
- honest endorsement rate;
- BEPP and BERP signal diagnostics;
- runtime metadata.

Plot style:

- `figsize=(7, 5)`
- font size 16
- bold labels/ticks/legend/title
- full border
- one chart per file

