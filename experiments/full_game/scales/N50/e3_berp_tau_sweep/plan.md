# N50 E3 BERP Reliability-Gate Threshold Sweep

Status: ready.

Goal: justify the default BERP reliability threshold `tau_B=0.7` by sweeping
the positive-report gate used in `omega_i^+ = R_i q_i 1{q_i >= tau_B}`.

Conditions:

- `berp_sr`: BERP+SR only, isolating the positive reward gate.
- `repulink`: full RepuLink, i.e., BEPP+BERP+SR.

Paper-facing figures focus on RepuLink trajectories across `tau_B`, because the
final outcomes of `berp_sr` and `repulink` are nearly saturated under this
configuration. The `berp_sr` runs are retained in the CSV tables as diagnostic
checks, while the main threshold-selection evidence comes from RepuLink's
learning trajectory and time-to-threshold statistics.

Sweep:

- `tau_B = 0.6`
- `tau_B = 0.7`
- `tau_B = 0.8`
- `tau_B = 0.9`

Default configuration:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- steps: `20000`
- rollout: `256`
- horizon: `50`
- audit rate: `0.25`
- audit eta: `3.0`
- rater penalty: `0.05`
- BERP positive source: `high_q`
- reward routing: `head_split`

Primary outputs:

- good and bad service rates;
- truthful and dishonest rating rates;
- honest endorsement rate;
- reporting reliability;
- BERP positive channel and reward signal;
- time-to-threshold statistics for convergence-speed comparison;
- runtime metadata.

Plot style:

- `figsize=(7, 5)`
- font size 16
- bold labels/ticks/legend/title
- full border
- one chart per file
