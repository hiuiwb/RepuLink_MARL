# N50 E6 Full-Game Robustness

Status: ready.

Goal: test whether the main full-game qualitative ordering is stable when the
audit rate or bad-service payoff changes.

Conditions:

- `forward`: Forward only.
- `bepp_berp`: BEPP+BERP without SR.
- `repulink`: full RepuLink, i.e., BEPP+BERP+SR.

Sweeps:

- audit rate: `0.05 0.10 0.25 0.50`, with `bad_service_payoff=0.01`;
- bad-service payoff: `0.005 0.01 0.02`, with `audit_rate=0.25`.

Default fixed settings:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- steps: `20000`
- rollout: `256`
- horizon: `50`
- rater penalty: `0.05`
- audit eta: `3.0`
- reward routing: `head_split`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`

Primary outputs:

- bad service rate;
- dishonest rating rate;
- honest endorsement rate;
- mean reporting reliability for RepuLink;
- rater penalty `psi`;
- BEPP chain penalty `pi`;
- BERP reward `rho`;
- runtime metadata.

Plot style:

- `figsize=(7, 5)`
- font size 16
- bold labels/ticks/legend/title
- full border
- one chart per file
