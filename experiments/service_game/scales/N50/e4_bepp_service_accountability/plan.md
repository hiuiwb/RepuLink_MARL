# N50 E4 BEPP Service Accountability

Status: ready.

Goal: isolate whether backward endorsement penalty propagation makes bad
service reputationally expensive when feedback is truthful.

This is a service-game experiment: service behavior is strategic, but rating
feedback is truthful by construction. Strategic-reporting accountability is
therefore not enabled here; a separate full-game stress run should be used to
test BEPP under dishonest reporting.

Conditions:

- `forward`: Forward Only, no BEPP and no BERP.
- `berp`: BERP only, positive reward propagation without negative BEPP.
- `bepp`: BEPP only, negative accountability.
- `bepp_berp`: BEPP+BERP, both backward propagation mechanisms.

Sweep:

- `bad_service_payoff = 0.005`
- `bad_service_payoff = 0.010`
- `bad_service_payoff = 0.020`

Default configuration:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- steps: `20000`
- rollout: `256`
- horizon: `50`
- good service payoff: `0.0`
- reward routing: `head_split`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`

Primary outputs:

- bad and good service rates;
- honest endorsement rate and endorsement volume;
- negative channel signal;
- BEPP chain penalty;
- penalty budget usage and clipping;
- service reward/payoff diagnostics;
- runtime metadata.

Paper-facing trajectory figures fix the service-game RepuLink condition
(`BEPP+BERP`; SR is inactive because reports are truthful) and compare
`bad_service_payoff = {0.005, 0.01, 0.02}` as separate curves. Summary figures
retain the four mechanism conditions as diagnostics.

Plot style:

- `figsize=(7, 5)`
- font size 16
- bold labels/ticks/legend/title
- full border
- one chart per file
