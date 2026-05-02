# E7 Full-Game Scalability

Status: submitted.

Goal: measure how runtime, memory, and key behavior metrics scale as graph size
increases under the full-game setting.

Scales:

- `N50`: `er_N50_p0.1`
- `N200`: `er_N200_p0.1`
- `N500`: `er_N500_p0.1`

Conditions:

- `forward`
- `bepp_berp`
- `repulink`

Seeds:

- `0 1 2 3 4`

Default fixed settings:

- steps: `20000`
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

- `N50`: 4 CPUs, 12G, 2.5 hours
- `N200`: 8 CPUs, 24G, 4 hours
- `N500`: 8 CPUs, 48G, 8 hours

Notes:

The current implementation stores dense `N x N` matrices and rollout
endorsement buffers. Therefore `N50`, `N200`, and `N500` are appropriate for
the current CPU scalability run. Larger scales such as `N1000+` should be run
only after either confirming resource use from `N500` or introducing sparse /
sampled propagation and action logging. Public datasets such as Epinions should
be treated as a separate external-validity and large-graph evaluation track.
