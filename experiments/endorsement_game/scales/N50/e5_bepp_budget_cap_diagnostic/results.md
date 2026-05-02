# N50 E5 BEPP Budget/Cap Diagnostic Results

Status: completed and aggregated on 2026-05-01.

This diagnostic tested whether BEPP's weak standalone endorsement effect was mainly caused by global penalty-budget compression or per-node loss-cap compression.

Training root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train`

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e5_bepp_budget_cap_diagnostic`

## Main Finding

Relaxing BEPP stabilizers improves the endorsement-game outcome, but does not make BEPP a strong standalone endorsement-selection mechanism.

- Best late-window honest endorsement: gamma=0.10, budget=none, cap=0.25/0.50/none, honest=0.7104.
- Lowest late-window negative reports: gamma=0.10, budget=none, cap=0.25/0.50/none, negative reports=5.8392.
- No configuration reaches honest endorsement 0.80 or 0.90.
- No configuration reaches negative reports per agent <= 2.0.
- Most configurations reach used penalty mass >= 0.05 at step 256, so BEPP is active early, but its behavioral incentive remains limited.

## Interpretation

The original budget/cap did suppress BEPP: increasing the budget from 0.05 to 0.20 raises honest endorsement from roughly 0.57 to 0.68 under gamma=0.10, and removing the budget raises it to 0.7104.

However, even uncapped/unbudgeted BEPP remains far below the earlier BERP/BEPP+BERP behavior, where honest endorsement was around 0.91 and negative reports were around 1.4. This means the problem is not only numerical clipping. BEPP creates accountability pressure after bad endorsements have consequences, but it is a weak positive search signal for learning which good nodes to endorse.

Gamma=0.30 increases raw penalty mass substantially, but performs worse than gamma=0.10 after normalization and policy adaptation. Larger raw propagation therefore appears to diffuse or destabilize the learning signal instead of improving endorsement selection.

## Paper-Level Takeaway

BEPP should be framed primarily as an accountability and deterrence mechanism. It is indispensable because it penalizes endorsers of harmful nodes, but it should not be expected to drive high honest endorsement by itself.

BERP is the module that supplies the positive endorsement-selection incentive. BEPP+BERP works because BERP pulls endorsements toward good nodes while BEPP supplies downside accountability for endorsing bad nodes.

## Key Aggregates

| gamma | budget | cap | honest | neg reports | mean pi | used penalty |
| --- | --- | --- | --- | --- | --- | --- |
| 0.10 | 0.05 | none | 0.5762 | 8.1591 | 0.0010 | 0.0500 |
| 0.10 | 0.10 | none | 0.6163 | 7.3497 | 0.0020 | 0.0995 |
| 0.10 | 0.20 | none | 0.6834 | 5.9859 | 0.0038 | 0.1903 |
| 0.10 | none | none | 0.7104 | 5.8392 | 0.0071 | 0.3568 |
| 0.30 | 0.05 | none | 0.5668 | 8.3559 | 0.0010 | 0.0500 |
| 0.30 | 0.10 | none | 0.5969 | 7.7266 | 0.0020 | 0.1000 |
| 0.30 | 0.20 | none | 0.6597 | 6.4483 | 0.0040 | 0.1995 |
| 0.30 | none | none | 0.6884 | 6.5877 | 0.0303 | 1.5168 |

## Artifacts

- `summary.csv`
- `seed_level.csv`
- `trajectory_mean_std.csv`
- `time_to_thresholds.csv`
- `raw_combined.csv`
- `job_manifest.csv`
- runtime tables
- one metric per figure under `figures/`
