# N50 E6 Full-Game Robustness Results

Status: aggregated.

Training root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train`

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e6_robustness`

## Late-Window Summary

| sweep | value | condition | bad service | dishonest rating | honest endorse | q | psi | pi | rho | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| audit | 0.05 | Forward | 0.7698 | 0.4968 | 0.2305 |  |  | 0.0000 | 0.0000 | 5 |
| audit | 0.05 | BEPP+BERP | 0.5546 | 0.5093 | 0.4455 |  |  | 0.0040 | 0.0764 | 5 |
| audit | 0.05 | RepuLink | 0.0001 | 0.0000 | 0.9999 | 0.9999 | 0.0000 | 0.0000 | 0.0913 | 5 |
| audit | 0.10 | Forward | 0.7698 | 0.4968 | 0.2305 |  |  | 0.0000 | 0.0000 | 5 |
| audit | 0.10 | BEPP+BERP | 0.5546 | 0.5093 | 0.4455 |  |  | 0.0040 | 0.0764 | 5 |
| audit | 0.10 | RepuLink | 0.0002 | 0.0000 | 0.9998 | 0.9999 | 0.0000 | 0.0000 | 0.0914 | 5 |
| audit | 0.25 | Forward | 0.7698 | 0.4968 | 0.2305 |  |  | 0.0000 | 0.0000 | 5 |
| audit | 0.25 | BEPP+BERP | 0.5546 | 0.5093 | 0.4455 |  |  | 0.0040 | 0.0764 | 5 |
| audit | 0.25 | RepuLink | 0.0002 | 0.0000 | 0.9998 | 0.9999 | 0.0000 | 0.0000 | 0.0916 | 5 |
| audit | 0.50 | Forward | 0.7698 | 0.4968 | 0.2305 |  |  | 0.0000 | 0.0000 | 5 |
| audit | 0.50 | BEPP+BERP | 0.5546 | 0.5093 | 0.4455 |  |  | 0.0040 | 0.0764 | 5 |
| audit | 0.50 | RepuLink | 0.0002 | 0.0000 | 0.9998 | 0.9999 | 0.0000 | 0.0000 | 0.0919 | 5 |
| payoff | 0.005 | Forward | 0.6325 | 0.4846 | 0.3676 |  |  | 0.0000 | 0.0000 | 5 |
| payoff | 0.005 | BEPP+BERP | 0.5526 | 0.5228 | 0.4475 |  |  | 0.0040 | 0.0766 | 5 |
| payoff | 0.005 | RepuLink | 0.0002 | 0.0000 | 0.9998 | 0.9999 | 0.0000 | 0.0000 | 0.0915 | 5 |
| payoff | 0.010 | Forward | 0.7698 | 0.4968 | 0.2305 |  |  | 0.0000 | 0.0000 | 5 |
| payoff | 0.010 | BEPP+BERP | 0.5546 | 0.5093 | 0.4455 |  |  | 0.0040 | 0.0764 | 5 |
| payoff | 0.010 | RepuLink | 0.0002 | 0.0000 | 0.9998 | 0.9999 | 0.0000 | 0.0000 | 0.0916 | 5 |
| payoff | 0.020 | Forward | 0.9174 | 0.4427 | 0.0827 |  |  | 0.0000 | 0.0000 | 5 |
| payoff | 0.020 | BEPP+BERP | 0.5230 | 0.5067 | 0.4773 |  |  | 0.0040 | 0.0770 | 5 |
| payoff | 0.020 | RepuLink | 0.0002 | 0.0000 | 0.9998 | 0.9999 | 0.0000 | 0.0000 | 0.0919 | 5 |

## Interpretation

The qualitative order is stable: RepuLink is best across audit-rate and
bad-service-payoff sweeps. BEPP+BERP consistently improves over forward on bad
service, especially when bad-service payoff is high, but without SR it cannot
control dishonest reporting. Audit-rate variation has little late-window effect
because RepuLink already converges to high reporting reliability.
