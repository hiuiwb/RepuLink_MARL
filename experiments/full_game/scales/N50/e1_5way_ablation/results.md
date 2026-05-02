# N50 E1 Five-Way Full-Game Ablation Results

Status: aggregated.

Locked parameters:

- `gamma_pen=0.10`
- `penalty_budget=0.20`
- `max_loss_fraction=none`
- `tau_B=0.7`

Training root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train`

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e1_5way_ablation`

## Late-Window Summary

| condition | good service | bad service | truthful rating | dishonest rating | honest endorse | q | psi | pi | rho | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Forward Only | 0.2302 | 0.7698 | 0.5032 | 0.4968 | 0.2305 |  |  | 0.0000 | 0.0000 | 5 |
| BEPP | 0.3138 | 0.6862 | 0.5193 | 0.4807 | 0.3140 |  |  | 0.0040 | 0.0000 | 5 |
| BERP | 0.4634 | 0.5366 | 0.4783 | 0.5217 | 0.4635 |  |  | 0.0000 | 0.0767 | 5 |
| BEPP+BERP | 0.4454 | 0.5546 | 0.4907 | 0.5093 | 0.4455 |  |  | 0.0040 | 0.0764 | 5 |
| RepuLink | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0000 | 0.0000 | 0.0916 | 5 |

## Interpretation

BEPP alone improves over forward on bad service and honest endorsements, while
BERP provides the stronger standalone positive-selection effect. Without SR,
strategic reporting still prevents BEPP, BERP, and BEPP+BERP from reaching the
honest equilibrium. RepuLink is the only condition that jointly drives bad
service and dishonest reporting to essentially zero.
