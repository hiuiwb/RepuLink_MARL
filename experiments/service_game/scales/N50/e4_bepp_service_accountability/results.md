# N50 E4 BEPP Service Accountability Results

Status: aggregated.

This service-game run uses truthful feedback, so SR is intentionally inactive.

Training root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train`

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e4_bepp_service_accountability`

## Late-Window Summary

| payoff | condition | good service | bad service | honest endorse | pi_chain | neg_channel | endorse volume | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.005 | Forward Only | 0.9996 | 0.0004 | 0.9996 | 0.0000 | 0.0044 | 17.0429 | 5 |
| 0.005 | BERP | 0.9999 | 0.0001 | 0.9999 | 0.0000 | 0.0009 | 15.1317 | 5 |
| 0.005 | BEPP | 0.9995 | 0.0005 | 0.9995 | 0.0001 | 0.0048 | 17.1967 | 5 |
| 0.005 | BEPP+BERP | 0.9999 | 0.0001 | 0.9999 | 0.0000 | 0.0009 | 15.1339 | 5 |
| 0.010 | Forward Only | 0.9986 | 0.0014 | 0.9986 | 0.0000 | 0.0121 | 17.2278 | 5 |
| 0.010 | BERP | 0.9999 | 0.0001 | 0.9999 | 0.0000 | 0.0009 | 15.1326 | 5 |
| 0.010 | BEPP | 0.9988 | 0.0012 | 0.9988 | 0.0001 | 0.0116 | 17.3366 | 5 |
| 0.010 | BEPP+BERP | 0.9999 | 0.0001 | 0.9999 | 0.0000 | 0.0009 | 15.1684 | 5 |
| 0.020 | Forward Only | 0.6473 | 0.3527 | 0.6445 | 0.0000 | 2.3477 | 22.0052 | 5 |
| 0.020 | BERP | 0.9999 | 0.0001 | 0.9999 | 0.0000 | 0.0009 | 15.1449 | 5 |
| 0.020 | BEPP | 0.7322 | 0.2678 | 0.7255 | 0.0030 | 1.5174 | 21.9758 | 5 |
| 0.020 | BEPP+BERP | 0.9999 | 0.0001 | 0.9999 | 0.0000 | 0.0009 | 15.1634 | 5 |

## Interpretation

At low bad-service payoff, the service game is too easy and all mechanisms
nearly converge to good service. At payoff `0.02`, BEPP improves over forward
but does not fully solve service temptation; BERP and BEPP+BERP do. This
experiment is best framed as showing that negative accountability helps under
high service temptation, while positive endorsement incentives are the dominant
driver of service-side cooperation in this simplified truthful-feedback game.
