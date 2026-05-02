# N50 E3 BERP Reliability-Gate Threshold Sweep Results

Status: aggregated.

Training root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train`

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e3_berp_tau_sweep`

## Late-Window Summary

| tau_B | condition | good service | bad service | truthful rating | dishonest rating | honest endorse | q | rho | positive gate | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.6 | BERP+SR | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0914 | 8.9984 | 5 |
| 0.6 | RepuLink | 0.9943 | 0.0057 | 0.9992 | 0.0008 | 0.9943 | 0.9976 | 0.0951 | 11.0438 | 5 |
| 0.7 | BERP+SR | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0911 | 8.8776 | 5 |
| 0.7 | RepuLink | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0916 | 9.0709 | 5 |
| 0.8 | BERP+SR | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0910 | 8.8199 | 5 |
| 0.8 | RepuLink | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0911 | 8.8817 | 5 |
| 0.9 | BERP+SR | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0913 | 8.9393 | 5 |
| 0.9 | RepuLink | 0.9998 | 0.0002 | 1.0000 | 0.0000 | 0.9998 | 0.9999 | 0.0912 | 8.9329 | 5 |

## Interpretation

Thresholds `0.7`, `0.8`, and `0.9` are effectively tied in the late window.
The only visible degradation is at `tau_B=0.6`, where the positive gate admits
slightly too much early reward mass in RepuLink. This supports using `tau_B=0.7`
as the smallest stable threshold rather than overfitting to a stricter value.
