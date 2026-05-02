# E7 Full-Game Scalability Results

Status: aggregated.

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/scalability/e7_scalability`

## Late-Window Summary

| scale | condition | bad service | dishonest rating | honest endorse | q | config sec | Slurm sec | MaxRSS MB | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N50 | Forward Only | 0.7698 | 0.4968 | 0.2305 |  | 96.8108 | 105.6000 | 549.7352 | 5 |
| N50 | BEPP+BERP | 0.5546 | 0.5093 | 0.4455 |  | 107.6068 | 116.4000 | 540.5422 | 5 |
| N50 | RepuLink | 0.0002 | 0.0000 | 0.9998 | 0.9999 | 100.9820 | 110.2000 | 545.8250 | 5 |
| N200 | Forward Only | 0.9873 | 0.5176 | 0.0127 |  | 211.7262 | 221.4000 | 762.3656 | 5 |
| N200 | BEPP+BERP | 0.6769 | 0.4930 | 0.3227 |  | 225.6608 | 235.0000 | 746.9586 | 5 |
| N200 | RepuLink | 0.8626 | 0.7739 | 0.1375 | 0.1697 | 220.5794 | 230.2000 | 838.1859 | 5 |
| N500 | Forward Only | 0.9936 | 0.5026 | 0.0064 |  | 740.3014 | 749.6000 | 2341.5242 | 5 |
| N500 | BEPP+BERP | 0.8880 | 0.5350 | 0.1118 |  | 780.2386 | 789.6000 | 2446.7812 | 5 |
| N500 | RepuLink | 0.9460 | 0.5854 | 0.0540 | 0.2506 | 804.4360 | 813.8000 | 2723.1781 | 5 |

## Interpretation

Runtime and memory scale acceptably through `N500` for the current dense CPU
implementation: RepuLink wall time rises from about 110 seconds at `N50` to
814 seconds at `N500`, and MaxRSS rises from about 546 MB to 2723 MB.

Behavior does not scale with the same fixed training budget. RepuLink is nearly
perfect at `N50`, but collapses at `N200` and `N500`: reporting reliability
falls to `0.1697` and `0.2506`, positive BERP reward is strongly gated, and the
policy moves toward bad service rather than away from it. This should be treated
as a learning scalability limitation, not a runtime limitation.

The next scalability step should not jump directly to `N1000+`. First rerun
`N200/N500` with a scale-aware training budget and/or stronger SR learning
signals, then use the resulting stable configuration for larger graphs.
