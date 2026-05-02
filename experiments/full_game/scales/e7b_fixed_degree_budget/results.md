# E7b Fixed-Degree Long-Budget Scalability Results

Status: aggregated on 2026-05-01.

Analysis root:

`/scratch/ww3y23/repulink_runs/official_20260430/scales/scalability/e7b_fixed_degree_budget`

Submission:

- full-game validation job: `898230`
- training jobs: `898232`--`898321` (`90` jobs total)
- plotting job: `898322`

Design:

- scales: `N50`, `N200`, `N500`
- fixed-degree environments: `er_N50_p0.1`, `er_N200_p0.025`,
  `er_N500_p0.01`
- steps: `200000`, `1000000`
- conditions: `forward`, `bepp_berp`, `repulink`
- seeds: `0 1 2 3 4`

Notes:

- All training jobs completed and plotting job `898322` produced
  `summary.csv`, `seed_level.csv`, `trajectory_mean_std.csv`, runtime tables,
  and figures.

Key late-window results:

| scale | steps | Forward bad | BEPP+BERP bad | RepuLink bad | RepuLink dishonest | RepuLink honest endorse | RepuLink q |
|---|---:|---:|---:|---:|---:|---:|---:|
| N50 | 200k | 0.7700 | 0.6564 | 0.0000 | 0.0000 | 1.0000 | 1.0000 |
| N200 | 200k | 0.9892 | 0.7183 | 0.0724 | 0.0000 | 0.9250 | 1.0000 |
| N500 | 200k | 0.9980 | 0.8321 | 0.1778 | 0.0000 | 0.8221 | 1.0000 |
| N50 | 1000k | 0.8889 | 0.6768 | 0.0000 | 0.0000 | 0.9999 | 0.9997 |
| N200 | 1000k | 0.9957 | 0.6938 | 0.0806 | 0.0000 | 0.9168 | 1.0000 |
| N500 | 1000k | 0.9987 | 0.8053 | 0.1965 | 0.0000 | 0.8056 | 1.0000 |

Interpretation:

- Fixing expected ER degree largely removes the earlier E7 collapse. RepuLink
  improves from the dense-graph failure regime to strong behavior at N200 and
  usable behavior at N500.
- Increasing the PPO budget from 200k to 1000k does not improve RepuLink;
  N200 and N500 are slightly worse in the late window. This suggests that the
  previous scale issue was primarily graph-density/action-space scaling, not
  simply insufficient training steps.
- SR remains essential: RepuLink drives dishonest reporting almost to zero and
  keeps `q` near one, while BEPP+BERP without SR leaves dishonest reporting near
  random behavior.
- RepuLink still degrades with N under dense all-target endorsement actions:
  honest endorsement falls from about 1.00 at N50 to 0.92 at N200 and 0.81--0.82
  at N500.
- CPU memory is modest for these dense N<=500 runs: roughly 0.56 GB at N50,
  1.0 GB at N200, and 3.2 GB at N500. Runtime, not memory, is the current CPU
  bottleneck.

Next:

- Treat E7b as the paper-facing CPU scalability diagnostic for N<=500.
- Do not run longer CPU budgets for N200/N500; 1000k did not help.
- Add a GPU pilot for N1000/N2000/N3000 using `--device cuda`, recording
  steps/sec, peak VRAM, runtime, and the same behavioral metrics.
- For N>=5000, plan a sparse/sampled endorsement-action version rather than
  continuing the current dense `N x N` MARL design.
