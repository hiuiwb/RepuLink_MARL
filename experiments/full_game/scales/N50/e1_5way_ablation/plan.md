# N50 E1 Five-Way Full-Game Ablation

Status: ready.

Goal: run the first official full-game five-way ablation at scale `N=50`.

Conditions:

- `forward`: Forward Only, no BEPP, no BERP, no SR.
- `bepp`: BEPP only, no SR.
- `berp`: BERP only, no SR.
- `bepp_berp`: BEPP+BERP, no SR.
- `repulink`: RepuLink, i.e., BEPP+BERP+SR.

Default configuration:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- steps: `20000`
- rollout: `256`
- horizon: `50`
- audit rate: `0.25`
- audit eta: `3.0`
- rater penalty: `0.05`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`
- reward routing: `head_split`

Required outputs:

- `job_manifest.csv`
- `runtime_sacct_raw.txt` if Slurm accounting is available
- `runtime_summary.csv`
- `seed_level.csv`
- `summary.csv`
- `trajectory_mean_std.csv`
- one metric per figure file in both `.png` and `.pdf`

Plot style:

- `figsize=(7, 5)`
- font size 16
- bold labels/ticks/legend/title
- full border
- no multi-panel figures
- high-contrast five-color palette
- `RepuLink` line is drawn thicker than all ablations
