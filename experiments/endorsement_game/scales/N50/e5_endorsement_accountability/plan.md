# N50 E5 Endorsement Accountability

Status: ready for clean rerun.

Goal: isolate the endorsement-specific roles of BEPP and BERP when provider
quality is fixed and reports are truthful. In this game, only endorsement
selection is strategic, and SR is intentionally inactive.

Formal ablation:

- `forward`: forward reputation propagation only.
- `bepp`: BEPP accountability only.
- `berp`: BERP endorsement reward only.
- `bepp_berp`: BEPP accountability plus BERP reward.

Selected parameters:

- graph: `er_N50_p0.1`
- seeds: `0 1 2 3 4`
- steps: `20000`
- rollout: `256`
- horizon: `50`
- reward routing: `head_split`
- BEPP discount: `gamma_pen=0.10`
- BEPP penalty budget: `0.20`
- BEPP max loss fraction: `none`
- BERP positive source: `high_q`
- BERP q threshold: `0.7`
- no service payoff and no SR

Rationale:

The BEPP budget/cap diagnostic showed that the original budget/cap suppressed
BEPP, but that BEPP remains primarily an accountability mechanism rather than a
standalone positive endorsement-selection incentive. We therefore use a stronger
but non-extreme BEPP setting (`gamma_pen=0.10`, `penalty_budget=0.20`,
`max_loss_fraction=none`) for the formal ablation.

Primary outputs:

- honest endorsement rate;
- endorsement volume and density;
- negative channel and reports toward bad providers;
- BEPP chain penalty and penalty budget usage;
- BERP reward and positive channel;
- reputation gap between good and bad providers;
- runtime metadata.

Plot style:

- `figsize=(7, 5)`
- font size 16
- bold labels/ticks/legend/title
- full border
- one chart per file
