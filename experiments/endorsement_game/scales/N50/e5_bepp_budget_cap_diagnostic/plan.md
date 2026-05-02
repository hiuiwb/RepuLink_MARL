# N50 E5 BEPP Budget/Cap Diagnostic

Status: ready.

Goal: determine whether BEPP appears weak because the effective penalty is
compressed by the global penalty budget or per-node loss cap.

This diagnostic uses the endorsement game: provider quality is fixed, reports
are truthful, SR is inactive, and only endorsement selection is strategic.

Sweep:

- `gamma_pen`: `0.10 0.30`
- `penalty_budget`: `0.05 0.10 0.20 none`
- `max_loss_fraction`: `0.25 0.50 none`
- seeds: `0 1 2 3 4`

Total jobs: 120 training jobs plus one aggregation/plot job.

Primary metrics:

- honest endorsement rate;
- negative reports per agent;
- raw penalty mass;
- used penalty mass;
- budget usage;
- clip rate;
- mean BEPP chain penalty;
- endorsement volume.

Expected interpretation:

- If BEPP improves once budget/cap is relaxed, then the mechanism is present
  but the current stabilizer settings are too restrictive for endorsement-only
  learning.
- If BEPP remains weak even with relaxed or disabled budget/cap, then BEPP is
  better interpreted as a reputation-accountability mechanism rather than a
  standalone endorsement-selection incentive.
