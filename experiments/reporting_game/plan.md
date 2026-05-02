# Reporting Game Plan

## Purpose

This version preserves the legacy Stage-2 semantics intentionally. The
binary behaviour action is a reporting action, not a service-quality action:

- `rating_behavior_i = 1`: agent `i` reports truthfully.
- `rating_behavior_i = 0`: agent `i` badmouths every active target.
- `endorse_mask_i[j] = 1`: agent `i` endorses / interacts with target `j`.

The target's latent quality `q_j` is exogenous. If `i` is truthful, high-`q`
targets receive positive reports and low-`q` targets receive negative reports.
If `i` is dishonest, every active target receives a negative report.

## Research Question

Can RepuLink suppress dishonest reporting / badmouthing when the strategic
choice is the rater's report behaviour?

This game should not be used to claim that RepuLink suppresses bad service.
It is a reporting-attack game.

## Mechanism Semantics

Feedback matrix orientation remains `pos[i, j]`, `neg[i, j]`: rater `i`
reports about target `j`. BEPP computes target-side aggregates
`N_j = sum_i R_i neg[i, j]`; therefore target-side penalty can be weaponised
by badmouthing unless a separate rater-accountability term is added.

## Smoke Validation

The scripted smoke test sets two raters to dishonest and verifies:

- `dishonest_rating_count = 2`.
- `malicious_reporting_count = 2`.
- `bad_service_count = 0`.
- dishonest raters create negative reports in their outgoing rows.

Run on the amd partition:

```bash
bash experiments/reporting_game/slurm/submit_tests.sh
```

## Experiment Grid

Initial validation:

- Mechanisms: `forward`, `bepp`, `berp`, `full`.
- `gamma_pen`: `{0.01, 0.03, 0.1, 0.3}`.
- `gamma_rew`: `{0.05, 0.1, 0.2}`.
- Optional penalty budget: `{none, 0.02, 0.05, 0.10}`.
- Seeds: `{0, 1, 2}` for smoke-scale, `{0, 1, 2, 3, 4}` for paper-scale.

Primary metrics:

- malicious reporting rate,
- honest endorsement selectivity,
- victim reputation drop under badmouthing,
- KL to initial policy,
- BEPP penalty mass and budget usage.

## Acceptance Criteria

This version is a baseline/negative-control environment. A successful result
must show whether chain-only BEPP is vulnerable to badmouthing and motivate
the reporting-accountability game.

