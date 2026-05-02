# Service Game Plan

## Purpose

This version restores the original RepuLink interpretation of behaviour:
agents choose whether their own service during interactions is good or bad.
Reports are truthful by construction.

- `service_behavior_j = 1`: target `j` provides good service.
- `service_behavior_j = 0`: target `j` provides bad service.
- `rating_behavior` is fixed truthful and is not part of the action space.
- `endorse_mask_i[j] = 1`: agent `i` endorses / interacts with `j`.

## Research Question

Can BEPP/BERP make bad service reputationally expensive for the service
provider and for the endorsement chain that backed it?

This is the correct environment for claims about malicious service behaviour.

## Mechanism Semantics

Feedback matrix orientation is still `pos[i, j]`, `neg[i, j]`, where `i` is
the observer/rater and `j` is the service provider. Because reports are
truthful, target-side aggregates `N_j = sum_i R_i neg[i, j]` now correspond
to true bad service by `j`, not badmouthing by `i`.

## Smoke Validation

The scripted smoke test sets three targets to bad service and verifies:

- `bad_service_count = 3`.
- `dishonest_rating_count = 0`.
- negative reports accumulate in the bad-service target columns.

Run on the amd partition:

```bash
bash experiments/service_game/slurm/submit_tests.sh
```

## Experiment Grid

Initial validation:

- Mechanisms: `forward`, `bepp`, `berp`, `full`.
- `gamma_pen`: `{0.01, 0.03, 0.1, 0.3}`.
- `gamma_rew`: `{0.05, 0.1, 0.2}`.
- Penalty budget: `{none, 0.02, 0.05, 0.10}`.
- Service cost/benefit variants: one neutral, one with explicit task payoff.

Primary metrics:

- bad-service action rate,
- reputation drop of bad-service nodes,
- penalty received by endorsers of bad-service nodes,
- endorsement selectivity,
- do-nothing rate and endorsement volume.

## Acceptance Criteria

The service game supports the original RepuLink claim if `full` lowers
bad-service rate while maintaining non-trivial endorsement volume and if BEPP
penalty concentrates on endorsers of bad-service nodes.

