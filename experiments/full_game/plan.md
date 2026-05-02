# Full Game Plan

## Purpose

This version separates all three strategic dimensions:

- service behaviour: whether a target provides good or bad service;
- rating behaviour: whether a rater reports truthfully or dishonestly;
- endorsement behaviour: which peers an agent backs.

It is the intended final environment for RepuLink mechanism-design claims.

## Action Space

For each agent `i`:

```text
endorse_mask_i in {0,1}^N
service_behavior_i in {0,1}
rating_behavior_i in {0,1}
```

Semantics:

- `service_behavior_i = 1`: agent `i` provides good service.
- `service_behavior_i = 0`: agent `i` provides bad service.
- `rating_behavior_i = 1`: agent `i` truthfully reports observed outcomes.
- `rating_behavior_i = 0`: agent `i` flips observed outcomes.

## Mechanism Semantics

Two accountability channels are used:

```text
pi_chain = BEPP(E, target_negative_feedback)
pi_rater = mu_rate * dishonest_report_rate
R_next = project(R_hat - pi_chain - pi_rater + rho)
```

The chain term tests endorsement accountability for bad service. The rater
term tests reporting accountability for badmouthing/goodmouthing.

Penalty-budget normalisation can be enabled for `pi_chain`:

```text
if sum(pi_raw) > B_pen:
    pi_budgeted = B_pen * pi_raw / sum(pi_raw)
else:
    pi_budgeted = pi_raw
pi_chain = min(pi_budgeted, c_loss * R_hat)
```

where `B_pen` is the maximum reputation mass BEPP may remove in one round and
`c_loss` caps per-node loss as a fraction of forward reputation. The budget is
a cap, not a target: weak BEPP signals are not amplified.

## Smoke Validation

The scripted smoke test sets three service providers to bad service and two
raters to dishonest reports, then verifies:

- bad service is counted separately from dishonest reporting;
- bad-service targets receive negative reports;
- dishonest raters receive direct rater penalty.

Run on the amd partition:

```bash
bash experiments/full_game/slurm/submit_tests.sh
```

## Experiment Grid

Phase 1: scripted validation.

- All four mechanisms.
- Fixed policies for service-only attack, reporting-only attack, and combined
  attack.
- Validate matrix orientation and penalty attribution.

Phase 2: PPO validation.

- `gamma_pen`, `gamma_rew` found by Bayesian optimisation / ASHA.
- `mu_rate`: `{0.01, 0.03, 0.05, 0.10}`.
- `B_pen`: `{0.02, 0.05, 0.10}`.
- `c_loss`: `{0.10, 0.25, 0.50}`.
- Topologies: ER N=200 and BA N=200.

Primary objective for hyperparameter learning:

```text
J = honest_endorse_rate
    - bad_service_rate
    - dishonest_rating_rate
    - a * max(0, volume_min - endorse_volume)
```

The volume term prevents do-nothing optima.

## Acceptance Criteria

The full game is successful if it jointly reduces bad service and dishonest
reporting while preserving non-trivial endorsement volume and maintaining high
honest endorsement selectivity.
