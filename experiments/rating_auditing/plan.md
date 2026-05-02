# Reporting Accountability Game Plan

## Purpose

This version keeps reporting behaviour strategic and adds an auditable
rater-accountability channel. It is designed to fix the semantic failure
discovered in the `mu0` experiment: target-side self-penalty punishes the
recipient of negative reports, so it can be weaponised by dishonest raters.
The revised design first reduces the influence of unreliable raters instead of
assuming an immediate detector that can magically punish them.

- `rating_behavior_i = 1`: agent `i` reports truthfully.
- `rating_behavior_i = 0`: agent `i` flips the true outcome.
- service quality is exogenous by default (`q_j > 0.5`).
- `endorse_mask_i[j] = 1`: agent `i` endorses / interacts with `j`.

## Research Question

Can RepuLink resist badmouthing/goodmouthing once signed reports are
audit-backed and the rater, not just the target, can become accountable for
report dishonesty?

## Mechanism Semantics

The chain BEPP term still acts on targets via `N_j`. Reporting accountability
is modelled as RepuLink-SR, a signed-report extension with two variants kept in
`replink_sr/`:

```text
reporting_accountability_game:
    q_report down-weighting

reporting_accountability_penalty:
    q_report down-weighting + pi_rater
```

The shared state is a report reliability score:

```text
q_report_i = clamp(exp(-eta_audit * audited_mismatch_rate_i), q_min, 1)
```

Raw reports remain in the log. Mechanism computation uses weighted reports:

```text
pos_eff[i, j] = q_report_i * pos_raw[i, j]
neg_eff[i, j] = q_report_i * neg_raw[i, j]
```

The penalty variant additionally applies:

```text
pi_rater_i = mu_rate * (1 - q_report_i)
R_next = project(R_hat - pi_chain - pi_rater + rho)
```

Audit updates are delayed by one round: current reports are weighted by the
reliability known before the current audit evidence is attached.

## Audit Assumption

We can assume audit evidence exists, but we should not assume a magical
dishonesty detector. A DAG-DLT or other append-only log supports
tamper-evident provenance and later audit:

```text
edge_id, rater_i, target_j, report_sign, timestamp, context_hash, evidence_hash
```

The log itself does not decide truth. It only preserves who reported what and
when, plus evidence references. In these synthetic experiments the oracle is
used only to validate the RepuLink-SR mechanism by comparing a signed report
with the simulated true outcome. A deployed version should replace this oracle
with task evidence, delayed verified outcomes, dispute resolution, or domain
audits.

## Smoke Validation

The scripted smoke test sets two raters to dishonest and verifies:

- `dishonest_rating_count = 2`.
- `q_report` falls for dishonest raters.
- `q_report` stays at 1 for truthful raters.
- the down-weighting-only variant has no `pi_rater`.
- the penalty variant maps low `q_report` to positive `pi_rater`.

Run on the amd partition:

```bash
bash experiments/reporting_accountability_game/slurm/submit_tests.sh
sbatch experiments/reporting_accountability_game/replink_sr/slurm/run_tests.sh
```

## Experiment Grid

Initial validation for the two RepuLink-SR variants:

- variants: `{reporting_accountability_game, reporting_accountability_penalty}`.
- `audit_rate`: `{1.0}` first, then `{0.25, 0.5, 0.75, 1.0}`.
- `audit_eta`: `{1.0, 3.0, 5.0}`.
- `mu_rate`: `{0.01, 0.03, 0.05, 0.10}` for the penalty variant.
- `gamma_pen`: `{0.01, 0.03, 0.1}`.
- `gamma_rew`: `{0.05, 0.1, 0.2}`.
- Penalty budget: `{none, 0.02, 0.05}`.
- Seeds: `{0, 1, 2, 3, 4}`.

Primary metrics:

- dishonest reporting rate,
- mean report reliability,
- audit mismatch rate,
- victim rank/reputation shift,
- rater penalty precision,
- honest endorsement selectivity,
- coalition badmouthing success rate.

## Acceptance Criteria

This version supports rater accountability if malicious reports lose influence
without collapsing endorsement volume and without punishing truthful victims.
The penalty variant is stronger only if it additionally reduces dishonest
reporting without inducing do-nothing endorsement.
