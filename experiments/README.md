# RepuLink-SR Official Experiments

This package is the clean workspace for the finalized RepuLink-SR evaluation.
The old `evaluation/` tree is treated as archived historical material and
should not be modified for new experiments.

Top-level structure:

- `common/`: shared graph, environment, policy, training, and smoke-test code.
- `endorsement_game/`: endorsement-selection/accountability game with fixed
  service quality and truthful reporting.
- `full_game/`: joint service, reporting, and endorsement game.
- `service_game/`: service-accountability game.
- `reporting_game/`: reporting-only game.
- `reporting_accountability_game/`: reporting accountability and audit game.

Use `PLAN.md` as the source of truth for the official experiment campaign.
Use `PARAMETERS.md` for the tunable parameter space and `METRICS.md` for the
default metric schema that every official run should preserve.
