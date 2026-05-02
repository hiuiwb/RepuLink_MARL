# Official Experiment Results

Status: initialized.

## E0. Validation

Date: 2026-04-30.

Command environment:

- conda env: `repulink`
- `PYTHONPATH=/iridisfs/home/ww3y23/repos/Repulink`

Validation command:

```bash
pytest experiments/full_game/tests \
  experiments/service_game/tests \
  experiments/reporting_game/tests \
  experiments/reporting_accountability_game/tests -q
```

Result:

- 6 passed.

Notes:

- The copied `experiments/` package no longer imports `evaluation.marl_full`.
- Slurm smoke/train scripts now default to
  `/scratch/ww3y23/repulink_runs/official_20260430`.
- The old `evaluation/` tree is treated as archived and should not receive new
  experiment edits.
