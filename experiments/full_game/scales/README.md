# Full-Game Scale Experiments

Each graph scale gets its own folder so scripts, raw tables, runtime metadata,
and figures do not mix across network sizes.

Current official scale folders:

- `N50/`: first-batch official experiments on `er_N50_p0.1`.
- `N200/`: official medium-scale full-game runs on `er_N200_p0.1`.
- `N500/`: official large CPU-scale full-game runs on `er_N500_p0.1`.
- `e7_scalability/`: cross-scale sweep scripts and aggregation for `N50`,
  `N200`, and `N500`.
- `e7b_fixed_degree_budget/`: fixed-expected-degree scalability diagnostic
  with 200k and 1000k PPO budgets.

Future scale folders should follow the same structure, for example:

- `N100/e1_5way_ablation/`
- `N200/e1_5way_ablation/`
