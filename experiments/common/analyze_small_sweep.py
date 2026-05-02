"""Aggregate official small-sweep training CSVs.

Expected layout:

    /scratch/ww3y23/repulink_runs/official_20260430/train/<game>/<tag>/seed<N>.csv

where `<tag>` is typically `small_forward` or `small_full`.
"""

from __future__ import annotations

import argparse
import glob
import os

import pandas as pd


DEFAULT_METRICS = [
    "honest_endorse_rate",
    "total_endorse_per_agent",
    "bad_service_rate",
    "dishonest_rating_rate",
    "malicious_reporting_rate",
    "kl_to_init",
    "mean_pi_chain",
    "mean_pi_rater",
    "mean_rho",
    "penalty_budget_used",
    "penalty_clip_rate",
    "audit_reports_per_agent",
    "audit_mismatch_rate",
    "mean_report_reliability",
]


def collect(results_root: str, late_frac: float) -> pd.DataFrame:
    rows = []
    patterns = [
        os.path.join(results_root, "*", "small_*", "seed*.csv"),
        os.path.join(results_root, "*", "sr_*", "seed*.csv"),
    ]
    csv_paths = []
    for pattern in patterns:
        csv_paths.extend(glob.glob(pattern))
    for csv_path in sorted(csv_paths):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        cutoff = max(int(len(df) * (1.0 - late_frac)), 0)
        late = df.iloc[cutoff:]
        game = df["game"].iloc[0]
        mechanism = df["mechanism"].iloc[0]
        seed = int(df["seed"].iloc[0])
        tag = os.path.basename(os.path.dirname(csv_path))
        row = {
            "game": game,
            "mechanism": mechanism,
            "tag": tag,
            "seed": seed,
        }
        for metric in DEFAULT_METRICS:
            row[metric] = float(late[metric].mean()) if metric in late.columns else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(seed_df: pd.DataFrame) -> pd.DataFrame:
    if seed_df.empty:
        return seed_df
    agg_map = {}
    for metric in DEFAULT_METRICS:
        agg_map[f"{metric}_mean"] = (metric, "mean")
        agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        seed_df
        .groupby(["game", "mechanism", "tag"], dropna=False)
        .agg(**agg_map, n=("seed", "count"))
        .reset_index()
    )
    return out.sort_values(["game", "mechanism"])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results-root", default="/scratch/ww3y23/repulink_runs/official_20260430/train")
    p.add_argument("--late-frac", type=float, default=0.2)
    p.add_argument("--out-dir", default="/scratch/ww3y23/repulink_runs/official_20260430/analysis/small_sweep")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    seed_df = collect(args.results_root, args.late_frac)
    if seed_df.empty:
        raise SystemExit(f"no small-sweep CSVs found under {args.results_root}")
    summary = aggregate(seed_df)
    seed_path = os.path.join(args.out_dir, "seed_level.csv")
    summary_path = os.path.join(args.out_dir, "summary.csv")
    seed_df.to_csv(seed_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"seed-level rows: {len(seed_df)} -> {seed_path}")
    print(f"summary rows:    {len(summary)} -> {summary_path}")
    print(summary.to_string(index=False, float_format='%.4f'))


if __name__ == "__main__":
    main()
