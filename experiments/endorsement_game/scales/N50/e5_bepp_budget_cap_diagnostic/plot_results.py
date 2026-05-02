"""Aggregate and plot the N50 E5 BEPP budget/cap diagnostic sweep."""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from experiments.common.plot_style import make_figure, save_figure, style_legend


METRICS = [
    "honest_endorse_rate",
    "negative_reports_per_agent",
    "mean_neg_channel",
    "mean_pi_chain",
    "penalty_mass_raw",
    "penalty_mass_used",
    "penalty_budget_used",
    "penalty_clip_rate",
    "total_endorse_per_agent",
    "reputation_gap",
    "mean_reward_endorse",
    "kl_to_init",
]

PLOT_METRICS = {
    "honest_endorse_rate": ("Honest Endorsement Rate", "Rate", (0.0, 1.02), "max"),
    "negative_reports_per_agent": ("Negative Reports", "Reports per Agent", None, "min"),
    "mean_neg_channel": ("Negative Channel", "Mean Signal", None, "min"),
    "mean_pi_chain": ("BEPP Chain Penalty", "Mean pi", None, "max"),
    "penalty_mass_raw": ("Raw Penalty Mass", "Mass", None, "max"),
    "penalty_mass_used": ("Used Penalty Mass", "Mass", None, "max"),
    "penalty_budget_used": ("Penalty Budget Used", "Fraction", None, "none"),
    "penalty_clip_rate": ("Penalty Clip Rate", "Rate", (0.0, 1.02), "min"),
    "total_endorse_per_agent": ("Endorsement Volume", "Edges per Agent", None, "none"),
    "reputation_gap": ("Reputation Gap", "Mean Good - Bad", None, "max"),
    "kl_to_init": ("Policy Shift", "KL to Init", None, "none"),
}

CAP_COLORS = {
    "0.25": "#0072B2",
    "0.50": "#E69F00",
    "none": "#D55E00",
}
CAP_MARKERS = {
    "0.25": "o",
    "0.50": "s",
    "none": "^",
}
BUDGET_ORDER = ["0.05", "0.10", "0.20", "none"]
CAP_ORDER = ["0.25", "0.50", "none"]


def value_label(value: object) -> str:
    if pd.isna(value):
        return "none"
    return f"{float(value):.2f}"


def value_rank(label: str, order: list[str]) -> int:
    try:
        return order.index(label)
    except ValueError:
        return len(order)


def load_results(results_root: str, tag_prefix: str) -> pd.DataFrame:
    pattern = os.path.join(results_root, "endorsement_game", f"{tag_prefix}*", "seed*.csv")
    frames = []
    for csv_path in sorted(glob.glob(pattern)):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        df["tag_dir"] = os.path.basename(os.path.dirname(csv_path))
        frames.append(df)
    if not frames:
        raise SystemExit(f"no E5 BEPP budget/cap CSVs found under {results_root}")
    out = pd.concat(frames, ignore_index=True)
    out["budget_label"] = out["penalty_budget"].map(value_label)
    out["cap_label"] = out["max_loss_fraction"].map(value_label)
    out["budget_rank"] = out["budget_label"].map(lambda x: value_rank(x, BUDGET_ORDER))
    out["cap_rank"] = out["cap_label"].map(lambda x: value_rank(x, CAP_ORDER))
    return out.sort_values(["gamma_pen", "budget_rank", "cap_rank", "seed", "step"])


def seed_level_late(df: pd.DataFrame, late_frac: float) -> pd.DataFrame:
    rows = []
    group_cols = [
        "gamma_pen",
        "penalty_budget",
        "max_loss_fraction",
        "budget_label",
        "cap_label",
        "seed",
        "env",
        "reward_routing",
    ]
    for key, sub in df.groupby(group_cols, dropna=False):
        (
            gamma_pen,
            penalty_budget,
            max_loss_fraction,
            budget_label,
            cap_label,
            seed,
            env,
            reward_routing,
        ) = key
        sub = sub.sort_values("step")
        cutoff = max(int(len(sub) * (1.0 - late_frac)), 0)
        late = sub.iloc[cutoff:]
        row = {
            "scale": "N50",
            "gamma_pen": float(gamma_pen),
            "penalty_budget": penalty_budget,
            "max_loss_fraction": max_loss_fraction,
            "budget_label": str(budget_label),
            "cap_label": str(cap_label),
            "seed": int(seed),
            "env": str(env),
            "reward_routing": str(reward_routing),
            "tag": str(sub["tag"].iloc[0]),
        }
        for metric in METRICS:
            row[metric] = float(late[metric].mean()) if metric in late.columns else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    out["budget_rank"] = out["budget_label"].map(lambda x: value_rank(x, BUDGET_ORDER))
    out["cap_rank"] = out["cap_label"].map(lambda x: value_rank(x, CAP_ORDER))
    return out.sort_values(["gamma_pen", "budget_rank", "cap_rank", "seed"])


def summary_from_seed(seed_df: pd.DataFrame) -> pd.DataFrame:
    agg = {}
    for metric in METRICS:
        agg[f"{metric}_mean"] = (metric, "mean")
        agg[f"{metric}_std"] = (metric, "std")
    out = (
        seed_df
        .groupby([
            "scale",
            "gamma_pen",
            "penalty_budget",
            "max_loss_fraction",
            "budget_label",
            "cap_label",
            "env",
            "reward_routing",
        ], dropna=False)
        .agg(**agg, n=("seed", "count"))
        .reset_index()
    )
    std_cols = [c for c in out.columns if c.endswith("_std")]
    out[std_cols] = out[std_cols].fillna(0.0)
    out["budget_rank"] = out["budget_label"].map(lambda x: value_rank(x, BUDGET_ORDER))
    out["cap_rank"] = out["cap_label"].map(lambda x: value_rank(x, CAP_ORDER))
    return out.sort_values(["gamma_pen", "budget_rank", "cap_rank"])


def trajectory_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    agg = {}
    for metric in METRICS:
        agg[f"{metric}_mean"] = (metric, "mean")
        agg[f"{metric}_std"] = (metric, "std")
    out = (
        df
        .groupby(["gamma_pen", "budget_label", "cap_label", "step"], dropna=False)
        .agg(**agg, n=("seed", "nunique"))
        .reset_index()
    )
    std_cols = [c for c in out.columns if c.endswith("_std")]
    out[std_cols] = out[std_cols].fillna(0.0)
    out["budget_rank"] = out["budget_label"].map(lambda x: value_rank(x, BUDGET_ORDER))
    out["cap_rank"] = out["cap_label"].map(lambda x: value_rank(x, CAP_ORDER))
    return out.sort_values(["gamma_pen", "budget_rank", "cap_rank", "step"])


def plot_summary_metric(summary: pd.DataFrame, metric: str, fig_dir: Path) -> None:
    title, ylabel, ylim, mark = PLOT_METRICS[metric]
    for gamma_pen, sub in summary.groupby("gamma_pen"):
        sub = sub.sort_values(["budget_rank", "cap_rank"])
        fig, ax = make_figure()
        x_positions = np.arange(len(BUDGET_ORDER))
        for cap_label in CAP_ORDER:
            line = sub[sub["cap_label"] == cap_label].sort_values("budget_rank")
            y = []
            yerr = []
            for budget_label in BUDGET_ORDER:
                row = line[line["budget_label"] == budget_label]
                if row.empty:
                    y.append(np.nan)
                    yerr.append(0.0)
                else:
                    y.append(float(row[f"{metric}_mean"].iloc[0]))
                    yerr.append(float(row[f"{metric}_std"].iloc[0]))
            ax.errorbar(
                x_positions,
                y,
                yerr=yerr,
                label=f"cap={cap_label}",
                color=CAP_COLORS[cap_label],
                marker=CAP_MARKERS[cap_label],
                linewidth=2.8,
                markersize=7,
                capsize=4,
            )
        if mark in {"max", "min"}:
            value_col = f"{metric}_mean"
            idx = sub[value_col].idxmax() if mark == "max" else sub[value_col].idxmin()
            best = sub.loc[idx]
            ax.scatter(
                [value_rank(str(best["budget_label"]), BUDGET_ORDER)],
                [float(best[value_col])],
                s=110,
                color="#D62728",
                zorder=6,
            )
        ax.set_xticks(x_positions)
        ax.set_xticklabels([f"b={x}" for x in BUDGET_ORDER])
        ax.set_xlabel("Penalty Budget")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{title}, gamma={gamma_pen:.2f}")
        if ylim is not None:
            ax.set_ylim(*ylim)
        legend = ax.legend(frameon=True)
        style_legend(legend)
        suffix = str(gamma_pen).replace(".", "p")
        save_figure(fig, fig_dir / f"summary_{metric}_gamma{suffix}.png")
        save_figure(fig, fig_dir / f"summary_{metric}_gamma{suffix}.pdf")
        plt.close(fig)


def plot_trajectory_metric(traj: pd.DataFrame, metric: str, fig_dir: Path) -> None:
    title, ylabel, ylim, _ = PLOT_METRICS[metric]
    for gamma_pen, gamma_sub in traj.groupby("gamma_pen"):
        for budget_label in BUDGET_ORDER:
            sub = gamma_sub[gamma_sub["budget_label"] == budget_label]
            if sub.empty:
                continue
            fig, ax = make_figure()
            for cap_label in CAP_ORDER:
                line = sub[sub["cap_label"] == cap_label].sort_values("step")
                if line.empty:
                    continue
                x = line["step"].to_numpy()
                y = line[f"{metric}_mean"].to_numpy()
                yerr = line[f"{metric}_std"].to_numpy()
                ax.plot(
                    x,
                    y,
                    label=f"cap={cap_label}",
                    color=CAP_COLORS[cap_label],
                    marker=CAP_MARKERS[cap_label],
                    markevery=max(len(x) // 6, 1),
                    linewidth=2.8,
                    markersize=6,
                )
                ax.fill_between(x, y - yerr, y + yerr, color=CAP_COLORS[cap_label], alpha=0.12)
            ax.set_xlabel("Training Steps")
            ax.set_ylabel(ylabel)
            ax.set_title(f"{title}, gamma={gamma_pen:.2f}, b={budget_label}")
            if ylim is not None:
                ax.set_ylim(*ylim)
            legend = ax.legend(frameon=True)
            style_legend(legend)
            gamma_suffix = str(gamma_pen).replace(".", "p")
            budget_suffix = budget_label.replace(".", "p")
            save_figure(fig, fig_dir / f"trajectory_{metric}_gamma{gamma_suffix}_b{budget_suffix}.png")
            save_figure(fig, fig_dir / f"trajectory_{metric}_gamma{gamma_suffix}_b{budget_suffix}.pdf")
            plt.close(fig)


def time_to_thresholds(traj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, sub in traj.groupby(["gamma_pen", "budget_label", "cap_label"], dropna=False):
        gamma_pen, budget_label, cap_label = key
        sub = sub.sort_values("step")
        row = {
            "gamma_pen": gamma_pen,
            "budget_label": budget_label,
            "cap_label": cap_label,
        }
        checks = {
            "step_to_honest_endorse_0p80": ("honest_endorse_rate_mean", ">=", 0.80),
            "step_to_honest_endorse_0p90": ("honest_endorse_rate_mean", ">=", 0.90),
            "step_to_negative_reports_2p0": ("negative_reports_per_agent_mean", "<=", 2.0),
            "step_to_used_penalty_0p05": ("penalty_mass_used_mean", ">=", 0.05),
        }
        for out_col, (metric, op, threshold) in checks.items():
            if metric not in sub.columns:
                row[out_col] = np.nan
                continue
            mask = sub[metric] >= threshold if op == ">=" else sub[metric] <= threshold
            row[out_col] = float(sub.loc[mask, "step"].iloc[0]) if mask.any() else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def write_runtime_tables(job_manifest: str, runtime_sacct: str, out_dir: Path) -> None:
    if job_manifest and os.path.exists(job_manifest):
        manifest = pd.read_csv(job_manifest)
        manifest.to_csv(out_dir / "runtime_requested.csv", index=False)
    if runtime_sacct and os.path.exists(runtime_sacct):
        rows = []
        with open(runtime_sacct, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split("|")
                if len(parts) != 10:
                    continue
                rows.append({
                    "job_id": parts[0],
                    "job_name": parts[1],
                    "state": parts[2],
                    "elapsed": parts[3],
                    "elapsed_raw": parts[4],
                    "max_rss": parts[5],
                    "req_mem": parts[6],
                    "alloc_cpus": parts[7],
                    "nodes": parts[8],
                    "exit_code": parts[9],
                })
        if rows:
            pd.DataFrame(rows).to_csv(out_dir / "runtime_sacct_parsed.csv", index=False)


def write_markdown(summary: pd.DataFrame, thresholds: pd.DataFrame, out_dir: Path) -> None:
    def markdown_table(df: pd.DataFrame) -> str:
        str_df = df.fillna("").astype(str)
        headers = list(str_df.columns)
        rows = str_df.values.tolist()
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    compact_cols = [
        "gamma_pen",
        "budget_label",
        "cap_label",
        "honest_endorse_rate_mean",
        "negative_reports_per_agent_mean",
        "mean_pi_chain_mean",
        "penalty_mass_raw_mean",
        "penalty_mass_used_mean",
        "penalty_budget_used_mean",
        "penalty_clip_rate_mean",
        "n",
    ]
    compact = summary[compact_cols].copy()
    for col in compact_cols:
        if col.endswith("_mean"):
            compact[col] = compact[col].map(lambda x: f"{x:.4f}")
    best_honest = summary.loc[summary["honest_endorse_rate_mean"].idxmax()]
    best_neg = summary.loc[summary["negative_reports_per_agent_mean"].idxmin()]
    lines = [
        "# N50 E5 BEPP Budget/Cap Diagnostic Results",
        "",
        "Status: aggregated.",
        "",
        "Goal: test whether BEPP's weak standalone effect is caused by",
        "global penalty-budget or per-node loss-cap compression.",
        "",
        "Best late-window honest endorsement:",
        "",
        (
            f"- gamma={best_honest['gamma_pen']:.2f}, "
            f"budget={best_honest['budget_label']}, cap={best_honest['cap_label']}, "
            f"honest={best_honest['honest_endorse_rate_mean']:.4f}"
        ),
        "",
        "Lowest late-window negative reports:",
        "",
        (
            f"- gamma={best_neg['gamma_pen']:.2f}, "
            f"budget={best_neg['budget_label']}, cap={best_neg['cap_label']}, "
            f"neg_reports={best_neg['negative_reports_per_agent_mean']:.4f}"
        ),
        "",
        "Late-window summary:",
        "",
        markdown_table(compact),
        "",
        "Time-to-threshold diagnostics:",
        "",
        markdown_table(thresholds),
        "",
        "Artifacts:",
        "",
        "- `raw_combined.csv`",
        "- `seed_level.csv`",
        "- `summary.csv`",
        "- `trajectory_mean_std.csv`",
        "- `time_to_thresholds.csv`",
        "- `job_manifest.csv`",
        "- runtime tables when Slurm accounting is available",
        "- one metric per figure under `figures/`",
    ]
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train")
    parser.add_argument("--late-frac", type=float, default=0.2)
    parser.add_argument("--tag-prefix", default="e5b_N50_bepp_budget_cap_")
    parser.add_argument("--job-manifest", default="")
    parser.add_argument("--runtime-sacct", default="")
    parser.add_argument("--out-dir", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e5_bepp_budget_cap_diagnostic")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = load_results(args.results_root, args.tag_prefix)
    seed_df = seed_level_late(df, args.late_frac)
    summary = summary_from_seed(seed_df)
    traj = trajectory_aggregate(df)
    thresholds = time_to_thresholds(traj)

    df.to_csv(out_dir / "raw_combined.csv", index=False)
    seed_df.to_csv(out_dir / "seed_level.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    traj.to_csv(out_dir / "trajectory_mean_std.csv", index=False)
    thresholds.to_csv(out_dir / "time_to_thresholds.csv", index=False)
    write_runtime_tables(args.job_manifest, args.runtime_sacct, out_dir)

    for metric in PLOT_METRICS:
        plot_summary_metric(summary, metric, fig_dir)
    for metric in [
        "honest_endorse_rate",
        "negative_reports_per_agent",
        "mean_pi_chain",
        "penalty_mass_used",
        "penalty_clip_rate",
    ]:
        plot_trajectory_metric(traj, metric, fig_dir)
    write_markdown(summary, thresholds, out_dir)

    print(f"wrote E5 BEPP budget/cap diagnostic to {out_dir}")
    print(summary[[
        "gamma_pen",
        "budget_label",
        "cap_label",
        "honest_endorse_rate_mean",
        "negative_reports_per_agent_mean",
        "mean_pi_chain_mean",
        "penalty_mass_used_mean",
        "penalty_clip_rate_mean",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
