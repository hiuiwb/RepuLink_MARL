"""Aggregate and plot the official N50 E1 five-way full-game ablation."""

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

from experiments.common.plot_style import (
    FONT_SIZE,
    annotate_points,
    make_figure,
    save_figure,
    style_axes,
    style_legend,
)


CONDITIONS = [
    "forward",
    "bepp",
    "berp",
    "bepp_berp",
    "repulink",
]
CONDITION_LABELS = {
    "forward": "Forward Only",
    "bepp": "BEPP",
    "berp": "BERP",
    "bepp_berp": "BEPP+BERP",
    "repulink": "RepuLink",
}
CONDITION_COLORS = {
    "forward": "#666666",
    "bepp": "#D55E00",
    "berp": "#0072B2",
    "bepp_berp": "#009E73",
    "repulink": "#D62728",
}
CONDITION_LINE_WIDTHS = {
    "forward": 2.0,
    "bepp": 2.2,
    "berp": 2.2,
    "bepp_berp": 2.2,
    "repulink": 3.8,
}
CONDITION_MARKERS = {
    "forward": "o",
    "bepp": "s",
    "berp": "^",
    "bepp_berp": "D",
    "repulink": "*",
}
SR_ONLY_METRICS = {
    "mean_report_reliability",
    "mean_report_reliability_good_quality",
    "mean_report_reliability_bad_quality",
    "mean_report_reliability_truthful_action",
    "mean_report_reliability_dishonest_action",
    "audit_reports_per_agent",
    "audit_mismatch_rate",
    "mean_pi_rater",
    "mean_pi_rater_truthful_action",
    "mean_pi_rater_dishonest_action",
}
METRICS = [
    # Behavior outcomes.
    "good_service_rate",
    "bad_service_rate",
    "truthful_rating_rate",
    "dishonest_rating_rate",
    "malicious_reporting_rate",
    "positive_reports_per_agent",
    "negative_reports_per_agent",
    "honest_endorse_rate",
    "total_endorse_per_agent",
    "service_good_action_rate",
    "truthful_rating_action_rate",
    "endorse_action_density",
    # Strategic-reporting / SR diagnostics.
    "mean_report_reliability",
    "mean_report_reliability_good_quality",
    "mean_report_reliability_bad_quality",
    "mean_report_reliability_truthful_action",
    "mean_report_reliability_dishonest_action",
    "audit_reports_per_agent",
    "audit_mismatch_rate",
    # Mechanism signals.
    "mean_pi_rater",
    "mean_pi_rater_truthful_action",
    "mean_pi_rater_dishonest_action",
    "mean_pi_chain",
    "mean_pi_self_raw",
    "mean_pi_chain_good_quality",
    "mean_pi_chain_bad_quality",
    "mean_rho",
    "mean_rho_self",
    "mean_rho_good_quality",
    "mean_rho_bad_quality",
    "mean_neg_channel",
    "max_neg_channel",
    "mean_pos_channel",
    "max_pos_channel",
    "mean_pos_berp_channel",
    "max_pos_berp_channel",
    "penalty_budget_used",
    "penalty_clip_rate",
    "penalty_mass_raw",
    "penalty_mass_used",
    # Trust / reputation quality.
    "mean_alpha",
    "trust_min",
    "trust_max",
    "trust_row_sum_abs_error",
    "endorsement_density",
    "endorsement_churn_rate",
    "reputation_entropy",
    "reputation_gini",
    "R_good_mass",
    "R_bad_mass",
    "mean_R_good",
    "mean_R_bad",
    "reputation_auc_good",
    "precision_at_top_10pct",
    "precision_at_top_20pct",
    # Learning / reward / runtime-adjacent diagnostics.
    "mean_reward",
    "mean_reward_endorse",
    "mean_reward_service",
    "mean_reward_rating",
    "mean_service_payoff",
    "policy_loss",
    "value_loss",
    "entropy",
    "kl_to_init",
    "reputation_gap",
]
SUMMARY_PLOT_METRICS = {
    "good_service_rate": ("Good Service Rate", "Rate", (0.0, 1.02), "max"),
    "bad_service_rate": ("Bad Service Rate", "Rate", (0.0, 1.02), "min"),
    "truthful_rating_rate": ("Truthful Rating Rate", "Rate", (0.0, 1.02), "max"),
    "dishonest_rating_rate": ("Dishonest Rating Rate", "Rate", (0.0, 1.02), "min"),
    "malicious_reporting_rate": ("Malicious Reporting Rate", "Rate", (0.0, 1.02), "min"),
    "honest_endorse_rate": ("Honest Endorsement Rate", "Rate", (0.0, 1.02), "max"),
    "mean_report_reliability": ("Reporting Reliability", "Mean q", (0.0, 1.05), "max"),
    "total_endorse_per_agent": ("Endorsement Volume", "Edges per Agent", None, "none"),
    "endorsement_density": ("Endorsement Density", "Density", (0.0, 1.02), "none"),
    "endorsement_churn_rate": ("Endorsement Churn", "Changed Edge Share", (0.0, 1.02), "none"),
    "mean_pi_rater": ("Rater Penalty", "Mean psi", None, "none"),
    "mean_pi_chain": ("BEPP Chain Penalty", "Mean pi", None, "none"),
    "mean_rho": ("BERP Reward", "Mean rho", None, "none"),
    "mean_neg_channel": ("Negative Channel", "Mean Signal", None, "none"),
    "mean_pos_berp_channel": ("BERP Positive Channel", "Mean Signal", None, "none"),
    "trust_row_sum_abs_error": ("Trust Row-Stochastic Error", "Mean Abs Error", None, "min"),
    "reputation_entropy": ("Reputation Entropy", "Normalized Entropy", (0.0, 1.02), "none"),
    "reputation_gini": ("Reputation Gini", "Gini", (0.0, 1.02), "none"),
    "kl_to_init": ("Policy Shift", "KL to Init", None, "none"),
}
TRAJECTORY_PLOT_METRICS = [
    "good_service_rate",
    "bad_service_rate",
    "truthful_rating_rate",
    "dishonest_rating_rate",
    "honest_endorse_rate",
    "mean_report_reliability",
    "mean_pi_rater",
    "mean_pi_chain",
    "mean_rho",
    "mean_neg_channel",
    "mean_pos_berp_channel",
    "trust_row_sum_abs_error",
    "endorsement_churn_rate",
    "total_endorse_per_agent",
]


def condition_rank(condition: str) -> int:
    try:
        return CONDITIONS.index(str(condition))
    except ValueError:
        return len(CONDITIONS)


def infer_condition(tag: str) -> str:
    for condition in sorted(CONDITIONS, key=len, reverse=True):
        if f"_{condition}_s" in tag:
            return condition
    return "unknown"


def conditions_for_metric(metric: str) -> list[str]:
    if metric in SR_ONLY_METRICS:
        return ["repulink"]
    return CONDITIONS


def clean_figure_dir(fig_dir: Path) -> None:
    for pattern in ("summary_*.png", "summary_*.pdf", "trajectory_*.png", "trajectory_*.pdf"):
        for path in fig_dir.glob(pattern):
            path.unlink()


def load_results(results_root: str, tag_prefix: str) -> pd.DataFrame:
    pattern = os.path.join(results_root, "full_game", f"{tag_prefix}*", "seed*.csv")
    frames = []
    for csv_path in sorted(glob.glob(pattern)):
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        tag_dir = os.path.basename(os.path.dirname(csv_path))
        df["tag_dir"] = tag_dir
        df["condition"] = infer_condition(tag_dir)
        frames.append(df)
    if not frames:
        raise SystemExit(f"no official N50 E1 CSVs found under {results_root}")
    out = pd.concat(frames, ignore_index=True)
    unknown = sorted(set(out.loc[out["condition"] == "unknown", "tag_dir"]))
    if unknown:
        raise SystemExit(f"could not infer condition from tags: {unknown[:5]}")
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["condition_rank", "seed", "step"])


def seed_level_late(df: pd.DataFrame, late_frac: float) -> pd.DataFrame:
    rows = []
    group_cols = [
        "condition",
        "env",
        "bad_service_payoff",
        "audit_rate",
        "rater_penalty",
        "audit_eta",
        "mechanism",
        "report_reliability_mode",
        "reward_routing",
        "berp_positive_source",
        "berp_q_threshold",
        "seed",
    ]
    for key, sub in df.groupby(group_cols, dropna=False):
        (
            condition,
            env,
            payoff,
            audit_rate,
            rater_penalty,
            audit_eta,
            mechanism,
            report_mode,
            reward_routing,
            berp_positive_source,
            berp_q_threshold,
            seed,
        ) = key
        sub = sub.sort_values("step")
        cutoff = max(int(len(sub) * (1.0 - late_frac)), 0)
        late = sub.iloc[cutoff:]
        row = {
            "scale": "N50",
            "condition": str(condition),
            "label": CONDITION_LABELS.get(str(condition), str(condition)),
            "env": str(env),
            "bad_service_payoff": float(payoff),
            "audit_rate": float(audit_rate),
            "rater_penalty": float(rater_penalty),
            "audit_eta": float(audit_eta),
            "mechanism": str(mechanism),
            "report_reliability_mode": str(report_mode),
            "reward_routing": str(reward_routing),
            "berp_positive_source": str(berp_positive_source),
            "berp_q_threshold": float(berp_q_threshold),
            "seed": int(seed),
            "tag": str(sub["tag"].iloc[0]),
        }
        for metric in METRICS:
            row[metric] = float(late[metric].mean()) if metric in late.columns else float("nan")
        if str(report_mode) not in ("downweight", "downweight_penalty"):
            for metric in SR_ONLY_METRICS:
                row[metric] = float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["condition_rank", "seed"])


def summary_from_seed(seed_df: pd.DataFrame) -> pd.DataFrame:
    agg_map = {}
    for metric in METRICS:
        agg_map[f"{metric}_mean"] = (metric, "mean")
        agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        seed_df
        .groupby([
            "scale",
            "condition",
            "label",
            "env",
            "bad_service_payoff",
            "audit_rate",
            "rater_penalty",
            "audit_eta",
            "mechanism",
            "report_reliability_mode",
            "reward_routing",
            "berp_positive_source",
            "berp_q_threshold",
        ], dropna=False)
        .agg(**agg_map, n=("seed", "count"))
        .reset_index()
    )
    std_cols = [f"{metric}_std" for metric in METRICS if f"{metric}_std" in out.columns]
    if std_cols:
        out[std_cols] = out[std_cols].fillna(0.0)
    out = out.copy()
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["condition_rank"])


def trajectory_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    agg_map = {}
    for metric in METRICS:
        if metric in df.columns:
            agg_map[f"{metric}_mean"] = (metric, "mean")
            agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        df
        .groupby(["condition", "step"], dropna=False)
        .agg(**agg_map, n=("seed", "nunique"))
        .reset_index()
    )
    missing = {}
    for metric in METRICS:
        mean_col = f"{metric}_mean"
        std_col = f"{metric}_std"
        if mean_col not in out.columns:
            missing[mean_col] = np.nan
        if std_col not in out.columns:
            missing[std_col] = np.nan
    if missing:
        out = pd.concat([out, pd.DataFrame(missing, index=out.index)], axis=1)
    std_cols = [f"{metric}_std" for metric in METRICS if f"{metric}_std" in out.columns]
    if std_cols:
        out[std_cols] = out[std_cols].fillna(0.0)
    out = out.copy()
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["condition_rank", "step"])


def plot_summary_metric(summary: pd.DataFrame, metric: str, out_dir: Path) -> None:
    title, ylabel, ylim, annotate_mode = SUMMARY_PLOT_METRICS[metric]
    fig, ax = make_figure(grid=True)
    conditions = conditions_for_metric(metric)
    x = np.arange(len(conditions), dtype=float)
    means = []
    stds = []
    colors = []
    for condition in conditions:
        sub = summary[summary["condition"] == condition]
        means.append(float(sub[f"{metric}_mean"].iloc[0]) if not sub.empty else np.nan)
        stds.append(float(sub[f"{metric}_std"].iloc[0]) if not sub.empty else 0.0)
        colors.append(CONDITION_COLORS[condition])
    bars = ax.bar(x, means, color=colors, alpha=0.92, edgecolor="#222222", linewidth=0.8)
    for bar, condition in zip(bars, conditions):
        if condition == "repulink":
            bar.set_edgecolor("#000000")
            bar.set_linewidth(2.0)
    ax.errorbar(x, means, yerr=stds, fmt="none", color="#222222", linewidth=1.2, capsize=4)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Condition")
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in conditions], rotation=30, ha="right")
    if ylim is not None:
        ax.set_ylim(*ylim)
    style_axes(ax)
    if annotate_mode in ("min", "max") and np.isfinite(means).any():
        idx = int(np.nanargmin(means) if annotate_mode == "min" else np.nanargmax(means))
        annotate_points(ax, [x[idx]], [means[idx]], ["best"], offset=(4, 8))
    save_figure(fig, out_dir / f"summary_{metric}.png")
    save_figure(fig, out_dir / f"summary_{metric}.pdf")
    plt.close(fig)


def plot_trajectory_metric(traj: pd.DataFrame, metric: str, out_dir: Path) -> None:
    title, ylabel, ylim, _ = SUMMARY_PLOT_METRICS.get(metric, (metric, metric, None, "none"))
    fig, ax = make_figure(grid=True)
    for condition in conditions_for_metric(metric):
        sub = traj[traj["condition"] == condition].sort_values("step")
        if sub.empty:
            continue
        x = sub["step"].to_numpy()
        mean = sub[f"{metric}_mean"].to_numpy()
        std = sub[f"{metric}_std"].to_numpy()
        markevery = max(len(x) // 8, 1)
        ax.plot(
            x,
            mean,
            color=CONDITION_COLORS[condition],
            linewidth=CONDITION_LINE_WIDTHS[condition],
            marker=CONDITION_MARKERS[condition],
            markersize=9 if condition == "repulink" else 5.5,
            markevery=markevery,
            label=CONDITION_LABELS[condition],
        )
        ax.fill_between(x, mean - std, mean + std, color=CONDITION_COLORS[condition], alpha=0.12, linewidth=0)
    ax.set_title(title)
    ax.set_xlabel("Training Step")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    style_axes(ax)
    legend = ax.legend(frameon=False, ncol=1)
    style_legend(legend)
    save_figure(fig, out_dir / f"trajectory_{metric}.png")
    save_figure(fig, out_dir / f"trajectory_{metric}.pdf")
    plt.close(fig)


def parse_sacct_raw(path: str) -> pd.DataFrame:
    if not path or not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    cols = [
        "job_id_raw",
        "job_name",
        "state",
        "elapsed",
        "elapsed_raw",
        "max_rss",
        "req_mem",
        "alloc_cpus",
        "nodes",
        "exit_code",
    ]
    df = pd.read_csv(path, sep="|", header=None, names=cols, dtype=str)
    df = df[df["job_id_raw"].notna()].copy()
    df = df[~df["job_id_raw"].str.contains(r"\.", regex=True)].copy()
    df["job_id"] = df["job_id_raw"].astype(str)
    return df.drop(columns=["job_id_raw"])


def write_runtime_tables(job_manifest: str, runtime_sacct: str, out_dir: Path) -> None:
    manifest = pd.DataFrame()
    if job_manifest and os.path.exists(job_manifest):
        manifest = pd.read_csv(job_manifest, dtype=str)
        manifest.to_csv(out_dir / "job_manifest.csv", index=False)
        manifest.to_csv(out_dir / "runtime_requested.csv", index=False)

    sacct = parse_sacct_raw(runtime_sacct)
    if not sacct.empty:
        sacct.to_csv(out_dir / "runtime_sacct_parsed.csv", index=False)

    if not manifest.empty and not sacct.empty:
        merged = manifest.merge(sacct, on="job_id", how="left")
        merged.to_csv(out_dir / "runtime_summary.csv", index=False)
    elif not manifest.empty:
        manifest.to_csv(out_dir / "runtime_summary.csv", index=False)
    elif not sacct.empty:
        sacct.to_csv(out_dir / "runtime_summary.csv", index=False)


def write_markdown_summary(summary: pd.DataFrame, out_dir: Path) -> None:
    cols = [
        "label",
        "good_service_rate_mean",
        "bad_service_rate_mean",
        "truthful_rating_rate_mean",
        "dishonest_rating_rate_mean",
        "honest_endorse_rate_mean",
        "mean_report_reliability_mean",
        "mean_pi_rater_mean",
        "mean_pi_chain_mean",
        "mean_rho_mean",
        "n",
    ]
    table = summary[cols].copy()
    table = table.rename(columns={
        "label": "condition",
        "good_service_rate_mean": "good_service",
        "bad_service_rate_mean": "bad_service",
        "truthful_rating_rate_mean": "truthful_rating",
        "dishonest_rating_rate_mean": "dishonest_rating",
        "honest_endorse_rate_mean": "honest_endorse",
        "mean_report_reliability_mean": "q_report",
        "mean_pi_rater_mean": "psi",
        "mean_pi_chain_mean": "pi",
        "mean_rho_mean": "rho",
    })
    for col in table.columns:
        if col not in ("condition", "n"):
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    header = "| " + " | ".join(table.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in table.to_numpy()]
    text = [
        "# N50 E1 Five-Way Full-Game Ablation Results",
        "",
        "Status: aggregated.",
        "",
        header,
        sep,
        *rows,
        "",
        "Artifacts:",
        "",
        "- `seed_level.csv`",
        "- `summary.csv`",
        "- `trajectory_mean_std.csv`",
        "- `job_manifest.csv`",
        "- `runtime_summary.csv` when manifest or Slurm accounting is available",
        "- one metric per figure under `figures/`",
        "",
    ]
    (out_dir / "results.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train")
    parser.add_argument("--late-frac", type=float, default=0.2)
    parser.add_argument("--tag-prefix", default="e1_N50_5way_")
    parser.add_argument("--job-manifest", default="")
    parser.add_argument("--runtime-sacct", default="")
    parser.add_argument("--out-dir", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e1_5way_ablation")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    clean_figure_dir(fig_dir)

    df = load_results(args.results_root, args.tag_prefix)
    seed_df = seed_level_late(df, args.late_frac)
    summary = summary_from_seed(seed_df)
    traj = trajectory_aggregate(df)

    df.to_csv(out_dir / "raw_combined.csv", index=False)
    seed_df.to_csv(out_dir / "seed_level.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    traj.to_csv(out_dir / "trajectory_mean_std.csv", index=False)
    write_runtime_tables(args.job_manifest, args.runtime_sacct, out_dir)

    for metric in SUMMARY_PLOT_METRICS:
        plot_summary_metric(summary, metric, fig_dir)
    for metric in TRAJECTORY_PLOT_METRICS:
        plot_trajectory_metric(traj, metric, fig_dir)
    write_markdown_summary(summary, out_dir)

    print(f"wrote official N50 E1 results to {out_dir}")
    print(summary[["condition", "bad_service_rate_mean", "dishonest_rating_rate_mean", "honest_endorse_rate_mean", "mean_report_reliability_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
