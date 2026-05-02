"""Aggregate and plot the official N50 E4 BEPP service-accountability sweep."""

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
    annotate_points,
    make_figure,
    save_figure,
    style_legend,
)


CONDITIONS = ["forward", "berp", "bepp", "bepp_berp"]
CONDITION_LABELS = {
    "forward": "Forward Only",
    "berp": "BERP",
    "bepp": "BEPP",
    "bepp_berp": "BEPP+BERP",
}
CONDITION_COLORS = {
    "forward": "#666666",
    "berp": "#0072B2",
    "bepp": "#D55E00",
    "bepp_berp": "#D62728",
}
CONDITION_LINE_WIDTHS = {
    "forward": 2.0,
    "berp": 2.2,
    "bepp": 2.6,
    "bepp_berp": 3.6,
}
CONDITION_MARKERS = {
    "forward": "o",
    "berp": "^",
    "bepp": "s",
    "bepp_berp": "*",
}
PRIMARY_TRAJECTORY_CONDITION = "bepp_berp"
PRIMARY_TRAJECTORY_LABEL = "RepuLink"
PAYOFF_COLORS = {
    0.005: "#7F7F7F",
    0.01: "#D62728",
    0.02: "#0072B2",
}
PAYOFF_MARKERS = {
    0.005: "o",
    0.01: "*",
    0.02: "s",
}
PAYOFF_LINE_WIDTHS = {
    0.005: 2.2,
    0.01: 3.8,
    0.02: 2.6,
}
METRICS = [
    "good_service_rate",
    "bad_service_rate",
    "honest_endorse_rate",
    "total_endorse_per_agent",
    "service_good_action_rate",
    "endorse_action_density",
    "positive_reports_per_agent",
    "negative_reports_per_agent",
    "mean_pi_chain",
    "mean_pi_self_raw",
    "mean_rho",
    "mean_rho_self",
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
    "mean_alpha",
    "trust_row_sum_abs_error",
    "endorsement_density",
    "endorsement_churn_rate",
    "reputation_entropy",
    "reputation_gini",
    "R_good_mass",
    "R_bad_mass",
    "mean_R_good",
    "mean_R_bad",
    "reputation_gap",
    "mean_reward",
    "mean_reward_endorse",
    "mean_reward_service",
    "mean_service_payoff",
    "policy_loss",
    "value_loss",
    "entropy",
    "kl_to_init",
]
SUMMARY_PLOT_METRICS = {
    "bad_service_rate": ("Bad Service Rate", "Rate", (0.0, 1.02), "min"),
    "good_service_rate": ("Good Service Rate", "Rate", (0.0, 1.02), "max"),
    "honest_endorse_rate": ("Honest Endorsement Rate", "Rate", (0.0, 1.02), "max"),
    "total_endorse_per_agent": ("Endorsement Volume", "Edges per Agent", None, "none"),
    "endorsement_density": ("Endorsement Density", "Density", (0.0, 1.02), "none"),
    "endorsement_churn_rate": ("Endorsement Churn", "Changed Edge Share", (0.0, 1.02), "none"),
    "mean_pi_chain": ("BEPP Chain Penalty", "Mean pi", None, "none"),
    "mean_neg_channel": ("Negative Channel", "Mean Signal", None, "none"),
    "penalty_budget_used": ("Penalty Budget Used", "Fraction", (0.0, 1.05), "none"),
    "penalty_clip_rate": ("Penalty Clip Rate", "Rate", (0.0, 1.02), "none"),
    "mean_rho": ("BERP Reward", "Mean rho", None, "none"),
    "mean_pos_berp_channel": ("BERP Positive Channel", "Mean Signal", None, "none"),
    "mean_reward_service": ("Service Head Reward", "Mean Reward", None, "none"),
    "mean_service_payoff": ("Service Payoff", "Mean Payoff", None, "none"),
    "trust_row_sum_abs_error": ("Trust Row-Stochastic Error", "Mean Abs Error", None, "min"),
    "kl_to_init": ("Policy Shift", "KL to Init", None, "none"),
}
TRAJECTORY_PLOT_METRICS = [
    "bad_service_rate",
    "good_service_rate",
    "honest_endorse_rate",
    "total_endorse_per_agent",
    "mean_pi_chain",
    "mean_neg_channel",
    "penalty_budget_used",
    "penalty_clip_rate",
    "mean_rho",
    "mean_pos_berp_channel",
    "mean_reward_service",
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


def clean_figure_dir(fig_dir: Path) -> None:
    for pattern in ("summary_*.png", "summary_*.pdf", "trajectory_*.png", "trajectory_*.pdf"):
        for path in fig_dir.glob(pattern):
            path.unlink()


def load_results(results_root: str, tag_prefix: str) -> pd.DataFrame:
    pattern = os.path.join(results_root, "service_game", f"{tag_prefix}*", "seed*.csv")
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
        raise SystemExit(f"no official N50 E4 CSVs found under {results_root}")
    out = pd.concat(frames, ignore_index=True)
    unknown = sorted(set(out.loc[out["condition"] == "unknown", "tag_dir"]))
    if unknown:
        raise SystemExit(f"could not infer condition from tags: {unknown[:5]}")
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["bad_service_payoff", "condition_rank", "seed", "step"])


def seed_level_late(df: pd.DataFrame, late_frac: float) -> pd.DataFrame:
    rows = []
    group_cols = [
        "condition",
        "env",
        "bad_service_payoff",
        "good_service_payoff",
        "mechanism",
        "reward_routing",
        "berp_positive_source",
        "berp_q_threshold",
        "gamma_pen",
        "gamma_rew",
        "penalty_budget",
        "max_loss_fraction",
        "seed",
    ]
    for key, sub in df.groupby(group_cols, dropna=False):
        (
            condition,
            env,
            bad_payoff,
            good_payoff,
            mechanism,
            reward_routing,
            berp_positive_source,
            berp_q_threshold,
            gamma_pen,
            gamma_rew,
            penalty_budget,
            max_loss_fraction,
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
            "bad_service_payoff": float(bad_payoff),
            "good_service_payoff": float(good_payoff),
            "mechanism": str(mechanism),
            "reward_routing": str(reward_routing),
            "berp_positive_source": str(berp_positive_source),
            "berp_q_threshold": float(berp_q_threshold),
            "gamma_pen": float(gamma_pen),
            "gamma_rew": float(gamma_rew),
            "penalty_budget": float(penalty_budget),
            "max_loss_fraction": float(max_loss_fraction),
            "seed": int(seed),
            "tag": str(sub["tag"].iloc[0]),
        }
        for metric in METRICS:
            row[metric] = float(late[metric].mean()) if metric in late.columns else float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["bad_service_payoff", "condition_rank", "seed"])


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
            "good_service_payoff",
            "mechanism",
            "reward_routing",
            "berp_positive_source",
            "berp_q_threshold",
            "gamma_pen",
            "gamma_rew",
            "penalty_budget",
            "max_loss_fraction",
        ], dropna=False)
        .agg(**agg_map, n=("seed", "count"))
        .reset_index()
    )
    std_cols = [f"{metric}_std" for metric in METRICS if f"{metric}_std" in out.columns]
    if std_cols:
        out[std_cols] = out[std_cols].fillna(0.0)
    out = out.copy()
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["bad_service_payoff", "condition_rank"])


def trajectory_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    agg_map = {}
    for metric in METRICS:
        if metric in df.columns:
            agg_map[f"{metric}_mean"] = (metric, "mean")
            agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        df
        .groupby(["condition", "bad_service_payoff", "step"], dropna=False)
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
    return out.sort_values(["bad_service_payoff", "condition_rank", "step"])


def time_to_thresholds(traj: pd.DataFrame) -> pd.DataFrame:
    checks = [
        ("good_service_rate", ">=", 0.90, "step_to_good_service_0p90"),
        ("good_service_rate", ">=", 0.95, "step_to_good_service_0p95"),
        ("bad_service_rate", "<=", 0.10, "step_to_bad_service_0p10"),
        ("bad_service_rate", "<=", 0.05, "step_to_bad_service_0p05"),
        ("honest_endorse_rate", ">=", 0.90, "step_to_honest_endorse_0p90"),
    ]
    rows = []
    for (condition, payoff), sub in traj.groupby(["condition", "bad_service_payoff"], dropna=False):
        sub = sub.sort_values("step")
        row = {
            "condition": str(condition),
            "label": CONDITION_LABELS.get(str(condition), str(condition)),
            "bad_service_payoff": float(payoff),
        }
        for metric, op, threshold, out_col in checks:
            mean_col = f"{metric}_mean"
            if mean_col not in sub.columns:
                row[out_col] = np.nan
                continue
            if op == ">=":
                hit = sub[sub[mean_col] >= threshold]
            else:
                hit = sub[sub[mean_col] <= threshold]
            row[out_col] = float(hit["step"].iloc[0]) if not hit.empty else np.nan
        rows.append(row)
    out = pd.DataFrame(rows)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["bad_service_payoff", "condition_rank"])


def plot_summary_metric(summary: pd.DataFrame, metric: str, out_dir: Path) -> None:
    title, ylabel, ylim, annotate_mode = SUMMARY_PLOT_METRICS[metric]
    fig, ax = make_figure(grid=True)
    for condition in CONDITIONS:
        sub = summary[summary["condition"] == condition].sort_values("bad_service_payoff")
        if sub.empty:
            continue
        x = sub["bad_service_payoff"].to_numpy(dtype=float)
        mean = sub[f"{metric}_mean"].to_numpy(dtype=float)
        std = sub[f"{metric}_std"].to_numpy(dtype=float)
        ax.errorbar(
            x,
            mean,
            yerr=std,
            color=CONDITION_COLORS[condition],
            linewidth=CONDITION_LINE_WIDTHS[condition],
            marker=CONDITION_MARKERS[condition],
            markersize=10 if condition == "bepp_berp" else 6,
            capsize=4,
            label=CONDITION_LABELS[condition],
        )
    ax.axvline(0.01, color="#222222", linestyle=":", linewidth=1.3, alpha=0.65)
    ax.set_title(title)
    ax.set_xlabel("Bad-Service Payoff")
    ax.set_ylabel(ylabel)
    ax.set_xticks(sorted(summary["bad_service_payoff"].dropna().unique()))
    if ylim is not None:
        ax.set_ylim(*ylim)
    legend = ax.legend(frameon=False)
    style_legend(legend)
    if annotate_mode in ("min", "max"):
        sub = summary[np.isfinite(summary[f"{metric}_mean"])].copy()
        if not sub.empty:
            idx = sub[f"{metric}_mean"].idxmin() if annotate_mode == "min" else sub[f"{metric}_mean"].idxmax()
            best = sub.loc[idx]
            annotate_points(
                ax,
                [float(best["bad_service_payoff"])],
                [float(best[f"{metric}_mean"])],
                ["best"],
                offset=(4, 8),
            )
    save_figure(fig, out_dir / f"summary_{metric}.png")
    save_figure(fig, out_dir / f"summary_{metric}.pdf")
    plt.close(fig)


def plot_trajectory_metric(traj: pd.DataFrame, metric: str, out_dir: Path) -> None:
    title, ylabel, ylim, _ = SUMMARY_PLOT_METRICS.get(metric, (metric, metric, None, "none"))
    fig, ax = make_figure(grid=True)
    base = traj[traj["condition"] == PRIMARY_TRAJECTORY_CONDITION]
    for payoff in sorted(base["bad_service_payoff"].dropna().unique()):
        payoff = float(payoff)
        sub = base[np.isclose(base["bad_service_payoff"], payoff)].sort_values("step")
        if sub.empty:
            continue
        x = sub["step"].to_numpy()
        mean = sub[f"{metric}_mean"].to_numpy()
        std = sub[f"{metric}_std"].to_numpy()
        markevery = max(len(x) // 8, 1)
        rounded = round(payoff, 3)
        color = PAYOFF_COLORS.get(rounded, "#333333")
        marker = PAYOFF_MARKERS.get(rounded, "o")
        linewidth = PAYOFF_LINE_WIDTHS.get(rounded, 2.4)
        label = rf"payoff={payoff:g}"
        if np.isclose(payoff, 0.01):
            label = rf"payoff={payoff:g} (default)"
        ax.plot(
            x,
            mean,
            color=color,
            linewidth=linewidth,
            marker=marker,
            markersize=9 if np.isclose(payoff, 0.01) else 5.5,
            markevery=markevery,
            label=label,
        )
        ax.fill_between(x, mean - std, mean + std, color=color, alpha=0.11, linewidth=0)
    ax.set_title(rf"{PRIMARY_TRAJECTORY_LABEL} {title}")
    ax.set_xlabel("Training Step")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    legend = ax.legend(frameon=False)
    style_legend(legend)
    save_figure(fig, out_dir / f"trajectory_replink_payoff_sweep_{metric}.png")
    save_figure(fig, out_dir / f"trajectory_replink_payoff_sweep_{metric}.pdf")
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


def write_markdown_summary(summary: pd.DataFrame, thresholds: pd.DataFrame, out_dir: Path) -> None:
    cols = [
        "bad_service_payoff",
        "label",
        "good_service_rate_mean",
        "bad_service_rate_mean",
        "honest_endorse_rate_mean",
        "mean_pi_chain_mean",
        "mean_neg_channel_mean",
        "total_endorse_per_agent_mean",
        "n",
    ]
    table = summary[cols].copy()
    table = table.rename(columns={
        "bad_service_payoff": "payoff",
        "label": "condition",
        "good_service_rate_mean": "good_service",
        "bad_service_rate_mean": "bad_service",
        "honest_endorse_rate_mean": "honest_endorse",
        "mean_pi_chain_mean": "pi_chain",
        "mean_neg_channel_mean": "neg_channel",
        "total_endorse_per_agent_mean": "endorse_vol",
    })
    for col in table.columns:
        if col not in ("condition", "n"):
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    header = "| " + " | ".join(table.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in table.to_numpy()]

    threshold_cols = [
        "bad_service_payoff",
        "label",
        "step_to_good_service_0p90",
        "step_to_bad_service_0p10",
        "step_to_honest_endorse_0p90",
    ]
    thresh = thresholds[threshold_cols].copy()
    thresh = thresh.rename(columns={
        "bad_service_payoff": "payoff",
        "label": "condition",
        "step_to_good_service_0p90": "good90",
        "step_to_bad_service_0p10": "bad10",
        "step_to_honest_endorse_0p90": "endorse90",
    })
    for col in thresh.columns:
        if col != "condition":
            thresh[col] = thresh[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.0f}" if col != "payoff" else f"{float(x):.4f}")
    t_header = "| " + " | ".join(thresh.columns) + " |"
    t_sep = "| " + " | ".join(["---"] * len(thresh.columns)) + " |"
    t_rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in thresh.to_numpy()]

    text = [
        "# N50 E4 BEPP Service Accountability Results",
        "",
        "Status: aggregated.",
        "",
        "This service-game run uses truthful feedback, so SR is intentionally inactive.",
        "Paper-facing trajectory figures plot the service-game RepuLink mechanism",
        "(BEPP+BERP, with SR inactive) across bad-service payoff values.",
        "",
        "Late-window summary:",
        "",
        header,
        sep,
        *rows,
        "",
        "Time-to-threshold diagnostics:",
        "",
        t_header,
        t_sep,
        *t_rows,
        "",
        "Artifacts:",
        "",
        "- `seed_level.csv`",
        "- `summary.csv`",
        "- `trajectory_mean_std.csv`",
        "- `time_to_thresholds.csv`",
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
    parser.add_argument("--tag-prefix", default="e4_N50_beppsvc_")
    parser.add_argument("--job-manifest", default="")
    parser.add_argument("--runtime-sacct", default="")
    parser.add_argument("--out-dir", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e4_bepp_service_accountability")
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
    thresholds = time_to_thresholds(traj)

    df.to_csv(out_dir / "raw_combined.csv", index=False)
    seed_df.to_csv(out_dir / "seed_level.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    traj.to_csv(out_dir / "trajectory_mean_std.csv", index=False)
    thresholds.to_csv(out_dir / "time_to_thresholds.csv", index=False)
    write_runtime_tables(args.job_manifest, args.runtime_sacct, out_dir)

    for metric in SUMMARY_PLOT_METRICS:
        plot_summary_metric(summary, metric, fig_dir)
    for metric in TRAJECTORY_PLOT_METRICS:
        plot_trajectory_metric(traj, metric, fig_dir)
    write_markdown_summary(summary, thresholds, out_dir)

    print(f"wrote official N50 E4 results to {out_dir}")
    cols = [
        "condition",
        "bad_service_payoff",
        "good_service_rate_mean",
        "bad_service_rate_mean",
        "honest_endorse_rate_mean",
        "mean_pi_chain_mean",
    ]
    print(summary[cols].to_string(index=False))


if __name__ == "__main__":
    main()
