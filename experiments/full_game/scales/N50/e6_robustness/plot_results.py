"""Aggregate and plot the official N50 E6 full-game robustness sweeps."""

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

from experiments.common.plot_style import annotate_points, make_figure, save_figure, style_axes, style_legend


CONDITIONS = ["forward", "bepp_berp", "repulink"]
CONDITION_LABELS = {
    "forward": "Forward",
    "bepp_berp": "BEPP+BERP",
    "repulink": "RepuLink",
}
CONDITION_COLORS = {
    "forward": "#666666",
    "bepp_berp": "#009E73",
    "repulink": "#D62728",
}
CONDITION_MARKERS = {
    "forward": "o",
    "bepp_berp": "D",
    "repulink": "*",
}
CONDITION_LINE_WIDTHS = {
    "forward": 2.0,
    "bepp_berp": 2.5,
    "repulink": 3.8,
}
SR_ONLY_METRICS = {
    "mean_report_reliability",
    "mean_pi_rater",
    "audit_reports_per_agent",
    "audit_mismatch_rate",
}
METRICS = [
    "good_service_rate",
    "bad_service_rate",
    "truthful_rating_rate",
    "dishonest_rating_rate",
    "malicious_reporting_rate",
    "honest_endorse_rate",
    "total_endorse_per_agent",
    "mean_report_reliability",
    "audit_reports_per_agent",
    "audit_mismatch_rate",
    "mean_pi_rater",
    "mean_pi_chain",
    "mean_rho",
    "mean_neg_channel",
    "mean_pos_berp_channel",
    "penalty_budget_used",
    "penalty_clip_rate",
    "penalty_mass_used",
    "trust_row_sum_abs_error",
    "reputation_auc_good",
    "precision_at_top_10pct",
    "precision_at_top_20pct",
    "mean_reward",
    "kl_to_init",
    "reputation_gap",
]
SUMMARY_PLOT_METRICS = {
    "bad_service_rate": ("Bad Service Rate", "Rate", (0.0, 1.02), "min"),
    "dishonest_rating_rate": ("Dishonest Rating Rate", "Rate", (0.0, 1.02), "min"),
    "honest_endorse_rate": ("Honest Endorsement Rate", "Rate", (0.0, 1.02), "max"),
    "mean_report_reliability": ("Reporting Reliability", "Mean q", (0.0, 1.05), "max"),
    "mean_pi_rater": ("Rater Penalty", "Mean psi", None, "none"),
    "mean_pi_chain": ("BEPP Chain Penalty", "Mean pi", None, "none"),
    "mean_rho": ("BERP Reward", "Mean rho", None, "none"),
    "penalty_budget_used": ("Penalty Budget Used", "Fraction", (0.0, 1.05), "none"),
    "trust_row_sum_abs_error": ("Trust Row-Stochastic Error", "Mean Abs Error", None, "min"),
    "reputation_auc_good": ("Good-Node Reputation AUC", "AUC", (0.0, 1.02), "max"),
    "precision_at_top_10pct": ("Top 10% Good Precision", "Precision", (0.0, 1.02), "max"),
}
TRAJECTORY_PLOT_METRICS = [
    "bad_service_rate",
    "dishonest_rating_rate",
    "honest_endorse_rate",
    "mean_report_reliability",
    "mean_pi_chain",
    "mean_rho",
]
SWEEP_LABELS = {
    "audit": "Audit Rate",
    "payoff": "Bad-Service Payoff",
}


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


def infer_sweep(tag: str) -> str:
    if "_audit_v" in tag:
        return "audit"
    if "_payoff_v" in tag:
        return "payoff"
    return "unknown"


def value_label(value: float) -> str:
    return f"{float(value):g}".replace(".", "p")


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
        df["sweep_name"] = infer_sweep(tag_dir)
        frames.append(df)
    if not frames:
        raise SystemExit(f"no official N50 E6 CSVs found under {results_root}")
    out = pd.concat(frames, ignore_index=True)
    unknown_conditions = sorted(set(out.loc[out["condition"] == "unknown", "tag_dir"]))
    unknown_sweeps = sorted(set(out.loc[out["sweep_name"] == "unknown", "tag_dir"]))
    if unknown_conditions:
        raise SystemExit(f"could not infer condition from tags: {unknown_conditions[:5]}")
    if unknown_sweeps:
        raise SystemExit(f"could not infer sweep from tags: {unknown_sweeps[:5]}")
    out["sweep_value"] = np.where(
        out["sweep_name"] == "audit",
        out["audit_rate"].astype(float),
        out["bad_service_payoff"].astype(float),
    )
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["sweep_name", "sweep_value", "condition_rank", "seed", "step"])


def seed_level_late(df: pd.DataFrame, late_frac: float) -> pd.DataFrame:
    rows = []
    group_cols = [
        "sweep_name",
        "sweep_value",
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
            sweep_name,
            sweep_value,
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
            "sweep_name": str(sweep_name),
            "sweep_value": float(sweep_value),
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
    return out.sort_values(["sweep_name", "sweep_value", "condition_rank", "seed"])


def summary_from_seed(seed_df: pd.DataFrame) -> pd.DataFrame:
    agg_map = {}
    for metric in METRICS:
        agg_map[f"{metric}_mean"] = (metric, "mean")
        agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        seed_df
        .groupby([
            "scale",
            "sweep_name",
            "sweep_value",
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
    std_cols = [c for c in out.columns if c.endswith("_std")]
    out[std_cols] = out[std_cols].fillna(0.0)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["sweep_name", "sweep_value", "condition_rank"])


def trajectory_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    agg_map = {}
    for metric in METRICS:
        if metric in df.columns:
            agg_map[f"{metric}_mean"] = (metric, "mean")
            agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        df
        .groupby(["sweep_name", "sweep_value", "condition", "step"], dropna=False)
        .agg(**agg_map, n=("seed", "nunique"))
        .reset_index()
    )
    for metric in METRICS:
        if f"{metric}_mean" not in out.columns:
            out[f"{metric}_mean"] = np.nan
        if f"{metric}_std" not in out.columns:
            out[f"{metric}_std"] = np.nan
    std_cols = [c for c in out.columns if c.endswith("_std")]
    out[std_cols] = out[std_cols].fillna(0.0)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["sweep_name", "sweep_value", "condition_rank", "step"])


def plot_summary_metric(summary: pd.DataFrame, metric: str, fig_dir: Path) -> None:
    title, ylabel, ylim, annotate_mode = SUMMARY_PLOT_METRICS[metric]
    for sweep_name, sub in summary.groupby("sweep_name", dropna=False):
        fig, ax = make_figure(grid=True)
        conditions = conditions_for_metric(metric)
        for condition in conditions:
            line = sub[sub["condition"] == condition].sort_values("sweep_value")
            if line.empty:
                continue
            x = line["sweep_value"].to_numpy(dtype=float)
            y = line[f"{metric}_mean"].to_numpy(dtype=float)
            yerr = line[f"{metric}_std"].to_numpy(dtype=float)
            ax.errorbar(
                x,
                y,
                yerr=yerr,
                color=CONDITION_COLORS[condition],
                marker=CONDITION_MARKERS[condition],
                linewidth=CONDITION_LINE_WIDTHS[condition],
                markersize=9 if condition == "repulink" else 6,
                capsize=4,
                label=CONDITION_LABELS[condition],
            )
        if annotate_mode in ("min", "max"):
            value_col = f"{metric}_mean"
            candidate = sub[sub["condition"].isin(conditions)].dropna(subset=[value_col])
            if not candidate.empty:
                idx = candidate[value_col].idxmin() if annotate_mode == "min" else candidate[value_col].idxmax()
                best = candidate.loc[idx]
                annotate_points(ax, [float(best["sweep_value"])], [float(best[value_col])], ["best"], offset=(4, 8))
        ax.set_title(f"{title} vs. {SWEEP_LABELS.get(str(sweep_name), str(sweep_name))}")
        ax.set_xlabel(SWEEP_LABELS.get(str(sweep_name), str(sweep_name)))
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        style_axes(ax)
        legend = ax.legend(frameon=False)
        style_legend(legend)
        save_figure(fig, fig_dir / f"summary_{metric}_{sweep_name}.png")
        save_figure(fig, fig_dir / f"summary_{metric}_{sweep_name}.pdf")
        plt.close(fig)


def plot_trajectory_metric(traj: pd.DataFrame, metric: str, fig_dir: Path) -> None:
    title, ylabel, ylim, _ = SUMMARY_PLOT_METRICS.get(metric, (metric, metric, None, "none"))
    for (sweep_name, sweep_value), sub in traj.groupby(["sweep_name", "sweep_value"], dropna=False):
        fig, ax = make_figure(grid=True)
        for condition in conditions_for_metric(metric):
            line = sub[sub["condition"] == condition].sort_values("step")
            if line.empty:
                continue
            x = line["step"].to_numpy(dtype=float)
            y = line[f"{metric}_mean"].to_numpy(dtype=float)
            yerr = line[f"{metric}_std"].to_numpy(dtype=float)
            markevery = max(len(x) // 8, 1)
            ax.plot(
                x,
                y,
                color=CONDITION_COLORS[condition],
                linewidth=CONDITION_LINE_WIDTHS[condition],
                marker=CONDITION_MARKERS[condition],
                markersize=9 if condition == "repulink" else 5.5,
                markevery=markevery,
                label=CONDITION_LABELS[condition],
            )
            ax.fill_between(x, y - yerr, y + yerr, color=CONDITION_COLORS[condition], alpha=0.12, linewidth=0)
        ax.set_title(f"{title}, {SWEEP_LABELS.get(str(sweep_name), str(sweep_name))}={sweep_value:g}")
        ax.set_xlabel("Training Step")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        style_axes(ax)
        legend = ax.legend(frameon=False)
        style_legend(legend)
        suffix = f"{sweep_name}_v{value_label(float(sweep_value))}"
        save_figure(fig, fig_dir / f"trajectory_{metric}_{suffix}.png")
        save_figure(fig, fig_dir / f"trajectory_{metric}_{suffix}.pdf")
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
        manifest.merge(sacct, on="job_id", how="left").to_csv(out_dir / "runtime_summary.csv", index=False)
    elif not manifest.empty:
        manifest.to_csv(out_dir / "runtime_summary.csv", index=False)
    elif not sacct.empty:
        sacct.to_csv(out_dir / "runtime_summary.csv", index=False)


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


def write_markdown_summary(summary: pd.DataFrame, out_dir: Path) -> None:
    cols = [
        "sweep_name",
        "sweep_value",
        "label",
        "bad_service_rate_mean",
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
        "sweep_name": "sweep",
        "sweep_value": "value",
        "label": "condition",
        "bad_service_rate_mean": "bad_service",
        "dishonest_rating_rate_mean": "dishonest_rating",
        "honest_endorse_rate_mean": "honest_endorse",
        "mean_report_reliability_mean": "q",
        "mean_pi_rater_mean": "psi",
        "mean_pi_chain_mean": "pi",
        "mean_rho_mean": "rho",
    })
    for col in table.columns:
        if col not in ("sweep", "condition", "n"):
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    text = [
        "# N50 E6 Full-Game Robustness Results",
        "",
        "Status: aggregated.",
        "",
        "Sweeps:",
        "",
        "- audit rate with `bad_service_payoff=0.01`;",
        "- bad-service payoff with `audit_rate=0.25`.",
        "",
        "Late-window summary:",
        "",
        markdown_table(table),
        "",
        "Artifacts:",
        "",
        "- `raw_combined.csv`",
        "- `seed_level.csv`",
        "- `summary.csv`",
        "- `trajectory_mean_std.csv`",
        "- `job_manifest.csv`",
        "- `runtime_summary.csv` when Slurm accounting is available",
        "- one metric per figure under `figures/`",
        "",
    ]
    (out_dir / "results.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/train")
    parser.add_argument("--late-frac", type=float, default=0.2)
    parser.add_argument("--tag-prefix", default="e6_N50_robust_")
    parser.add_argument("--job-manifest", default="")
    parser.add_argument("--runtime-sacct", default="")
    parser.add_argument("--out-dir", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/N50/analysis/e6_robustness")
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

    print(f"wrote official N50 E6 robustness results to {out_dir}")
    print(summary[[
        "sweep_name",
        "sweep_value",
        "condition",
        "bad_service_rate_mean",
        "dishonest_rating_rate_mean",
        "honest_endorse_rate_mean",
        "mean_report_reliability_mean",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
