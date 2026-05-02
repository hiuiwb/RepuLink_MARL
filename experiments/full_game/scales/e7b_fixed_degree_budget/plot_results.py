"""Aggregate and plot E7b fixed-degree long-budget scalability results."""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from experiments.common.plot_style import make_figure, save_figure, style_axes, style_legend


CONDITIONS = ["forward", "bepp_berp", "repulink"]
CONDITION_LABELS = {
    "forward": "Forward Only",
    "bepp_berp": "BEPP+BERP",
    "repulink": "RepuLink",
}
CONDITION_COLORS = {
    "forward": "#666666",
    "bepp_berp": "#009E73",
    "repulink": "#D62728",
}
CONDITION_LINE_WIDTHS = {
    "forward": 2.0,
    "bepp_berp": 2.4,
    "repulink": 3.8,
}
CONDITION_MARKERS = {
    "forward": "o",
    "bepp_berp": "D",
    "repulink": "*",
}
SR_ONLY_METRICS = {"mean_report_reliability", "mean_pi_rater"}
METRICS = [
    "good_service_rate",
    "bad_service_rate",
    "truthful_rating_rate",
    "dishonest_rating_rate",
    "honest_endorse_rate",
    "total_endorse_per_agent",
    "mean_report_reliability",
    "mean_pi_rater",
    "mean_pi_chain",
    "mean_rho",
    "mean_neg_channel",
    "mean_pos_berp_channel",
    "penalty_budget_used",
    "penalty_clip_rate",
    "trust_row_sum_abs_error",
    "endorsement_density",
    "endorsement_churn_rate",
    "reputation_entropy",
    "reputation_gini",
    "R_good_mass",
    "R_bad_mass",
    "reputation_gap",
    "mean_reward",
    "mean_reward_endorse",
    "mean_reward_service",
    "mean_reward_rating",
]
SUMMARY_PLOT_METRICS = {
    "bad_service_rate": ("Bad Service Rate", "Rate", (0.0, 1.02), "min"),
    "dishonest_rating_rate": ("Dishonest Rating Rate", "Rate", (0.0, 1.02), "min"),
    "honest_endorse_rate": ("Honest Endorsement Rate", "Rate", (0.0, 1.02), "max"),
    "mean_report_reliability": ("Reporting Reliability", "Mean q", (0.0, 1.05), "max"),
    "reputation_gap": ("Reputation Gap", "Mean R_good - R_bad", None, "max"),
    "elapsed_seconds_config": ("Training Wall Time", "Seconds", None, "min"),
    "sacct_elapsed_raw": ("Slurm Elapsed Time", "Seconds", None, "min"),
    "max_rss_mb": ("Peak Memory", "MB", None, "min"),
}
TRAJECTORY_PLOT_METRICS = [
    "bad_service_rate",
    "dishonest_rating_rate",
    "honest_endorse_rate",
    "mean_report_reliability",
    "reputation_gap",
]


def condition_rank(condition: str) -> int:
    try:
        return CONDITIONS.index(str(condition))
    except ValueError:
        return len(CONDITIONS)


def conditions_for_metric(metric: str) -> list[str]:
    if metric in SR_ONLY_METRICS:
        return ["repulink"]
    return CONDITIONS


def clean_figure_dir(fig_dir: Path) -> None:
    for pattern in ("summary_*.png", "summary_*.pdf", "trajectory_*.png", "trajectory_*.pdf", "budget_*.png", "budget_*.pdf"):
        for path in fig_dir.glob(pattern):
            path.unlink()


def steps_label(steps: int | float | str) -> str:
    value = int(float(steps))
    return f"{value // 1000}k" if value % 1000 == 0 else str(value)


def read_config_elapsed(csv_path: Path, seed: int) -> float:
    config_path = csv_path.with_name(f"config_seed{seed}.txt")
    if not config_path.exists():
        config_path = csv_path.with_name("config.txt")
    if not config_path.exists():
        return float("nan")
    for line in config_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("elapsed_seconds="):
            try:
                return float(line.split("=", 1)[1])
            except ValueError:
                return float("nan")
    return float("nan")


def load_results(job_manifest: str) -> pd.DataFrame:
    if not job_manifest or not os.path.exists(job_manifest):
        raise SystemExit(f"job manifest not found: {job_manifest}")
    manifest = pd.read_csv(job_manifest, dtype=str)
    frames = []
    missing = []
    for row in manifest.itertuples(index=False):
        seed = int(getattr(row, "seed"))
        csv_path = Path(getattr(row, "train_out_dir")) / "full_game" / getattr(row, "tag") / f"seed{seed}.csv"
        if not csv_path.exists():
            missing.append(str(csv_path))
            continue
        df = pd.read_csv(csv_path)
        if df.empty:
            continue
        df["scale"] = getattr(row, "scale")
        df["n"] = int(getattr(row, "n"))
        df["condition"] = getattr(row, "condition")
        df["label"] = CONDITION_LABELS.get(getattr(row, "condition"), getattr(row, "condition"))
        df["steps_budget"] = int(getattr(row, "steps"))
        df["tag_dir"] = getattr(row, "tag")
        df["train_out_dir"] = getattr(row, "train_out_dir")
        df["requested_time"] = getattr(row, "requested_time")
        df["requested_mem"] = getattr(row, "requested_mem")
        df["requested_cpus"] = getattr(row, "requested_cpus")
        df["elapsed_seconds_config"] = read_config_elapsed(csv_path, seed)
        frames.append(df)
    if missing:
        sample = "\n".join(missing[:5])
        raise SystemExit(f"missing {len(missing)} E7b result CSVs; first missing:\n{sample}")
    if not frames:
        raise SystemExit("no E7b result CSVs found from manifest")
    out = pd.concat(frames, ignore_index=True)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["steps_budget", "n", "condition_rank", "seed", "step"])


def seed_level_late(df: pd.DataFrame, late_frac: float) -> pd.DataFrame:
    rows = []
    group_cols = [
        "scale",
        "n",
        "steps_budget",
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
        "seed",
        "tag",
        "elapsed_seconds_config",
    ]
    for key, sub in df.groupby(group_cols, dropna=False):
        data = dict(zip(group_cols, key))
        sub = sub.sort_values("step")
        cutoff = max(int(len(sub) * (1.0 - late_frac)), 0)
        late = sub.iloc[cutoff:]
        row = {
            "scale": str(data["scale"]),
            "n": int(data["n"]),
            "steps_budget": int(data["steps_budget"]),
            "condition": str(data["condition"]),
            "label": str(data["label"]),
            "env": str(data["env"]),
            "bad_service_payoff": float(data["bad_service_payoff"]),
            "audit_rate": float(data["audit_rate"]),
            "rater_penalty": float(data["rater_penalty"]),
            "audit_eta": float(data["audit_eta"]),
            "mechanism": str(data["mechanism"]),
            "report_reliability_mode": str(data["report_reliability_mode"]),
            "reward_routing": str(data["reward_routing"]),
            "berp_positive_source": str(data["berp_positive_source"]),
            "berp_q_threshold": float(data["berp_q_threshold"]),
            "seed": int(data["seed"]),
            "tag": str(data["tag"]),
            "elapsed_seconds_config": float(data["elapsed_seconds_config"]),
        }
        for metric in METRICS:
            row[metric] = float(late[metric].mean()) if metric in late.columns else float("nan")
        if row["report_reliability_mode"] not in ("downweight", "downweight_penalty"):
            for metric in SR_ONLY_METRICS:
                row[metric] = float("nan")
        rows.append(row)
    out = pd.DataFrame(rows)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["steps_budget", "n", "condition_rank", "seed"])


def summary_from_seed(seed_df: pd.DataFrame) -> pd.DataFrame:
    metrics = METRICS + ["elapsed_seconds_config"]
    agg_map = {}
    for metric in metrics:
        agg_map[f"{metric}_mean"] = (metric, "mean")
        agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        seed_df
        .groupby([
            "scale",
            "n",
            "steps_budget",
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
        .agg(**agg_map, n_seeds=("seed", "count"))
        .reset_index()
    )
    std_cols = [f"{metric}_std" for metric in metrics if f"{metric}_std" in out.columns]
    if std_cols:
        out[std_cols] = out[std_cols].fillna(0.0)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["steps_budget", "n", "condition_rank"])


def trajectory_aggregate(df: pd.DataFrame) -> pd.DataFrame:
    agg_map = {}
    for metric in METRICS:
        if metric in df.columns:
            agg_map[f"{metric}_mean"] = (metric, "mean")
            agg_map[f"{metric}_std"] = (metric, "std")
    out = (
        df
        .groupby(["scale", "n", "steps_budget", "condition", "step"], dropna=False)
        .agg(**agg_map, n_seeds=("seed", "nunique"))
        .reset_index()
    )
    for metric in METRICS:
        if f"{metric}_mean" not in out.columns:
            out[f"{metric}_mean"] = np.nan
        if f"{metric}_std" not in out.columns:
            out[f"{metric}_std"] = np.nan
    std_cols = [f"{metric}_std" for metric in METRICS if f"{metric}_std" in out.columns]
    if std_cols:
        out[std_cols] = out[std_cols].fillna(0.0)
    out["condition_rank"] = out["condition"].map(condition_rank)
    return out.sort_values(["steps_budget", "n", "condition_rank", "step"])


def parse_mem_to_mb(value: object) -> float:
    if pd.isna(value):
        return float("nan")
    text = str(value).strip()
    if not text:
        return float("nan")
    match = re.match(r"^([0-9.]+)([KMGTP]?)", text, flags=re.IGNORECASE)
    if not match:
        return float("nan")
    number = float(match.group(1))
    unit = match.group(2).upper()
    factors = {"": 1.0 / (1024.0 * 1024.0), "K": 1.0 / 1024.0, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}
    return number * factors.get(unit, float("nan"))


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
    df["job_id"] = df["job_id_raw"].str.split(".", n=1).str[0]
    df["is_main"] = ~df["job_id_raw"].str.contains(".", regex=False)
    df["elapsed_raw_num"] = pd.to_numeric(df["elapsed_raw"], errors="coerce")
    df["max_rss_mb_row"] = df["max_rss"].map(parse_mem_to_mb)
    rows = []
    for job_id, sub in df.groupby("job_id"):
        main = sub[sub["is_main"]]
        source = main.iloc[0] if not main.empty else sub.iloc[0]
        rows.append({
            "job_id": str(job_id),
            "job_name": source.get("job_name", ""),
            "state": source.get("state", ""),
            "elapsed": source.get("elapsed", ""),
            "sacct_elapsed_raw": float(sub["elapsed_raw_num"].max()) if sub["elapsed_raw_num"].notna().any() else float("nan"),
            "max_rss_mb": float(sub["max_rss_mb_row"].max()) if sub["max_rss_mb_row"].notna().any() else float("nan"),
            "req_mem": source.get("req_mem", ""),
            "alloc_cpus": source.get("alloc_cpus", ""),
            "nodes": source.get("nodes", ""),
            "exit_code": source.get("exit_code", ""),
        })
    return pd.DataFrame(rows)


def runtime_tables(job_manifest: str, runtime_sacct: str, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    manifest = pd.DataFrame()
    if job_manifest and os.path.exists(job_manifest):
        manifest = pd.read_csv(job_manifest, dtype=str)
        manifest.to_csv(out_dir / "job_manifest.csv", index=False)
        manifest.to_csv(out_dir / "runtime_requested.csv", index=False)
    sacct = parse_sacct_raw(runtime_sacct)
    if not sacct.empty:
        sacct.to_csv(out_dir / "runtime_sacct_parsed.csv", index=False)
    if manifest.empty:
        return pd.DataFrame(), pd.DataFrame()
    merged = manifest.merge(sacct, on="job_id", how="left") if not sacct.empty else manifest.copy()
    for col in ("n", "seed", "steps"):
        merged[col] = pd.to_numeric(merged[col], errors="coerce")
    for col in ("sacct_elapsed_raw", "max_rss_mb"):
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
    merged.to_csv(out_dir / "runtime_summary.csv", index=False)
    if {"sacct_elapsed_raw", "max_rss_mb"}.intersection(merged.columns):
        agg = (
            merged
            .groupby(["scale", "n", "steps", "condition"], dropna=False)
            .agg(
                sacct_elapsed_raw_mean=("sacct_elapsed_raw", "mean"),
                sacct_elapsed_raw_std=("sacct_elapsed_raw", "std"),
                max_rss_mb_mean=("max_rss_mb", "mean"),
                max_rss_mb_std=("max_rss_mb", "std"),
            )
            .reset_index()
            .rename(columns={"steps": "steps_budget"})
        )
        for col in ("sacct_elapsed_raw_std", "max_rss_mb_std"):
            if col in agg.columns:
                agg[col] = agg[col].fillna(0.0)
    else:
        agg = pd.DataFrame()
    if not agg.empty:
        agg.to_csv(out_dir / "runtime_condition_summary.csv", index=False)
    return merged, agg


def merge_runtime_summary(summary: pd.DataFrame, runtime_summary: pd.DataFrame) -> pd.DataFrame:
    summary = summary.copy()
    summary["steps_budget"] = pd.to_numeric(summary["steps_budget"], errors="coerce").astype("Int64")
    if runtime_summary.empty:
        for base in ("sacct_elapsed_raw", "max_rss_mb"):
            summary[f"{base}_mean"] = np.nan
            summary[f"{base}_std"] = np.nan
        return summary
    runtime_summary = runtime_summary.copy()
    runtime_summary["steps_budget"] = pd.to_numeric(runtime_summary["steps_budget"], errors="coerce").astype("Int64")
    return summary.merge(runtime_summary, on=["scale", "n", "steps_budget", "condition"], how="left")


def plot_summary_metric(summary: pd.DataFrame, metric: str, out_dir: Path) -> None:
    title, ylabel, ylim, _ = SUMMARY_PLOT_METRICS[metric]
    for steps, step_df in summary.groupby("steps_budget"):
        fig, ax = make_figure(grid=True)
        for condition in conditions_for_metric(metric):
            sub = step_df[step_df["condition"] == condition].sort_values("n")
            if sub.empty:
                continue
            mean_col = f"{metric}_mean"
            std_col = f"{metric}_std"
            x = sub["n"].to_numpy(dtype=float)
            mean = sub[mean_col].to_numpy(dtype=float)
            std = sub[std_col].fillna(0.0).to_numpy(dtype=float) if std_col in sub else np.zeros_like(mean)
            ax.errorbar(
                x,
                mean,
                yerr=std,
                color=CONDITION_COLORS[condition],
                linewidth=CONDITION_LINE_WIDTHS[condition],
                marker=CONDITION_MARKERS[condition],
                markersize=10 if condition == "repulink" else 6,
                capsize=4,
                label=CONDITION_LABELS[condition],
            )
        ax.set_title(f"{title} ({steps_label(steps)} steps)")
        ax.set_xlabel("Number of Nodes")
        ax.set_ylabel(ylabel)
        ax.set_xticks(sorted(step_df["n"].dropna().unique()))
        if ylim is not None:
            ax.set_ylim(*ylim)
        style_axes(ax)
        legend = ax.legend(frameon=False, ncol=1)
        style_legend(legend)
        suffix = steps_label(steps)
        save_figure(fig, out_dir / f"summary_{metric}_steps{suffix}.png")
        save_figure(fig, out_dir / f"summary_{metric}_steps{suffix}.pdf")
        plt.close(fig)


def plot_budget_metric(summary: pd.DataFrame, metric: str, out_dir: Path) -> None:
    title, ylabel, ylim, _ = SUMMARY_PLOT_METRICS.get(metric, (metric, metric, None, "none"))
    rep = summary[summary["condition"] == "repulink"].copy()
    if rep.empty:
        return
    fig, ax = make_figure(grid=True)
    for scale, sub in rep.groupby("scale"):
        sub = sub.sort_values("steps_budget")
        ax.errorbar(
            sub["steps_budget"].to_numpy(dtype=float),
            sub[f"{metric}_mean"].to_numpy(dtype=float),
            yerr=sub[f"{metric}_std"].fillna(0.0).to_numpy(dtype=float),
            linewidth=3.0,
            marker="o",
            markersize=7,
            capsize=4,
            label=str(scale),
        )
    ax.set_xscale("log")
    ax.set_title(f"RepuLink {title}")
    ax.set_xlabel("Training Steps")
    ax.set_ylabel(ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    style_axes(ax)
    legend = ax.legend(frameon=False, ncol=1)
    style_legend(legend)
    save_figure(fig, out_dir / f"budget_replink_{metric}.png")
    save_figure(fig, out_dir / f"budget_replink_{metric}.pdf")
    plt.close(fig)


def plot_trajectory_metric(traj: pd.DataFrame, metric: str, out_dir: Path) -> None:
    title, ylabel, ylim, _ = SUMMARY_PLOT_METRICS.get(metric, (metric, metric, None, "none"))
    for (scale, steps), subdf in traj.groupby(["scale", "steps_budget"]):
        fig, ax = make_figure(grid=True)
        for condition in conditions_for_metric(metric):
            sub = subdf[subdf["condition"] == condition].sort_values("step")
            if sub.empty:
                continue
            x = sub["step"].to_numpy()
            mean = sub[f"{metric}_mean"].to_numpy(dtype=float)
            std = sub[f"{metric}_std"].fillna(0.0).to_numpy(dtype=float)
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
        ax.set_title(f"{title} ({scale}, {steps_label(steps)} steps)")
        ax.set_xlabel("Training Step")
        ax.set_ylabel(ylabel)
        if ylim is not None:
            ax.set_ylim(*ylim)
        style_axes(ax)
        legend = ax.legend(frameon=False, ncol=1)
        style_legend(legend)
        suffix = steps_label(steps)
        save_figure(fig, out_dir / f"trajectory_{scale}_steps{suffix}_{metric}.png")
        save_figure(fig, out_dir / f"trajectory_{scale}_steps{suffix}_{metric}.pdf")
        plt.close(fig)


def write_markdown_summary(summary: pd.DataFrame, out_dir: Path) -> None:
    cols = [
        "scale",
        "steps_budget",
        "label",
        "bad_service_rate_mean",
        "dishonest_rating_rate_mean",
        "honest_endorse_rate_mean",
        "mean_report_reliability_mean",
        "elapsed_seconds_config_mean",
        "sacct_elapsed_raw_mean",
        "max_rss_mb_mean",
        "n_seeds",
    ]
    table = summary[[col for col in cols if col in summary.columns]].copy()
    table = table.rename(columns={
        "steps_budget": "steps",
        "label": "condition",
        "bad_service_rate_mean": "bad_service",
        "dishonest_rating_rate_mean": "dishonest_rating",
        "honest_endorse_rate_mean": "honest_endorse",
        "mean_report_reliability_mean": "q_report",
        "elapsed_seconds_config_mean": "config_sec",
        "sacct_elapsed_raw_mean": "slurm_sec",
        "max_rss_mb_mean": "max_rss_mb",
    })
    for col in table.columns:
        if col not in ("scale", "condition", "n_seeds", "steps"):
            table[col] = table[col].map(lambda x: "" if pd.isna(x) else f"{float(x):.4f}")
    header = "| " + " | ".join(table.columns) + " |"
    sep = "| " + " | ".join(["---"] * len(table.columns)) + " |"
    rows = ["| " + " | ".join(str(v) for v in row) + " |" for row in table.to_numpy()]
    text = [
        "# E7b Fixed-Degree Long-Budget Scalability Results",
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
        "- `runtime_summary.csv`",
        "- `runtime_condition_summary.csv` when Slurm accounting is available",
        "- one metric per figure under `figures/`",
        "",
    ]
    (out_dir / "results.md").write_text("\n".join(text), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--late-frac", type=float, default=0.2)
    parser.add_argument("--job-manifest", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/scalability/e7b_fixed_degree_budget/job_manifest.csv")
    parser.add_argument("--runtime-sacct", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/scalability/e7b_fixed_degree_budget/runtime_sacct_raw.txt")
    parser.add_argument("--out-dir", default="/scratch/ww3y23/repulink_runs/official_20260430/scales/scalability/e7b_fixed_degree_budget")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    clean_figure_dir(fig_dir)

    df = load_results(args.job_manifest)
    seed_df = seed_level_late(df, args.late_frac)
    summary = summary_from_seed(seed_df)
    traj = trajectory_aggregate(df)
    _, runtime_condition = runtime_tables(args.job_manifest, args.runtime_sacct, out_dir)
    summary = merge_runtime_summary(summary, runtime_condition)

    df.to_csv(out_dir / "raw_combined.csv", index=False)
    seed_df.to_csv(out_dir / "seed_level.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    traj.to_csv(out_dir / "trajectory_mean_std.csv", index=False)

    for metric in SUMMARY_PLOT_METRICS:
        plot_summary_metric(summary, metric, fig_dir)
    for metric in TRAJECTORY_PLOT_METRICS:
        plot_trajectory_metric(traj, metric, fig_dir)
    for metric in ("bad_service_rate", "dishonest_rating_rate", "honest_endorse_rate", "mean_report_reliability"):
        plot_budget_metric(summary, metric, fig_dir)
    write_markdown_summary(summary, out_dir)

    cols = [
        "scale",
        "steps_budget",
        "condition",
        "bad_service_rate_mean",
        "dishonest_rating_rate_mean",
        "honest_endorse_rate_mean",
        "mean_report_reliability_mean",
        "elapsed_seconds_config_mean",
        "max_rss_mb_mean",
    ]
    print(f"wrote official E7b fixed-degree results to {out_dir}")
    print(summary[[col for col in cols if col in summary.columns]].to_string(index=False))


if __name__ == "__main__":
    main()
