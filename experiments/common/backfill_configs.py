"""Backfill config.txt files for completed marl_full experiments.

The trainer now writes per-seed config files. This utility reconstructs the
same kind of metadata for older runs by reading their CSV columns and any
legacy config.txt that already exists in the result directory.
"""

from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from collections import defaultdict
from typing import Dict, Iterable, List

from experiments.common.graph import er_graph


STATIC_COLUMNS = [
    "game",
    "mechanism",
    "gamma_pen",
    "gamma_rew",
    "penalty_budget",
    "max_loss_fraction",
    "mu_pen0",
    "mu_rew0",
    "rater_penalty",
    "report_reliability_mode",
    "audit_rate",
    "audit_eta",
    "min_report_reliability",
]


METRIC_COLUMNS = [
    "honest_endorse_rate",
    "total_endorse_per_agent",
    "bad_service_rate",
    "dishonest_rating_rate",
    "malicious_reporting_rate",
    "mean_reward",
    "mean_pi_chain",
    "mean_pi_self_raw",
    "mean_pi_rater",
    "mean_rho",
    "mean_rho_self",
    "mean_alpha",
    "penalty_budget_used",
    "penalty_clip_rate",
    "audit_reports_per_agent",
    "audit_mismatch_rate",
    "mean_report_reliability",
    "kl_to_init",
]


def read_csv_summary(path: str) -> Dict[str, object]:
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise ValueError(f"empty CSV: {path}")
    first = rows[0]
    last = rows[-1]
    seed = first.get("seed", os.path.basename(path).removeprefix("seed").removesuffix(".csv"))
    return {
        "path": path,
        "basename": os.path.basename(path),
        "seed": str(seed),
        "row_count": len(rows),
        "first": first,
        "last": last,
        "final_step": last.get("step", ""),
        "rollout": infer_rollout(rows),
    }


def infer_rollout(rows: List[Dict[str, str]]) -> str:
    if len(rows) < 2:
        return rows[0].get("step", "")
    try:
        return str(int(float(rows[1]["step"]) - float(rows[0]["step"])))
    except (KeyError, TypeError, ValueError):
        return ""


def read_legacy_config(path: str) -> Dict[str, str]:
    if not os.path.exists(path):
        return {}
    out: Dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            out[key] = value
    return out


def graph_metadata(env_name: str, seed: str) -> Dict[str, str]:
    parts = env_name.split("_")
    if len(parts) < 3 or parts[0] != "er":
        return {"graph_name": env_name, "graph_type": parts[0] if parts else "unknown"}
    try:
        N = int(parts[1][1:])
        p = float(parts[2][1:])
        flip = float(parts[3][4:]) if len(parts) > 3 and parts[3].startswith("flip") else 0.0
        spec = er_graph(N=N, p=p, seed=int(float(seed)), flip_fraction=flip)
    except (TypeError, ValueError):
        return {"graph_name": env_name, "graph_type": "er"}
    E = spec.initial_E
    edge_count = int((E > 0).sum())
    possible_edges = max(int(spec.N) * max(int(spec.N) - 1, 0), 1)
    out_degree = (E > 0).sum(axis=1)
    return {
        "graph_name": spec.name,
        "graph_type": "er",
        "graph_requested_N": str(N),
        "graph_requested_p": str(p),
        "graph_requested_flip_fraction": str(flip),
        "graph_agent_count": str(int(spec.N)),
        "graph_initial_directed_edges": str(edge_count),
        "graph_possible_directed_edges": str(possible_edges),
        "graph_initial_density": str(edge_count / possible_edges),
        "graph_avg_out_degree": str(float(out_degree.mean())),
        "graph_min_out_degree": str(int(out_degree.min()) if len(out_degree) else 0),
        "graph_max_out_degree": str(int(out_degree.max()) if len(out_degree) else 0),
        "graph_zero_out_degree_count": str(int((out_degree == 0).sum())),
        "graph_quality_mean": str(float(spec.quality.mean())),
        "graph_quality_std": str(float(spec.quality.std())),
        "graph_good_quality_count": str(int((spec.quality > 0.5).sum())),
        "graph_bad_quality_count": str(int((spec.quality <= 0.5).sum())),
        "graph_flip_target_count": str(len(spec.flip_targets)),
        "graph_flip_targets": ",".join(str(x) for x in spec.flip_targets),
    }


def unique_values(summaries: Iterable[Dict[str, object]], column: str) -> List[str]:
    vals = []
    for summary in summaries:
        first = summary["first"]
        if isinstance(first, dict) and column in first:
            vals.append(str(first[column]))
    return sorted(set(vals))


def write_lines(path: str, lines: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines).rstrip() + "\n")


def format_seed_config(exp_dir: str, tag: str, summary: Dict[str, object], legacy: Dict[str, str]) -> List[str]:
    first = summary["first"]
    last = summary["last"]
    assert isinstance(first, dict)
    assert isinstance(last, dict)

    lines = [
        "# RepuLink official per-seed experiment config",
        f"generated_by=experiments.common.backfill_configs",
        f"generated_at_local={time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"experiment_dir={exp_dir}",
        f"tag={tag}",
        f"csv_path={summary['path']}",
        f"csv_file={summary['basename']}",
        f"seed={summary['seed']}",
        f"row_count={summary['row_count']}",
        f"executed_steps={summary['final_step']}",
        f"rollout={summary['rollout']}",
    ]
    for column in STATIC_COLUMNS:
        if column in first:
            lines.append(f"{column}={first[column]}")
    for key in [
        "env",
        "total_steps",
        "requested_total_steps",
        "horizon",
        "reward_scale",
        "edge_cost",
        "ppo_gamma",
        "device",
    ]:
        value = legacy.get(key)
        if value is not None:
            lines.append(f"{key}={value}")
    env_name = legacy.get("env") or first.get("env", "")
    if env_name:
        for key, value in graph_metadata(env_name, str(summary["seed"])).items():
            lines.append(f"{key}={value}")
    lines.extend([
        "",
        "[final_iteration_metrics]",
    ])
    for column in METRIC_COLUMNS:
        if column in last:
            lines.append(f"{column}={last[column]}")
    if legacy:
        lines.extend(["", "[legacy_config_values]"])
        for key in sorted(legacy):
            lines.append(f"{key}={legacy[key]}")
    return lines


def format_directory_config(exp_dir: str, tag: str, summaries: List[Dict[str, object]], legacy: Dict[str, str]) -> List[str]:
    first_summary = summaries[0]
    first = first_summary["first"]
    assert isinstance(first, dict)

    seeds = sorted(str(summary["seed"]) for summary in summaries)
    lines = [
        "# RepuLink official experiment config",
        f"generated_by=experiments.common.backfill_configs",
        f"generated_at_local={time.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"experiment_dir={exp_dir}",
        f"tag={tag}",
        f"csv_count={len(summaries)}",
        f"seeds={','.join(seeds)}",
        f"csv_files={','.join(str(summary['basename']) for summary in summaries)}",
    ]
    for column in STATIC_COLUMNS:
        vals = unique_values(summaries, column)
        if len(vals) == 1:
            lines.append(f"{column}={vals[0]}")
        elif vals:
            lines.append(f"{column}={','.join(vals)}")
    for key in [
        "env",
        "total_steps",
        "requested_total_steps",
        "horizon",
        "reward_scale",
        "edge_cost",
        "ppo_gamma",
        "device",
    ]:
        value = legacy.get(key)
        if value is not None:
            lines.append(f"{key}={value}")
    env_name = legacy.get("env") or str(first.get("env", ""))
    if env_name:
        graph_rows = [
            graph_metadata(env_name, str(summary["seed"]))
            for summary in summaries
        ]
        for key in [
            "graph_name",
            "graph_type",
            "graph_requested_N",
            "graph_requested_p",
            "graph_requested_flip_fraction",
            "graph_agent_count",
            "graph_possible_directed_edges",
        ]:
            vals = sorted({row.get(key, "") for row in graph_rows if row.get(key, "") != ""})
            if len(vals) == 1:
                lines.append(f"{key}={vals[0]}")
            elif vals:
                lines.append(f"{key}={','.join(vals)}")
        for key in [
            "graph_initial_directed_edges",
            "graph_initial_density",
            "graph_avg_out_degree",
            "graph_min_out_degree",
            "graph_max_out_degree",
            "graph_zero_out_degree_count",
            "graph_quality_mean",
            "graph_quality_std",
            "graph_good_quality_count",
            "graph_bad_quality_count",
        ]:
            by_seed = []
            for summary, row in zip(summaries, graph_rows):
                if key in row:
                    by_seed.append(f"{summary['seed']}:{row[key]}")
            if by_seed:
                lines.append(f"{key}_by_seed={','.join(by_seed)}")
    lines.extend([
        "",
        "[per_seed_csv]",
    ])
    for summary in sorted(summaries, key=lambda item: str(item["seed"])):
        lines.append(
            "seed={seed} csv={basename} rows={rows} executed_steps={steps} rollout={rollout}".format(
                seed=summary["seed"],
                basename=summary["basename"],
                rows=summary["row_count"],
                steps=summary["final_step"],
                rollout=summary["rollout"],
            )
        )
    if legacy:
        lines.extend(["", "[legacy_config_values]"])
        for key in sorted(legacy):
            lines.append(f"{key}={legacy[key]}")
    return lines


def backfill(results_root: str) -> int:
    pattern = os.path.join(results_root, "*", "*", "seed*.csv")
    by_dir: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for csv_path in sorted(glob.glob(pattern)):
        by_dir[os.path.dirname(csv_path)].append(read_csv_summary(csv_path))

    written = 0
    for exp_dir, summaries in sorted(by_dir.items()):
        tag = os.path.basename(exp_dir)
        legacy = read_legacy_config(os.path.join(exp_dir, "config.txt"))
        for summary in summaries:
            seed_path = os.path.join(exp_dir, f"config_seed{summary['seed']}.txt")
            write_lines(seed_path, format_seed_config(exp_dir, tag, summary, legacy))
            written += 1
        write_lines(os.path.join(exp_dir, "config.txt"), format_directory_config(exp_dir, tag, summaries, legacy))
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", default="/scratch/ww3y23/repulink_runs/official_20260430/train")
    args = parser.parse_args()
    written = backfill(args.results_root)
    print(f"backfilled config files under {args.results_root}: {written}")


if __name__ == "__main__":
    main()
