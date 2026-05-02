"""Scripted semantic smoke checks for the official game variants."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict

import torch

from experiments.common.env import FullGameConfig, RepuLinkFullEnv
from experiments.common.graph import er_graph


def _dense_endorse(N: int) -> torch.Tensor:
    E = torch.ones((N, N), dtype=torch.float32)
    E.fill_diagonal_(0.0)
    return E


def run_smoke(game: str, out_dir: str | None = None, seed: int = 0) -> Dict[str, float]:
    spec = er_graph(N=24, p=0.2, seed=seed)
    report_mode = "none"
    rater_penalty = 0.0
    if game == "reporting_accountability_game":
        report_mode = "downweight"
    elif game == "full_game":
        report_mode = "downweight_penalty"
        rater_penalty = 0.05
    cfg = FullGameConfig(
        game=game, mechanism="full", horizon=8,
        gamma_pen=0.10, penalty_budget=0.20, max_loss_fraction=None,
        rater_penalty=rater_penalty,
        report_reliability_mode=report_mode,
        audit_rate=1.0,
        audit_eta=3.0,
        min_report_reliability=0.05,
    )
    env = RepuLinkFullEnv(spec, cfg)
    endorse = _dense_endorse(env.N)
    service = torch.ones(env.N, dtype=torch.long)
    rating = torch.ones(env.N, dtype=torch.long)

    if game == "endorsement_game":
        _, _, _, info = env.step(endorse)
        assert info.dishonest_rating_count == 0
        assert info.malicious_reporting_count == 0
        assert info.bad_service_count == int((env.q_initial <= 0.5).sum().item())
        assert float(env.neg[:, env.q_initial <= 0.5].sum().item()) > 0.0
    elif game == "reporting_game":
        rating[:2] = 0
        _, _, _, info = env.step(endorse, rating_behavior=rating)
        assert info.dishonest_rating_count == 2
        assert info.malicious_reporting_count == 2
        assert info.bad_service_count == 0
        assert float(env.neg[:2].sum().item()) > 0.0
    elif game == "service_game":
        service[:3] = 0
        _, _, _, info = env.step(endorse, service_behavior=service)
        assert info.bad_service_count == 3
        assert info.dishonest_rating_count == 0
        assert float(env.neg[:, :3].sum().item()) > 0.0
    elif game == "reporting_accountability_game":
        rating[:2] = 0
        _, _, _, info = env.step(endorse, rating_behavior=rating)
        assert info.dishonest_rating_count == 2
        assert float(info.report_reliability[:2].mean().item()) < 1.0
        assert float(info.report_reliability[2:].mean().item()) == 1.0
        assert float(info.pi_rater.sum().item()) == 0.0
    elif game == "full_game":
        service[:3] = 0
        rating[:2] = 0
        env.step(endorse, service_behavior=service, rating_behavior=rating)
        _, _, _, info = env.step(endorse, service_behavior=service, rating_behavior=rating)
        assert info.bad_service_count == 3
        assert info.dishonest_rating_count == 2
        assert float(env.neg[:, :3].sum().item()) > 0.0
        assert float(info.pi_rater[:2].mean().item()) > 0.0
    else:
        raise ValueError(game)

    summary = {
        "game": game,
        "total_endorse_count": float(info.total_endorse_count),
        "honest_endorse_count": float(info.honest_endorse_count),
        "bad_service_count": float(info.bad_service_count),
        "dishonest_rating_count": float(info.dishonest_rating_count),
        "malicious_reporting_count": float(info.malicious_reporting_count),
        "penalty_mass_raw": float(info.penalty_mass_raw),
        "penalty_mass_used": float(info.penalty_mass_used),
        "penalty_budget_used": float(info.penalty_budget_used),
        "penalty_clip_rate": float(info.penalty_clip_rate),
        "mean_rater_penalty": float(info.pi_rater.mean().item()),
        "mean_report_reliability": float(info.mean_report_reliability),
        "audit_mismatch_rate": float(info.audit_mismatch_rate),
        "audit_reports_per_agent": float(info.audit_total_count) / max(env.N, 1),
        "mean_reputation": float(info.R.mean().item()),
    }
    if out_dir:
        path = Path(out_dir)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "smoke_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, sort_keys=True)
    return summary


def main_for_game(game: str) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=os.environ.get("OUT_DIR", ""))
    parser.add_argument("--seed", type=int, default=int(os.environ.get("SEED", "0")))
    args = parser.parse_args()
    summary = run_smoke(game, out_dir=args.out_dir or None, seed=args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("game", choices=[
        "endorsement_game",
        "reporting_game", "service_game",
        "reporting_accountability_game", "full_game",
    ])
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    summary = run_smoke(args.game, out_dir=args.out_dir or None, seed=args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
