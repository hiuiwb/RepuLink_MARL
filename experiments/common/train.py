"""Unified PPO trainer for the four official game variants."""

from __future__ import annotations

import argparse
import copy
import csv
import os
import time
from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import torch

from experiments.common.env import FullGameConfig, RepuLinkFullEnv
from experiments.common.graph import ba_graph, er_graph, sbm_graph, ws_graph
from experiments.common.policy import (
    OBS_DIM,
    FullActorCritic,
    PPOConfig,
    compute_gae,
)


def enabled_heads(game: str) -> Tuple[bool, bool]:
    use_service = game in ("service_game", "full_game")
    use_rating = game in ("reporting_game", "reporting_accountability_game", "full_game")
    return use_service, use_rating


def optional_float(value: str) -> float | None:
    """Parse numeric CLI values while allowing an explicit disabled state."""
    text = str(value).strip().lower()
    if text in {"none", "null", "na", "nan", ""}:
        return None
    return float(value)


def _graph_params(env_name: str) -> Dict[str, object]:
    parts = env_name.split("_")
    if not parts or parts[0] == "":
        raise ValueError("empty graph env name")
    params: Dict[str, object] = {"graph_type": parts[0], "env_name": env_name}
    for token in parts[1:]:
        if token.startswith("flip"):
            params["flip_fraction"] = float(token[4:])
        elif token.startswith("pin"):
            params["p_in"] = float(token[3:])
        elif token.startswith("pout"):
            params["p_out"] = float(token[4:])
        elif token.startswith("N"):
            params["N"] = int(token[1:])
        elif token.startswith("p"):
            params["p"] = float(token[1:])
        elif token.startswith("g"):
            params["groups"] = int(token[1:])
        elif token.startswith("m"):
            params["m"] = int(token[1:])
        elif token.startswith("k"):
            params["k"] = int(token[1:])
        elif token.startswith("b"):
            params["beta"] = float(token[1:])
        else:
            raise ValueError(f"unrecognized graph env token {token!r} in {env_name!r}")
    return params


def make_env(args) -> RepuLinkFullEnv:
    params = _graph_params(args.env)
    graph_type = str(params["graph_type"])
    N = int(params.get("N", 50))
    flip = float(params.get("flip_fraction", 0.0))
    if graph_type == "er":
        spec = er_graph(N=N, p=float(params.get("p", 0.1)), seed=args.seed, flip_fraction=flip)
    elif graph_type == "ba":
        spec = ba_graph(N=N, m=int(params.get("m", 4)), seed=args.seed, flip_fraction=flip)
    elif graph_type == "sbm":
        spec = sbm_graph(
            N=N,
            groups=int(params.get("groups", 4)),
            p_in=float(params.get("p_in", 0.15)),
            p_out=float(params.get("p_out", 0.02)),
            seed=args.seed,
            flip_fraction=flip,
        )
    elif graph_type == "ws":
        spec = ws_graph(N=N, k=int(params.get("k", 6)), beta=float(params.get("beta", 0.1)), seed=args.seed, flip_fraction=flip)
    else:
        raise ValueError(f"unsupported graph type {graph_type!r}; use er, ba, sbm, or ws")
    cfg = FullGameConfig(
        game=args.game,
        mechanism=args.mechanism,
        gamma_pen=args.gamma_pen,
        gamma_rew=args.gamma_rew,
        beta=args.beta,
        lambda_=args.lambda_,
        horizon=args.horizon,
        edge_cost=args.edge_cost,
        reward_scale=args.reward_scale,
        penalty_budget=args.penalty_budget,
        max_loss_fraction=args.max_loss_fraction,
        mu_pen0=args.mu_pen0,
        mu_rew0=args.mu_rew0,
        rater_penalty=args.rater_penalty,
        report_reliability_mode=args.report_reliability_mode,
        audit_rate=args.audit_rate,
        audit_eta=args.audit_eta,
        min_report_reliability=args.min_report_reliability,
        good_service_payoff=args.good_service_payoff,
        bad_service_payoff=args.bad_service_payoff,
        berp_positive_source=args.berp_positive_source,
        berp_state_mode=args.berp_state_mode,
        berp_q_threshold=args.berp_q_threshold,
        device=args.device,
    )
    return RepuLinkFullEnv(spec, cfg)


def graph_metadata(env: RepuLinkFullEnv, env_name: str) -> Dict[str, object]:
    """Reproducibility metadata for the synthetic graph instance."""
    spec = env.spec
    E = spec.initial_E
    edge_count = int((E > 0).sum())
    possible_edges = max(int(spec.N) * max(int(spec.N) - 1, 0), 1)
    out_degree = (E > 0).sum(axis=1)
    params = _graph_params(env_name)
    graph_type = str(params.get("graph_type", spec.name.split("_")[0]))
    out = {
        "graph_name": spec.name,
        "graph_type": graph_type,
        "graph_requested_env": env_name,
        "graph_agent_count": int(spec.N),
        "graph_initial_directed_edges": edge_count,
        "graph_possible_directed_edges": possible_edges,
        "graph_initial_density": edge_count / possible_edges,
        "graph_avg_out_degree": float(out_degree.mean()),
        "graph_min_out_degree": int(out_degree.min()) if len(out_degree) else 0,
        "graph_max_out_degree": int(out_degree.max()) if len(out_degree) else 0,
        "graph_zero_out_degree_count": int((out_degree == 0).sum()),
        "graph_quality_mean": float(spec.quality.mean()),
        "graph_quality_std": float(spec.quality.std()),
        "graph_good_quality_count": int((spec.quality > 0.5).sum()),
        "graph_bad_quality_count": int((spec.quality <= 0.5).sum()),
        "graph_flip_target_count": len(spec.flip_targets),
        "graph_flip_targets": ",".join(str(x) for x in spec.flip_targets),
    }
    for key, value in params.items():
        if key in ("graph_type", "env_name"):
            continue
        out[f"graph_requested_{key}"] = value
    return out


ADDITIONAL_INFO_METRICS = [
    "good_service_count",
    "truthful_rating_count",
    "positive_report_count",
    "negative_report_count",
    "service_good_action_rate",
    "truthful_rating_action_rate",
    "endorse_action_density",
    "mean_report_reliability_good_quality",
    "mean_report_reliability_bad_quality",
    "mean_report_reliability_truthful_action",
    "mean_report_reliability_dishonest_action",
    "mean_pi_rater_truthful_action",
    "mean_pi_rater_dishonest_action",
    "mean_pi_chain_good_quality",
    "mean_pi_chain_bad_quality",
    "mean_rho_good_quality",
    "mean_rho_bad_quality",
    "mean_neg_channel",
    "max_neg_channel",
    "mean_pos_channel",
    "max_pos_channel",
    "mean_pos_berp_channel",
    "max_pos_berp_channel",
    "trust_min",
    "trust_max",
    "trust_row_sum_abs_error",
    "endorsement_density",
    "endorsement_churn_rate",
    "reputation_entropy",
    "reputation_gini",
    "reputation_auc_good",
    "precision_at_top_10pct",
    "precision_at_top_20pct",
]


def _binary_auc(scores: torch.Tensor, positive_mask: torch.Tensor) -> float:
    pos = scores[positive_mask]
    neg = scores[~positive_mask]
    if pos.numel() == 0 or neg.numel() == 0:
        return 0.5
    sorted_scores, order = torch.sort(scores)
    sorted_pos = positive_mask[order]
    ranks = torch.arange(1, scores.numel() + 1, device=scores.device, dtype=torch.float32)
    _, counts = torch.unique_consecutive(sorted_scores, return_counts=True)
    starts = torch.cumsum(
        torch.cat([torch.zeros(1, device=scores.device, dtype=torch.long), counts[:-1]]),
        dim=0,
    ).to(torch.float32)
    counts_f = counts.to(torch.float32)
    avg_ranks = (starts + 1.0 + starts + counts_f) / 2.0
    tied_ranks = torch.repeat_interleave(avg_ranks, counts)
    pos_rank_sum = tied_ranks[sorted_pos].sum()
    n_pos = float(pos.numel())
    n_neg = float(neg.numel())
    auc = (pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / max(n_pos * n_neg, 1.0)
    return float(auc.item())


def _precision_at_fraction(scores: torch.Tensor, positive_mask: torch.Tensor, frac: float) -> float:
    if scores.numel() == 0:
        return 0.0
    k = max(1, int(round(float(scores.numel()) * frac)))
    top_idx = torch.topk(scores, k=min(k, scores.numel())).indices
    return float(positive_mask[top_idx].to(torch.float32).mean().item())


def collect_rollout(
    env: RepuLinkFullEnv,
    policy: FullActorCritic,
    rollout_len: int,
    device: torch.device,
    use_service: bool,
    use_rating: bool,
):
    N = env.N
    obs_buf = torch.zeros(rollout_len, N, OBS_DIM, device=device)
    endorse_buf = torch.zeros(rollout_len, N, N, device=device)
    service_buf = torch.ones(rollout_len, N, device=device)
    rating_buf = torch.ones(rollout_len, N, device=device)
    logp_buf = torch.zeros(rollout_len, N, device=device)
    logp_endorse_buf = torch.zeros(rollout_len, N, device=device)
    logp_service_buf = torch.zeros(rollout_len, N, device=device)
    logp_rating_buf = torch.zeros(rollout_len, N, device=device)
    value_buf = torch.zeros(rollout_len, N, device=device)
    reward_buf = torch.zeros(rollout_len, N, device=device)
    reward_endorse_buf = torch.zeros(rollout_len, N, device=device)
    reward_service_buf = torch.zeros(rollout_len, N, device=device)
    reward_rating_buf = torch.zeros(rollout_len, N, device=device)
    done_buf = torch.zeros(rollout_len, N, device=device)

    obs_t = env.observations() if env.t > 0 else env.reset()
    obs_t = obs_t.to(device=device, dtype=torch.float32)
    agent_idx = torch.arange(N, device=device)
    info_log: List[Dict[str, float]] = []
    quality_good = env.q_initial > 0.5
    quality_bad = ~quality_good

    for t in range(rollout_len):
        (
            endorse,
            service,
            rating,
            logp,
            value,
            _,
            logp_endorse,
            logp_service,
            logp_rating,
        ) = policy.act(
            obs_t, agent_idx, use_service=use_service, use_rating=use_rating,
        )
        service_arg = service.long() if use_service else None
        rating_arg = rating.long() if use_rating else None
        next_obs, reward, done_vec, info = env.step(
            endorse, service_behavior=service_arg, rating_behavior=rating_arg,
        )
        obs_buf[t] = obs_t
        endorse_buf[t] = endorse
        service_buf[t] = service
        rating_buf[t] = rating
        logp_buf[t] = logp
        logp_endorse_buf[t] = logp_endorse
        logp_service_buf[t] = logp_service
        logp_rating_buf[t] = logp_rating
        value_buf[t] = value
        reward_buf[t] = reward.to(dtype=torch.float32)
        reward_endorse_buf[t] = info.reward_endorse.to(dtype=torch.float32)
        reward_service_buf[t] = info.reward_service.to(dtype=torch.float32)
        reward_rating_buf[t] = info.reward_rating.to(dtype=torch.float32)
        done_buf[t] = done_vec.to(dtype=torch.float32)
        step_info = {
            "honest_endorse_count": float(info.honest_endorse_count),
            "total_endorse_count": float(info.total_endorse_count),
            "good_service_count": float(info.good_service_count),
            "bad_service_count": float(info.bad_service_count),
            "truthful_rating_count": float(info.truthful_rating_count),
            "dishonest_rating_count": float(info.dishonest_rating_count),
            "malicious_reporting_count": float(info.malicious_reporting_count),
            "positive_report_count": float(info.positive_report_count),
            "negative_report_count": float(info.negative_report_count),
            "service_good_action_rate": float(service.mean().item()) if use_service else 1.0,
            "truthful_rating_action_rate": float(rating.mean().item()) if use_rating else 1.0,
            "endorse_action_density": float(endorse.sum().item() / max(N * (N - 1), 1)),
            "mean_pi_chain": float(info.pi_chain.mean().item()),
            "mean_pi_self_raw": float(info.pi_self_raw.mean().item()),
            "mean_pi_rater": float(info.pi_rater.mean().item()),
            "mean_rho": float(info.rho.mean().item()),
            "mean_rho_self": float(info.rho_self.mean().item()),
            "mean_alpha": float(info.alpha.mean().item()),
            "penalty_mass_raw": float(info.penalty_mass_raw),
            "penalty_mass_used": float(info.penalty_mass_used),
            "penalty_budget_used": float(info.penalty_budget_used),
            "penalty_clip_rate": float(info.penalty_clip_rate),
            "audit_total_count": float(info.audit_total_count),
            "audit_mismatch_count": float(info.audit_mismatch_count),
            "audit_mismatch_rate": float(info.audit_mismatch_rate),
            "mean_report_reliability": float(info.mean_report_reliability),
            "mean_report_reliability_good_quality": float(info.mean_report_reliability_good_quality),
            "mean_report_reliability_bad_quality": float(info.mean_report_reliability_bad_quality),
            "mean_report_reliability_truthful_action": float(info.mean_report_reliability_truthful_action),
            "mean_report_reliability_dishonest_action": float(info.mean_report_reliability_dishonest_action),
            "mean_pi_rater_truthful_action": float(info.mean_pi_rater_truthful_action),
            "mean_pi_rater_dishonest_action": float(info.mean_pi_rater_dishonest_action),
            "mean_pi_chain_good_quality": float(info.mean_pi_chain_good_quality),
            "mean_pi_chain_bad_quality": float(info.mean_pi_chain_bad_quality),
            "mean_rho_good_quality": float(info.mean_rho_good_quality),
            "mean_rho_bad_quality": float(info.mean_rho_bad_quality),
            "mean_neg_channel": float(info.mean_neg_channel),
            "max_neg_channel": float(info.max_neg_channel),
            "mean_pos_channel": float(info.mean_pos_channel),
            "max_pos_channel": float(info.max_pos_channel),
            "mean_pos_berp_channel": float(info.mean_pos_berp_channel),
            "max_pos_berp_channel": float(info.max_pos_berp_channel),
            "trust_min": float(info.trust_min),
            "trust_max": float(info.trust_max),
            "trust_row_sum_abs_error": float(info.trust_row_sum_abs_error),
            "endorsement_density": float(info.endorsement_density),
            "endorsement_churn_rate": float(info.endorsement_churn_rate),
            "reputation_entropy": float(info.reputation_entropy),
            "reputation_gini": float(info.reputation_gini),
            "mean_service_payoff": float(info.service_payoff.mean().item()),
            "mean_reward_endorse": float(info.reward_endorse.mean().item()),
            "mean_reward_service": float(info.reward_service.mean().item()),
            "mean_reward_rating": float(info.reward_rating.mean().item()),
            "R_good_mass": float(info.R[quality_good].sum().item()) if bool(quality_good.any().item()) else 0.0,
            "R_bad_mass": float(info.R[quality_bad].sum().item()) if bool(quality_bad.any().item()) else 0.0,
            "mean_R_good": float(info.R[quality_good].mean().item()) if bool(quality_good.any().item()) else 0.0,
            "mean_R_bad": float(info.R[quality_bad].mean().item()) if bool(quality_bad.any().item()) else 0.0,
            "reputation_auc_good": _binary_auc(info.R, quality_good),
            "precision_at_top_10pct": _precision_at_fraction(info.R, quality_good, 0.10),
            "precision_at_top_20pct": _precision_at_fraction(info.R, quality_good, 0.20),
        }
        info_log.append(step_info)
        if bool(done_vec[0].item()):
            obs_t = env.reset().to(device=device, dtype=torch.float32)
        else:
            obs_t = next_obs.to(device=device, dtype=torch.float32)

    with torch.no_grad():
        _, _, _, last_value = policy.forward(obs_t)
    return (
        obs_buf, endorse_buf, service_buf, rating_buf, logp_buf, value_buf,
        reward_buf, done_buf, last_value, info_log,
        logp_endorse_buf, logp_service_buf, logp_rating_buf,
        reward_endorse_buf, reward_service_buf, reward_rating_buf,
    )


def _ppo_clip_loss(new_logp: torch.Tensor, old_logp: torch.Tensor, advantages: torch.Tensor, cfg: PPOConfig) -> torch.Tensor:
    ratio = torch.exp(new_logp - old_logp)
    adv = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
    unclipped = ratio * adv
    clipped = torch.clamp(ratio, 1 - cfg.clip_eps, 1 + cfg.clip_eps) * adv
    return -torch.min(unclipped, clipped).mean()


def ppo_update(
    policy: FullActorCritic,
    optimizer: torch.optim.Optimizer,
    cfg: PPOConfig,
    batch,
    frac: float,
    use_service: bool,
    use_rating: bool,
    reward_routing: str,
):
    (
        obs,
        endorse,
        service,
        rating,
        old_logp,
        old_logp_endorse,
        old_logp_service,
        old_logp_rating,
        advantages,
        returns,
        adv_endorse,
        adv_service,
        adv_rating,
        agent_idx,
    ) = batch
    B = obs.shape[0]
    idx = torch.randperm(B, device=obs.device)
    mb_size = max(B // cfg.minibatches, 1)
    ent_coef = cfg.entropy_coef(frac)
    losses = []
    for _ in range(cfg.epochs):
        for start in range(0, B, mb_size):
            mb = idx[start:start + mb_size]
            if reward_routing == "head_split":
                parts = policy.evaluate_components(
                    obs[mb],
                    agent_idx[mb],
                    endorse[mb],
                    service[mb],
                    rating[mb],
                    use_service=use_service,
                    use_rating=use_rating,
                )
                new_value = parts["value"]
                entropy = parts["entropy"]
                policy_terms = [
                    _ppo_clip_loss(
                        parts["endorse_logp"],
                        old_logp_endorse[mb],
                        adv_endorse[mb],
                        cfg,
                    )
                ]
                if use_service:
                    policy_terms.append(
                        _ppo_clip_loss(
                            parts["service_logp"],
                            old_logp_service[mb],
                            adv_service[mb],
                            cfg,
                        )
                    )
                if use_rating:
                    policy_terms.append(
                        _ppo_clip_loss(
                            parts["rating_logp"],
                            old_logp_rating[mb],
                            adv_rating[mb],
                            cfg,
                        )
                    )
                policy_loss = torch.stack(policy_terms).mean()
            else:
                new_logp, new_value, entropy = policy.evaluate(
                    obs[mb],
                    agent_idx[mb],
                    endorse[mb],
                    service[mb],
                    rating[mb],
                    use_service=use_service,
                    use_rating=use_rating,
                )
                policy_loss = _ppo_clip_loss(new_logp, old_logp[mb], advantages[mb], cfg)
            value_loss = 0.5 * (returns[mb] - new_value).pow(2).mean()
            loss = policy_loss + cfg.value_coef * value_loss - ent_coef * entropy.mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()
            losses.append((float(policy_loss.item()), float(value_loss.item()), float(entropy.mean().item())))
    return np.mean(losses, axis=0)


def summarize(info_log: List[Dict[str, float]], reward_buf: torch.Tensor, env: RepuLinkFullEnv) -> Dict[str, float]:
    total_endorse = sum(d["total_endorse_count"] for d in info_log)
    honest = sum(d["honest_endorse_count"] for d in info_log)
    denom_actions = max(env.N * len(info_log), 1)
    out = {
        "honest_endorse_rate": honest / max(total_endorse, 1),
        "total_endorse_per_agent": total_endorse / denom_actions,
        "good_service_rate": sum(d["good_service_count"] for d in info_log) / denom_actions,
        "bad_service_rate": sum(d["bad_service_count"] for d in info_log) / denom_actions,
        "truthful_rating_rate": sum(d["truthful_rating_count"] for d in info_log) / denom_actions,
        "dishonest_rating_rate": sum(d["dishonest_rating_count"] for d in info_log) / denom_actions,
        "malicious_reporting_rate": sum(d["malicious_reporting_count"] for d in info_log) / denom_actions,
        "positive_reports_per_agent": sum(d["positive_report_count"] for d in info_log) / denom_actions,
        "negative_reports_per_agent": sum(d["negative_report_count"] for d in info_log) / denom_actions,
        "mean_reward": float(reward_buf.mean().item()),
        "mean_pi_chain": float(np.mean([d["mean_pi_chain"] for d in info_log])),
        "mean_pi_self_raw": float(np.mean([d["mean_pi_self_raw"] for d in info_log])),
        "mean_pi_rater": float(np.mean([d["mean_pi_rater"] for d in info_log])),
        "mean_rho": float(np.mean([d["mean_rho"] for d in info_log])),
        "mean_rho_self": float(np.mean([d["mean_rho_self"] for d in info_log])),
        "mean_alpha": float(np.mean([d["mean_alpha"] for d in info_log])),
        "penalty_mass_raw": float(np.mean([d["penalty_mass_raw"] for d in info_log])),
        "penalty_mass_used": float(np.mean([d["penalty_mass_used"] for d in info_log])),
        "penalty_budget_used": float(np.mean([d["penalty_budget_used"] for d in info_log])),
        "penalty_clip_rate": float(np.mean([d["penalty_clip_rate"] for d in info_log])),
        "audit_reports_per_agent": sum(d["audit_total_count"] for d in info_log) / denom_actions,
        "audit_mismatch_rate": (
            sum(d["audit_mismatch_count"] for d in info_log)
            / max(sum(d["audit_total_count"] for d in info_log), 1.0)
        ),
        "mean_report_reliability": float(np.mean([d["mean_report_reliability"] for d in info_log])),
        "mean_service_payoff": float(np.mean([d["mean_service_payoff"] for d in info_log])),
        "mean_reward_endorse": float(np.mean([d["mean_reward_endorse"] for d in info_log])),
        "mean_reward_service": float(np.mean([d["mean_reward_service"] for d in info_log])),
        "mean_reward_rating": float(np.mean([d["mean_reward_rating"] for d in info_log])),
        "R_good_mass": float(np.mean([d["R_good_mass"] for d in info_log])),
        "R_bad_mass": float(np.mean([d["R_bad_mass"] for d in info_log])),
        "mean_R_good": float(np.mean([d["mean_R_good"] for d in info_log])),
        "mean_R_bad": float(np.mean([d["mean_R_bad"] for d in info_log])),
        "reputation_gap": float(np.mean([d["mean_R_good"] - d["mean_R_bad"] for d in info_log])),
    }
    for key in ADDITIONAL_INFO_METRICS:
        if key in out:
            continue
        if key in info_log[0]:
            out[key] = float(np.mean([d[key] for d in info_log]))
    return out


def write_run_config(
    out_dir: str,
    csv_path: str,
    args,
    env: RepuLinkFullEnv,
    ppo_cfg: PPOConfig,
    n_iters: int,
    use_service: bool,
    use_rating: bool,
    elapsed_seconds: float,
) -> None:
    """Write reproducibility metadata for this seed and tag directory."""
    config_items = {
        "generated_by": "experiments.common.train.write_run_config",
        "finished_at_local": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "csv_path": csv_path,
        "experiment_dir": out_dir,
        "game": args.game,
        "tag": args.tag,
        "seed": args.seed,
        "mechanism": args.mechanism,
        "env": args.env,
        "requested_total_steps": args.total_steps,
        "executed_steps": n_iters * args.rollout,
        "n_iters": n_iters,
        "rollout": args.rollout,
        "horizon": args.horizon,
        "device": args.device,
        "use_service_head": use_service,
        "use_rating_head": use_rating,
        "exogenous_service": args.exogenous_service,
        "reward_routing": args.reward_routing,
        "elapsed_seconds": round(elapsed_seconds, 3),
        "ppo_gamma": args.ppo_gamma,
        "ppo_hidden": args.policy_hidden,
        "ppo_lr": ppo_cfg.lr,
        "ppo_gae_lambda": ppo_cfg.gae_lambda,
        "ppo_clip_eps": ppo_cfg.clip_eps,
        "ppo_epochs": ppo_cfg.epochs,
        "ppo_minibatches": ppo_cfg.minibatches,
        "ppo_entropy_start": ppo_cfg.entropy_start,
        "ppo_entropy_end": ppo_cfg.entropy_end,
        "ppo_value_coef": ppo_cfg.value_coef,
        "ppo_max_grad_norm": ppo_cfg.max_grad_norm,
        "gamma_pen": args.gamma_pen,
        "gamma_rew": args.gamma_rew,
        "beta": args.beta,
        "lambda_": args.lambda_,
        "penalty_budget": args.penalty_budget,
        "max_loss_fraction": args.max_loss_fraction,
        "mu_pen0": args.mu_pen0,
        "mu_rew0": args.mu_rew0,
        "rater_penalty": args.rater_penalty,
        "report_reliability_mode": args.report_reliability_mode,
        "sr_filter": "T=QF+(I_N-Q)U",
        "audit_timing": "slot_end_pre_reputation",
        "audit_rate": args.audit_rate,
        "audit_eta": args.audit_eta,
        "min_report_reliability": args.min_report_reliability,
        "reward_scale": args.reward_scale,
        "edge_cost": args.edge_cost,
        "good_service_payoff": args.good_service_payoff,
        "bad_service_payoff": args.bad_service_payoff,
        "berp_positive_source": args.berp_positive_source,
        "berp_state_mode": args.berp_state_mode,
        "berp_q_threshold": args.berp_q_threshold,
        "policy_arch": args.policy_arch,
        **graph_metadata(env, args.env),
        "env_config": asdict(env.cfg),
    }
    text = "\n".join(f"{key}={value}" for key, value in config_items.items()) + "\n"
    with open(os.path.join(out_dir, f"config_seed{args.seed}.txt"), "w", encoding="utf-8") as f:
        f.write(text)
    with open(os.path.join(out_dir, "config.txt"), "w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--game", choices=("endorsement_game", "reporting_game", "service_game", "reporting_accountability_game", "full_game"), required=True)
    p.add_argument("--mechanism", choices=("forward", "bepp", "berp", "full"), default="full")
    p.add_argument("--gamma-pen", type=float, default=0.10)
    p.add_argument("--gamma-rew", type=float, default=0.1)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--lambda-", dest="lambda_", type=float, default=0.3)
    p.add_argument("--penalty-budget", type=optional_float, default=0.20)
    p.add_argument("--max-loss-fraction", type=optional_float, default=None)
    p.add_argument("--mu-pen0", type=float, default=0.0)
    p.add_argument("--mu-rew0", type=float, default=0.0)
    p.add_argument("--rater-penalty", type=float, default=0.05)
    p.add_argument("--report-reliability-mode", choices=("none", "downweight", "downweight_penalty"), default="none")
    p.add_argument("--audit-rate", type=float, default=1.0)
    p.add_argument("--audit-eta", type=float, default=3.0)
    p.add_argument("--min-report-reliability", type=float, default=0.05)
    p.add_argument("--good-service-payoff", type=float, default=0.0)
    p.add_argument("--bad-service-payoff", type=float, default=0.0)
    p.add_argument("--berp-positive-source", choices=("reported", "audited_positive", "high_q"), default="reported")
    p.add_argument("--berp-state-mode", choices=("full", "rho_only", "e_update_only"), default="full")
    p.add_argument("--berp-q-threshold", type=float, default=0.8)
    p.add_argument("--exogenous-service", action="store_true")
    p.add_argument("--reward-routing", choices=("total", "head_split"), default="total")
    p.add_argument("--policy-arch", choices=("shared", "separate_actor"), default="shared")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--env", type=str, default="er_N50_p0.1")
    p.add_argument("--total-steps", type=int, default=20_000)
    p.add_argument("--rollout", type=int, default=256)
    p.add_argument("--horizon", type=int, default=50)
    p.add_argument("--reward-scale", type=float, default=10.0)
    p.add_argument("--edge-cost", type=float, default=0.005)
    p.add_argument("--policy-hidden", type=int, default=128)
    p.add_argument("--ppo-gamma", type=float, default=0.99)
    p.add_argument("--ppo-lr", type=float, default=3e-4)
    p.add_argument("--ppo-gae-lambda", type=float, default=0.95)
    p.add_argument("--ppo-clip-eps", type=float, default=0.2)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--ppo-minibatches", type=int, default=4)
    p.add_argument("--ppo-entropy-start", type=float, default=0.01)
    p.add_argument("--ppo-entropy-end", type=float, default=0.001)
    p.add_argument("--ppo-value-coef", type=float, default=0.5)
    p.add_argument("--ppo-max-grad-norm", type=float, default=0.5)
    p.add_argument("--out-dir", type=str, default="/scratch/ww3y23/repulink_runs/official_20260430/train")
    p.add_argument("--tag", type=str, required=True)
    p.add_argument("--device", type=str, default="cpu")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    env = make_env(args)
    use_service, use_rating = enabled_heads(args.game)
    if args.exogenous_service:
        use_service = False
    policy = FullActorCritic(env.N, hidden=args.policy_hidden, architecture=args.policy_arch).to(device)
    policy_init = copy.deepcopy(policy).to(device)
    policy_init.eval()
    cfg = PPOConfig(
        lr=args.ppo_lr,
        gamma=args.ppo_gamma,
        gae_lambda=args.ppo_gae_lambda,
        clip_eps=args.ppo_clip_eps,
        epochs=args.ppo_epochs,
        minibatches=args.ppo_minibatches,
        entropy_start=args.ppo_entropy_start,
        entropy_end=args.ppo_entropy_end,
        value_coef=args.ppo_value_coef,
        max_grad_norm=args.ppo_max_grad_norm,
    )
    optimizer = torch.optim.Adam(policy.parameters(), lr=cfg.lr)

    out_dir = os.path.join(args.out_dir, args.game, args.tag)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"seed{args.seed}.csv")

    n_iters = max(args.total_steps // args.rollout, 1)
    rows = []
    t0 = time.time()
    agent_idx_tile = torch.arange(env.N, device=device).repeat(args.rollout)
    print(
        f"[{args.game}/{args.tag}] start mech={args.mechanism} env={args.env} "
        f"steps={args.total_steps} rollout={args.rollout} service={use_service} "
        f"rating={use_rating} policy_arch={args.policy_arch}",
        flush=True,
    )
    for it in range(n_iters):
        frac = it / max(n_iters - 1, 1)
        (
            obs_buf, endorse_buf, service_buf, rating_buf, logp_buf, value_buf,
            reward_buf, done_buf, last_value, info_log,
            logp_endorse_buf, logp_service_buf, logp_rating_buf,
            reward_endorse_buf, reward_service_buf, reward_rating_buf,
        ) = collect_rollout(env, policy, args.rollout, device, use_service, use_rating)
        advantages, returns = compute_gae(
            reward_buf, value_buf, done_buf, last_value, cfg.gamma, cfg.gae_lambda,
        )
        zero_value_buf = torch.zeros_like(value_buf)
        zero_last_value = torch.zeros_like(last_value)
        adv_endorse, _ = compute_gae(
            reward_endorse_buf, zero_value_buf, done_buf, zero_last_value, cfg.gamma, cfg.gae_lambda,
        )
        adv_service, _ = compute_gae(
            reward_service_buf, zero_value_buf, done_buf, zero_last_value, cfg.gamma, cfg.gae_lambda,
        )
        adv_rating, _ = compute_gae(
            reward_rating_buf, zero_value_buf, done_buf, zero_last_value, cfg.gamma, cfg.gae_lambda,
        )
        flat = (
            obs_buf.reshape(-1, OBS_DIM),
            endorse_buf.reshape(-1, env.N),
            service_buf.reshape(-1),
            rating_buf.reshape(-1),
            logp_buf.reshape(-1),
            logp_endorse_buf.reshape(-1),
            logp_service_buf.reshape(-1),
            logp_rating_buf.reshape(-1),
            advantages.reshape(-1),
            returns.reshape(-1),
            adv_endorse.reshape(-1),
            adv_service.reshape(-1),
            adv_rating.reshape(-1),
            agent_idx_tile,
        )
        ploss, vloss, ent = ppo_update(
            policy, optimizer, cfg, flat, frac, use_service, use_rating, args.reward_routing,
        )
        kl = float(policy.policy_kl_against(
            policy_init, obs_buf.reshape(-1, OBS_DIM), agent_idx_tile,
            use_service=use_service, use_rating=use_rating,
        ).item())
        row = {
            "iter": it,
            "step": (it + 1) * args.rollout,
            "game": args.game,
            "tag": args.tag,
            "env": args.env,
            "mechanism": args.mechanism,
            "seed": args.seed,
            "gamma_pen": args.gamma_pen,
            "gamma_rew": args.gamma_rew,
            "penalty_budget": args.penalty_budget,
            "max_loss_fraction": args.max_loss_fraction,
            "mu_pen0": args.mu_pen0,
            "mu_rew0": args.mu_rew0,
            "rater_penalty": args.rater_penalty,
            "report_reliability_mode": args.report_reliability_mode,
            "sr_filter": "T=QF+(I_N-Q)U",
            "audit_timing": "slot_end_pre_reputation",
            "audit_rate": args.audit_rate,
            "audit_eta": args.audit_eta,
            "min_report_reliability": args.min_report_reliability,
            "exogenous_service": args.exogenous_service,
            "reward_routing": args.reward_routing,
            "good_service_payoff": args.good_service_payoff,
            "bad_service_payoff": args.bad_service_payoff,
            "berp_positive_source": args.berp_positive_source,
            "berp_state_mode": args.berp_state_mode,
            "berp_q_threshold": args.berp_q_threshold,
            "policy_arch": args.policy_arch,
            "policy_loss": float(ploss),
            "value_loss": float(vloss),
            "entropy": float(ent),
            "kl_to_init": kl,
            **summarize(info_log, reward_buf, env),
        }
        rows.append(row)
        if (it + 1) % max(n_iters // 5, 1) == 0 or it == n_iters - 1:
            print(
                f"[{args.game}/{args.tag}] it={it+1}/{n_iters} "
                f"h={row['honest_endorse_rate']:.3f} "
                f"badsvc={row['bad_service_rate']:.3f} "
                f"badrep={row['dishonest_rating_rate']:.3f} "
                f"qrep={row['mean_report_reliability']:.3f} "
                f"vol={row['total_endorse_per_agent']:.1f} "
                f"KL={kl:.2f} ({time.time() - t0:.0f}s)",
                flush=True,
            )

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    write_run_config(
        out_dir=out_dir,
        csv_path=csv_path,
        args=args,
        env=env,
        ppo_cfg=cfg,
        n_iters=n_iters,
        use_service=use_service,
        use_rating=use_rating,
        elapsed_seconds=time.time() - t0,
    )
    print(f"[{args.game}/{args.tag}] DONE -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
