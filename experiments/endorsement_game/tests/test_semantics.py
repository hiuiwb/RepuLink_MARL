import torch

from core.torch_pipeline import bepp_penalty, update_endorsements_with_signals
from experiments.common.env import FullGameConfig, RepuLinkFullEnv
from experiments.common.graph import er_graph
from experiments.common.smoke import run_smoke


def test_endorsement_game_semantics():
    summary = run_smoke("endorsement_game")
    assert summary["bad_service_count"] > 0.0
    assert summary["dishonest_rating_count"] == 0.0
    assert summary["malicious_reporting_count"] == 0.0


def test_bepp_uses_pre_signal_endorsement_matrix():
    spec = er_graph(N=12, p=0.2, seed=7)
    cfg = FullGameConfig(
        game="endorsement_game",
        mechanism="bepp",
        gamma_pen=0.4,
        beta=2.0,
        penalty_budget=None,
        max_loss_fraction=None,
    )
    env = RepuLinkFullEnv(spec, cfg)
    endorse = torch.ones((env.N, env.N), dtype=torch.float32)
    endorse.fill_diagonal_(0.0)
    service = torch.ones(env.N, dtype=torch.long)
    service[:4] = 0

    before_R = env.R.clone()
    _, _, _, info = env.step(endorse, service_behavior=service)

    row_sums = endorse.sum(dim=1, keepdim=True)
    pre_signal_E = endorse / row_sums
    neg_vec = before_R @ env.neg
    expected = bepp_penalty(
        pre_signal_E, neg_vec, gamma=cfg.gamma_pen, beta=cfg.beta,
    )
    assert torch.allclose(info.pi_chain_raw.cpu(), expected.cpu(), atol=1e-6)

    g_vec = torch.exp(-cfg.beta * neg_vec)
    post_signal_E = update_endorsements_with_signals(
        pre_signal_E, g_vec, torch.ones_like(g_vec),
    )
    post_signal_pi = bepp_penalty(
        post_signal_E, neg_vec, gamma=cfg.gamma_pen, beta=cfg.beta,
    )
    assert not torch.allclose(expected.cpu(), post_signal_pi.cpu(), atol=1e-5)
