import torch

from experiments.common.env import FullGameConfig, RepuLinkFullEnv
from experiments.common.graph import er_graph


def test_reliability_adjusted_trustworthiness_uses_neutral_prior():
    spec = er_graph(N=4, p=0.5, seed=0)
    cfg = FullGameConfig(
        game="full_game",
        report_reliability_mode="downweight",
        audit_rate=1.0,
    )
    env = RepuLinkFullEnv(spec, cfg)
    env.pos.zero_()
    env.neg.zero_()
    env.pos[0, 1] = 1.0
    env.report_reliability = torch.tensor([0.25, 1.0, 1.0, 1.0])

    T = env._reliability_adjusted_trustworthiness(env.report_reliability)

    assert torch.allclose(T[0], torch.tensor([0.0, 0.5, 0.25, 0.25]))
    assert torch.allclose(T[0].sum(), torch.tensor(1.0))


def test_slot_audit_updates_rater_penalty_before_reputation_update():
    spec = er_graph(N=6, p=0.5, seed=1)
    cfg = FullGameConfig(
        game="full_game",
        report_reliability_mode="downweight_penalty",
        rater_penalty=0.05,
        audit_rate=1.0,
        audit_eta=3.0,
        min_report_reliability=0.05,
    )
    env = RepuLinkFullEnv(spec, cfg)
    endorse = torch.ones((env.N, env.N), dtype=torch.float32)
    endorse.fill_diagonal_(0.0)
    service = torch.ones(env.N, dtype=torch.long)
    rating = torch.ones(env.N, dtype=torch.long)
    rating[:2] = 0

    _, _, _, info = env.step(endorse, service_behavior=service, rating_behavior=rating)

    assert info.dishonest_rating_count == 2
    assert float(info.report_reliability[:2].mean().item()) < 1.0
    assert float(info.pi_rater[:2].mean().item()) > 0.0
