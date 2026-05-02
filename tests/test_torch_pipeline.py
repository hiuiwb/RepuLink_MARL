"""Numerical equivalence: core/torch_pipeline (torch) <-> core/ (numpy).

Run on a small instance to keep things fast; the goal is to catch any
algorithmic divergence introduced when porting to torch (typos, missing
clips, wrong epsilons), not to certify CUDA-bit-exact.
"""

import numpy as np
import pytest
import torch

from core.adaptive_alpha import compute_adaptive_alpha as np_alpha
from core.endorsement_manager import EndorsementManager
from core.endorsement_penalty import EndorsementPenalty
from core.endorsement_reward import EndorsementReward
from core.reputation_backward_propagation import ReputationBackwardPropagation
from core.reputation_forward_propagation import ReputationForwardPropagation
from core.reputation_normalisation import ReputationNormalizer
from core.torch_pipeline import (
    backward_propagate as t_backward,
    bepp_penalty as t_bepp,
    berp_reward as t_berp,
    compute_adaptive_alpha as t_alpha,
    forward_propagate as t_forward,
    simplex_project as t_simplex,
    trust_local as t_trust,
    update_endorsements_with_signals as t_update,
)
from core.trustworthiness import TrustworthinessCalculator


def _build_example(N: int = 16, seed: int = 0):
    rng = np.random.default_rng(seed)
    raw_E = rng.random((N, N))
    np.fill_diagonal(raw_E, 0)
    em = EndorsementManager(raw_E, list(range(N)), {i: i for i in range(N)})
    E_np = em.endorsement_matrix.copy()
    pos = rng.integers(0, 5, size=(N, N)).astype(float)
    neg = rng.integers(0, 3, size=(N, N)).astype(float)
    np.fill_diagonal(pos, 0)
    np.fill_diagonal(neg, 0)
    return E_np, pos, neg


def _to_t(x: np.ndarray) -> torch.Tensor:
    return torch.as_tensor(x, dtype=torch.float64)


def test_trust_local_matches():
    _, pos, neg = _build_example()
    T_np = TrustworthinessCalculator(pos, neg).compute_local_trust()
    T_t = t_trust(_to_t(pos), _to_t(neg)).numpy()
    np.testing.assert_allclose(T_np, T_t, atol=1e-6)


def test_alpha_matches():
    E_np, pos, neg = _build_example()
    R = np.full(E_np.shape[0], 1.0 / E_np.shape[0])
    a_np = np_alpha(R, pos, neg, E_np)
    a_t = t_alpha(_to_t(R), _to_t(pos), _to_t(neg), _to_t(E_np)).numpy()
    np.testing.assert_allclose(a_np, a_t, atol=1e-6)


def test_update_with_signals_matches():
    E_np, pos, neg = _build_example()
    em = EndorsementManager(E_np.copy(), list(range(E_np.shape[0])),
                            {i: i for i in range(E_np.shape[0])})
    pos_vec = pos.sum(axis=0)
    neg_vec = neg.sum(axis=0)
    g = np.exp(-0.1 * neg_vec)
    r = 2.0 - np.exp(-0.3 * pos_vec)
    em.update_endorsements_with_signals(g, r)
    E_t = t_update(_to_t(E_np), _to_t(g), _to_t(r)).numpy()
    np.testing.assert_allclose(em.endorsement_matrix, E_t, atol=1e-9)


def test_bepp_matches():
    E_np, _, neg = _build_example()
    neg_vec = neg.sum(axis=0)
    pi_np = EndorsementPenalty(E_np, neg_vec).compute_penalty()
    pi_t = t_bepp(_to_t(E_np), _to_t(neg_vec)).numpy()
    np.testing.assert_allclose(pi_np, pi_t, atol=1e-6)


def test_berp_matches():
    E_np, pos, _ = _build_example()
    pos_vec = pos.sum(axis=0)
    rho_np = EndorsementReward(E_np, pos_vec).compute_reward()
    rho_t = t_berp(_to_t(E_np), _to_t(pos_vec)).numpy()
    np.testing.assert_allclose(rho_np, rho_t, atol=1e-6)


def test_forward_propagate_matches():
    E_np, pos, neg = _build_example()
    T_np = TrustworthinessCalculator(pos, neg).compute_local_trust()
    R_np = ReputationForwardPropagation(T_np, E_np, pos, neg).compute_reputation()
    R_t = t_forward(_to_t(T_np), _to_t(E_np), _to_t(pos), _to_t(neg)).numpy()
    np.testing.assert_allclose(R_np, R_t, atol=1e-5)


def test_backward_and_simplex_match():
    rng = np.random.default_rng(1)
    R_hat = rng.random(8); R_hat /= R_hat.sum()
    pi = rng.random(8) * 0.1
    rho = rng.random(8) * 0.1
    R_np = ReputationBackwardPropagation().apply_backward_propagation(R_hat, pi, rho)
    R_t = t_backward(_to_t(R_hat), _to_t(pi), _to_t(rho)).numpy()
    np.testing.assert_allclose(R_np, R_t, atol=1e-9)
    s_np = ReputationNormalizer().normalize(R_hat)
    s_t = t_simplex(_to_t(R_hat)).numpy()
    np.testing.assert_allclose(s_np, s_t, atol=1e-9)


@pytest.mark.parametrize("N", [4, 16, 64])
def test_full_pipeline_parity(N):
    E_np, pos, neg = _build_example(N=N, seed=N)
    pos_vec = pos.sum(axis=0)
    neg_vec = neg.sum(axis=0)

    # numpy path
    em = EndorsementManager(E_np.copy(), list(range(N)), {i: i for i in range(N)})
    g_np = np.exp(-0.1 * neg_vec)
    r_np = 2.0 - np.exp(-0.3 * pos_vec)
    em.update_endorsements_with_signals(g_np, r_np)
    E_updated_np = em.endorsement_matrix
    T_np = TrustworthinessCalculator(pos, neg).compute_local_trust()
    R_hat_np = ReputationForwardPropagation(T_np, E_updated_np, pos, neg).compute_reputation()
    pi_np = EndorsementPenalty(E_updated_np, neg_vec).compute_penalty()
    rho_np = EndorsementReward(E_updated_np, pos_vec).compute_reward()
    R_final_np = ReputationBackwardPropagation().apply_backward_propagation(R_hat_np, pi_np, rho_np)

    # torch path
    Et = _to_t(E_np)
    pos_t, neg_t = _to_t(pos), _to_t(neg)
    pos_vec_t, neg_vec_t = _to_t(pos_vec), _to_t(neg_vec)
    g_t = torch.exp(-0.1 * neg_vec_t)
    r_t = 2.0 - torch.exp(-0.3 * pos_vec_t)
    E_updated_t = t_update(Et, g_t, r_t)
    T_t = t_trust(pos_t, neg_t)
    R_hat_t = t_forward(T_t, E_updated_t, pos_t, neg_t)
    pi_t = t_bepp(E_updated_t, neg_vec_t)
    rho_t = t_berp(E_updated_t, pos_vec_t)
    R_final_t = t_backward(R_hat_t, pi_t, rho_t).numpy()

    np.testing.assert_allclose(R_final_np, R_final_t, atol=1e-5)
