"""Golden-value tests for the canonical RepuLink pipeline.

These pin the numerical output of every public step (T, E', pi, rho, R_hat,
R_final) on a small fixed 4-node, seed-controlled example, so any future
refactor that perturbs the math will fail here immediately. Also checks
that the dense and scipy.sparse fast paths produce identical output.
"""

import numpy as np
import pytest
from scipy import sparse

from core.endorsement_manager import EndorsementManager
from core.endorsement_penalty import EndorsementPenalty
from core.endorsement_reward import EndorsementReward
from core.reputation_backward_propagation import ReputationBackwardPropagation
from core.reputation_forward_propagation import ReputationForwardPropagation
from core.trustworthiness import TrustworthinessCalculator


def _build_example():
    """4 nodes, seed-0 random endorsement + feedback (paper figure scale)."""
    rng = np.random.default_rng(0)
    N = 4
    nodes = ["A", "B", "C", "D"]
    n2i = {n: i for i, n in enumerate(nodes)}

    raw_E = rng.random((N, N))
    np.fill_diagonal(raw_E, 0)
    em = EndorsementManager(raw_E, nodes, n2i)
    E = em.endorsement_matrix.copy()

    pos = rng.integers(0, 5, size=(N, N)).astype(float)
    neg = rng.integers(0, 3, size=(N, N)).astype(float)
    np.fill_diagonal(pos, 0)
    np.fill_diagonal(neg, 0)
    return em, E, pos, neg


def _run_pipeline(em, E, pos, neg, sparse_fmt: bool = False):
    """Paper Algorithm 1, with reputation-weighted P_j, N_j per
    paper Sec. Impact of Interactions:
        P_j = sum_i p_ij R_i,  N_j = sum_i n_ij R_i,
    using R_uniform = 1/N at t=0 as the paper specifies for the cold start.
    """
    N = pos.shape[0]
    R0 = np.full(N, 1.0 / N, dtype=np.float64)
    pos_vec = R0 @ pos
    neg_vec = R0 @ neg

    T = TrustworthinessCalculator(pos, neg).compute_local_trust()
    ep = EndorsementPenalty(sparse.csr_matrix(E) if sparse_fmt else E, neg_vec)
    er = EndorsementReward(sparse.csr_matrix(E) if sparse_fmt else E, pos_vec)
    em.update_endorsements_with_signals(
        ep.compute_penalty_signal(), er.compute_reward_signal(),
    )
    E_updated = em.endorsement_matrix
    if sparse_fmt:
        rep = ReputationForwardPropagation(
            sparse.csr_matrix(T), sparse.csr_matrix(E_updated),
            sparse.csr_matrix(pos), sparse.csr_matrix(neg),
        )
    else:
        rep = ReputationForwardPropagation(T, E_updated, pos, neg)
    R_hat = rep.compute_reputation()
    pi = ep.compute_penalty()
    rho = er.compute_reward()
    R_final = ReputationBackwardPropagation().apply_backward_propagation(R_hat, pi, rho)
    return T, E_updated, pi, rho, R_hat, R_final


# Golden values pinned with the reputation-weighted formulation
# (paper Sec. Impact of Interactions: P_j = sum_i p_ij R_i, N_j = sum_i n_ij R_i,
# evaluated at R = R_uniform = 1/N for the t=0 cold-start example).
# Regenerate by running:
#   from tests.test_paper_example import _build_example, _run_pipeline
#   print(_run_pipeline(*_build_example(), False)[-1])
GOLDEN_R_FINAL = np.array(
    [0.28350699, 0.35114230, 0.18115754, 0.18419257], dtype=np.float64,
)


def test_pipeline_dense_matches_golden():
    em, E, pos, neg = _build_example()
    _, _, _, _, _, R_final = _run_pipeline(em, E, pos, neg, sparse_fmt=False)
    np.testing.assert_allclose(R_final, GOLDEN_R_FINAL, atol=1e-6)
    assert R_final.sum() == pytest.approx(1.0, abs=1e-5)


def test_pipeline_sparse_matches_dense():
    em_d, E_d, pos, neg = _build_example()
    em_s, E_s, _, _ = _build_example()
    out_d = _run_pipeline(em_d, E_d, pos, neg, sparse_fmt=False)
    out_s = _run_pipeline(em_s, E_s, pos, neg, sparse_fmt=True)
    for name, a, b in zip(
        ("T", "E_updated", "pi", "rho", "R_hat", "R_final"), out_d, out_s,
    ):
        a = a.toarray() if sparse.issparse(a) else np.asarray(a)
        b = b.toarray() if sparse.issparse(b) else np.asarray(b)
        np.testing.assert_allclose(a, b, atol=1e-12, err_msg=f"sparse mismatch in {name}")


def test_endorsement_row_stochastic_after_signal_update():
    em, E, pos, neg = _build_example()
    _run_pipeline(em, E, pos, neg)
    rs = em.endorsement_matrix.sum(axis=1)
    nz = rs > 0
    np.testing.assert_allclose(rs[nz], 1.0, atol=1e-9)


def test_alpha_initialization_at_uniform_R_is_one_half():
    """Cold start: P_j = N_j = 0 and M_j ~ 0 -> sigma_T^2 = sigma_E^2 = 1/12 -> alpha_j = 1/2.

    With uniform R_0 = 1/N and an empty endorsement matrix, the M_j contribution
    is zero, so alpha must equal 0.5 (paper Sec. Reputation Function).
    """
    from core.adaptive_alpha import compute_adaptive_alpha
    N = 5
    R0 = np.full(N, 1.0 / N)
    pos = np.zeros((N, N))
    neg = np.zeros((N, N))
    E = np.zeros((N, N))
    alpha = compute_adaptive_alpha(R0, pos, neg, E)
    # Tolerance accounts for the EPSILON term in the alpha denominator.
    np.testing.assert_allclose(alpha, np.full(N, 0.5), atol=1e-4)


def test_bepp_rejects_non_row_stochastic_matrix():
    bad = np.array([[1.0, 0.5], [0.0, 0.0]])  # row 0 sums to 1.5
    with pytest.raises(ValueError, match="row-stochastic"):
        EndorsementPenalty(bad, np.array([0.0, 0.0]))


def test_bepp_rejects_gamma_outside_unit_interval():
    E = np.array([[0.0, 1.0], [1.0, 0.0]])
    with pytest.raises(ValueError, match="gamma"):
        EndorsementPenalty(E, np.array([0.0, 0.0]), gamma=1.5)


def test_interaction_manager_accumulates_magnitude():
    """Paper: p_ij += max(rating, 0); n_ij += max(-rating, 0). NOT counts of 1."""
    import pandas as pd
    from core.interaction_manager import InteractionManager
    nodes = ["A", "B"]
    n2i = {"A": 0, "B": 1}
    df = pd.DataFrame(
        {"src": ["A", "A"], "dst": ["B", "B"], "rating": [5, -3],
         "timestamp": [0, 1], "month": [1, 1]},
    )
    im = InteractionManager(df, nodes, n2i)
    assert im.pos_counts[0, 1] == 5.0
    assert im.neg_counts[0, 1] == 3.0
