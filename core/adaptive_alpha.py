# adaptive_alpha.py
"""Per-node Bayesian adaptive mixing coefficient alpha_j (paper Sec. Reputation Function).

Computes
    alpha_j = sigma_E^2(j) / (sigma_T^2(j) + sigma_E^2(j))
from:

  * T-layer Beta-binomial posterior with reputation-weighted counts
        P_j = sum_i p_ij * R_i,    N_j = sum_i n_ij * R_i
    giving
        sigma_T^2(j) = (P_j + tau)(N_j + tau)
                       / [(P_j + N_j + 2 tau)^2 * (P_j + N_j + 2 tau + 1)]

  * E-layer effective-sample-size form with endorsement mass
        M_j = sum_i E_ij * R_i
    giving
        sigma_max^2 = Var[Beta(tau, tau)] = 1 / (4 * (2 tau + 1))   (= 1/12 for tau=1)
        sigma_E^2(j) = sigma_max^2 / (1 + M_j)

These reputation-weighted aggregates are distinct from the raw column
sums (sum_i p_ij, sum_i n_ij) that feed the Impact-of-Interactions
signals g(N), r(P); the latter remain unweighted as in the original
model definitions.
"""

from typing import Tuple

import numpy as np
from scipy import sparse

from core.config import EPSILON, TAU_PRIOR


def _rweight(R: np.ndarray, M) -> np.ndarray:
    """Compute ``R @ M`` for either dense or sparse ``M`` and return a 1D array."""
    if sparse.issparse(M):
        return np.asarray(R @ M).ravel()
    return np.asarray(R, dtype=np.float64) @ np.asarray(M, dtype=np.float64)


def compute_aggregates(
    reputation: np.ndarray,
    pos_matrix,
    neg_matrix,
    endorsement_matrix,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reputation-weighted aggregates P_j, N_j, M_j (paper Sec. Reputation Function).

    Accepts dense ``np.ndarray`` or any ``scipy.sparse`` matrix; computes
    ``out[j] = sum_i R_i * M[i, j]`` in either case.
    """
    R = np.asarray(reputation, dtype=np.float64)
    return _rweight(R, pos_matrix), _rweight(R, neg_matrix), _rweight(R, endorsement_matrix)


def compute_posterior_variances(
    P: np.ndarray,
    N_vec: np.ndarray,
    M: np.ndarray,
    tau: float = TAU_PRIOR,
) -> Tuple[np.ndarray, np.ndarray]:
    """Beta-binomial posterior variances sigma_T^2(j), sigma_E^2(j).

    Args:
        P, N_vec, M: reputation-weighted aggregates from
            :func:`compute_aggregates`.
        tau: Beta(tau, tau) prior strength; tau=1 = uniform Beta(1,1).

    Returns:
        ``(sigma_T_sq, sigma_E_sq)`` -- two 1D arrays of length N.
    """
    a_T = P + tau
    b_T = N_vec + tau
    sum_T = a_T + b_T
    sigma_T_sq = (a_T * b_T) / (sum_T * sum_T * (sum_T + 1.0))

    sigma_max_sq = 1.0 / (4.0 * (2.0 * tau + 1.0))
    sigma_E_sq = sigma_max_sq / (1.0 + M)
    return sigma_T_sq, sigma_E_sq


def compute_adaptive_alpha(
    reputation: np.ndarray,
    pos_matrix: np.ndarray,
    neg_matrix: np.ndarray,
    endorsement_matrix: np.ndarray,
    tau: float = TAU_PRIOR,
    eps: float = EPSILON,
) -> np.ndarray:
    """Per-node mixing coefficient alpha_j (paper Eq. eq:adaptive-alpha).

    ``alpha_j = sigma_E^2(j) / (sigma_T^2(j) + sigma_E^2(j))``.

    Args:
        reputation: current reputation vector R^(t) of length N.
        pos_matrix, neg_matrix: N x N positive/negative interaction-feedback
            matrices.
        endorsement_matrix: N x N normalized endorsement matrix.
        tau: Beta(tau, tau) prior strength.
        eps: numerical-stability constant.

    Returns:
        1D array of length N, dtype float64, clipped to [0, 1].
    """
    P, N_vec, M = compute_aggregates(reputation, pos_matrix, neg_matrix,
                                     endorsement_matrix)
    sigma_T_sq, sigma_E_sq = compute_posterior_variances(P, N_vec, M, tau=tau)
    alpha = sigma_E_sq / (sigma_T_sq + sigma_E_sq + eps)
    return np.clip(alpha, 0.0, 1.0)
