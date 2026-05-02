"""Forward reputation propagation R^{(t+1)} = W R^{(t)} (paper Eq. eq:reputation).

    W = diag(alpha) T^T + diag(1 - alpha) E^T,
    alpha_j = sigma_E^2(j) / (sigma_T^2(j) + sigma_E^2(j))      (Eq. eq:adaptive-alpha)

alpha is a per-node vector recomputed every iteration from the current
reputation R^{(t)}. W remains column-stochastic for any alpha in [0, 1]^N
(Remark rem:bayesian-backward-compat), so the iteration stays on the simplex.

Variable names match the paper: ``T`` is the row-normalized trustworthiness
matrix and ``E`` is the row-normalized endorsement matrix.
"""

import logging
from typing import Optional, Union

import numpy as np
from scipy import sparse

from core.adaptive_alpha import compute_adaptive_alpha
from core.config import CONVERGENCE_THRESHOLD, EPSILON, MAX_ITER, TAU_PRIOR

logger = logging.getLogger(__name__)

ArrayLike = Union[np.ndarray, sparse.spmatrix]


def _as_matrix(M: ArrayLike) -> ArrayLike:
    """Keep sparse as sparse (CSR for fast matvec); cast dense to float64."""
    if sparse.issparse(M):
        return M.tocsr().astype(np.float64)
    return np.asarray(M, dtype=np.float64)


def _matvec(M: ArrayLike, v: np.ndarray) -> np.ndarray:
    return np.asarray(M @ v).ravel() if sparse.issparse(M) else M @ v


class ReputationForwardPropagation:
    """Power iteration with the adaptive operator W until convergence."""

    def __init__(
        self,
        trust_matrix: ArrayLike,
        endorsement_matrix: ArrayLike,
        pos_matrix: ArrayLike,
        neg_matrix: ArrayLike,
        tau: float = TAU_PRIOR,
        max_iter: int = MAX_ITER,
        tol: float = CONVERGENCE_THRESHOLD,
    ):
        """All matrices are N x N; pos/neg are the raw interaction-feedback
        aggregates p_ij and n_ij. Sparse (scipy.sparse) inputs are accepted
        and used in-place via sparse matvec (no dense materialization).
        """
        self.T = _as_matrix(trust_matrix)
        self.E = _as_matrix(endorsement_matrix)
        self.pos_matrix = _as_matrix(pos_matrix)
        self.neg_matrix = _as_matrix(neg_matrix)
        self.Tt = self.T.T.tocsr() if sparse.issparse(self.T) else self.T.T
        self.Et = self.E.T.tocsr() if sparse.issparse(self.E) else self.E.T
        self.tau = float(tau)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.epsilon = EPSILON

    def compute_reputation(
        self,
        initial_reputation: Optional[np.ndarray] = None,
        refine_iters: int = 50,
    ) -> np.ndarray:
        """Run the adaptive power iteration until convergence, then refine.

        After the adaptive loop converges, we freeze ``alpha`` at its limit
        value and run up to ``refine_iters`` additional purely-linear power
        iterations with the time-invariant operator
        ``W = diag(alpha) T^T + diag(1 - alpha) E^T``. This is the regime in
        which the convergence proof (Theorem thm:forward-convergence) applies,
        and it cleans up any residual perturbation from the time-varying
        alpha trajectory.

        Returns the L1-normalized reputation vector of length N (float64).
        """
        N = self.T.shape[0]
        if initial_reputation is None:
            R = np.full(N, 1.0 / N, dtype=np.float64)
        else:
            R = np.asarray(initial_reputation, dtype=np.float64).copy()
            R = R / (R.sum() + self.epsilon)

        alpha = compute_adaptive_alpha(
            R, self.pos_matrix, self.neg_matrix, self.E,
            tau=self.tau, eps=self.epsilon,
        )
        for iteration in range(self.max_iter):
            alpha = compute_adaptive_alpha(
                R, self.pos_matrix, self.neg_matrix, self.E,
                tau=self.tau, eps=self.epsilon,
            )
            R_new = alpha * _matvec(self.Tt, R) + (1.0 - alpha) * _matvec(self.Et, R)
            R_new = R_new / (R_new.sum() + self.epsilon)
            if np.linalg.norm(R_new - R, 1) < self.tol:
                logger.debug("Forward propagation converged in %d iterations.", iteration + 1)
                R = R_new
                break
            R = R_new
        else:
            logger.debug("Forward propagation hit max_iter=%d without convergence.", self.max_iter)

        for _ in range(int(refine_iters)):
            R_new = alpha * _matvec(self.Tt, R) + (1.0 - alpha) * _matvec(self.Et, R)
            R_new = R_new / (R_new.sum() + self.epsilon)
            if np.linalg.norm(R_new - R, 1) < self.tol:
                R = R_new
                break
            R = R_new
        return R
