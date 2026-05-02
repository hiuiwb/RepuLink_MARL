"""Backward Endorsement Reward Propagation (BERP), paper Eq. eq:endorser rewards.

    rho = sum_{k=1}^{K} gamma^k E^k (r(P) - 1),
    r(P_j) = 2 - exp(-lambda * P_j) in (1, 2).

For row-stochastic E and gamma in (0, 1) the series converges to the closed form
gamma E (I - gamma E)^{-1} (r(P) - 1) (paper Theorem thm:backward-convergence).
"""

import logging

import numpy as np

from core.config import CONVERGENCE_THRESHOLD, EPSILON, GAMMA, LAMBDA, MAX_ITER
from core.endorsement_penalty import ArrayLike, _matvec, _validate_and_copy_E

logger = logging.getLogger(__name__)


class EndorsementReward:
    def __init__(
        self,
        endorsement_matrix: ArrayLike,
        positive_feedback: np.ndarray,
        gamma: float = GAMMA,
        lambda_param: float = LAMBDA,
        max_iter: int = MAX_ITER,
        tol: float = CONVERGENCE_THRESHOLD,
    ):
        if not (0.0 < gamma < 1.0):
            raise ValueError(f"gamma must be in (0, 1); got {gamma}")
        self.E = _validate_and_copy_E(endorsement_matrix)
        self.positive_feedback = np.asarray(positive_feedback, dtype=np.float64)
        self.gamma = float(gamma)
        self.lambda_param = float(lambda_param)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.epsilon = EPSILON

    def compute_reward_signal(self) -> np.ndarray:
        """r(P_j) = 2 - exp(-lambda * P_j), values in (1, 2)."""
        return 2.0 - np.exp(-self.lambda_param * self.positive_feedback)

    def compute_reward(self) -> np.ndarray:
        """Truncated power-series sum_{k=1..K} gamma^k E^k (r(P) - 1)."""
        signal = self.compute_reward_signal() - 1.0  # in (0, 1)
        if np.linalg.norm(signal, 1) < self.tol:
            logger.debug("BERP: (r(P) - 1) ~ 0; rho = 0.")
            return np.zeros_like(signal)

        rho = np.zeros_like(signal)
        Ek_s = signal.copy()
        for k in range(1, self.max_iter + 1):
            Ek_s = _matvec(self.E, Ek_s)
            term_k = (self.gamma ** k) * Ek_s
            rho += term_k
            if np.sum(np.abs(term_k)) < self.tol:
                logger.debug("BERP converged in %d iterations.", k)
                return rho

        logger.debug("BERP hit max_iter=%d without full convergence.", self.max_iter)
        return rho
