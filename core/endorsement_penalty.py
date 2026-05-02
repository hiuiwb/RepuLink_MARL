"""Backward Endorsement Penalty Propagation (BEPP), paper Eq. eq:endorser penalty.

    pi = sum_{k=1}^{K} gamma^k E^k (1 - g(N)),
    g(N_j) = exp(-beta * N_j) in (0, 1].

For row-stochastic E and gamma in (0, 1) the series converges to the closed form
gamma E (I - gamma E)^{-1} (1 - g(N)) (paper Theorem thm:backward-convergence).
"""

import logging
from typing import Union

import numpy as np
from scipy import sparse

from core.config import BETA, CONVERGENCE_THRESHOLD, EPSILON, GAMMA, MAX_ITER

logger = logging.getLogger(__name__)

ArrayLike = Union[np.ndarray, sparse.spmatrix]


def _validate_and_copy_E(endorsement_matrix: ArrayLike) -> ArrayLike:
    if sparse.issparse(endorsement_matrix):
        E = endorsement_matrix.tocsr().astype(np.float64).copy()
        row_sums = np.asarray(E.sum(axis=1)).ravel()
    else:
        E = np.asarray(endorsement_matrix, dtype=np.float64).copy()
        row_sums = E.sum(axis=1)
    ok = (row_sums == 0) | np.isclose(row_sums, 1.0, atol=1e-6)
    if not np.all(ok):
        bad = int(np.sum(~ok))
        raise ValueError(
            f"endorsement_matrix must be row-stochastic (or zero rows); "
            f"{bad} row(s) violate the constraint."
        )
    return E


def _matvec(M: ArrayLike, v: np.ndarray) -> np.ndarray:
    return np.asarray(M @ v).ravel() if sparse.issparse(M) else M @ v


class EndorsementPenalty:
    def __init__(
        self,
        endorsement_matrix: ArrayLike,
        negative_feedback: np.ndarray,
        gamma: float = GAMMA,
        beta: float = BETA,
        max_iter: int = MAX_ITER,
        tol: float = CONVERGENCE_THRESHOLD,
    ):
        if not (0.0 < gamma < 1.0):
            raise ValueError(f"gamma must be in (0, 1); got {gamma}")
        self.E = _validate_and_copy_E(endorsement_matrix)
        self.negative_feedback = np.asarray(negative_feedback, dtype=np.float64)
        self.gamma = float(gamma)
        self.beta = float(beta)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.epsilon = EPSILON

    def compute_penalty_signal(self) -> np.ndarray:
        """g(N_j) = exp(-beta * N_j), values in (0, 1]."""
        return np.exp(-self.beta * self.negative_feedback)

    def compute_penalty(self) -> np.ndarray:
        """Truncated power-series sum_{k=1..K} gamma^k E^k (1 - g(N))."""
        signal = 1.0 - self.compute_penalty_signal()  # in [0, 1)
        if np.linalg.norm(signal, 1) < self.tol:
            logger.debug("BEPP: (1 - g(N)) ~ 0; pi = 0.")
            return np.zeros_like(signal)

        pi = np.zeros_like(signal)
        Ek_s = signal.copy()
        for k in range(1, self.max_iter + 1):
            Ek_s = _matvec(self.E, Ek_s)
            term_k = (self.gamma ** k) * Ek_s
            pi += term_k
            if np.sum(np.abs(term_k)) < self.tol:
                logger.debug("BEPP converged in %d iterations.", k)
                return pi

        logger.debug("BEPP hit max_iter=%d without full convergence.", self.max_iter)
        return pi
