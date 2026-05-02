"""Pairwise trustworthiness (paper Eqs. eq:trustworthiness, eq:normalized_trustworthiness).

    T_hat_ij = (p_ij - n_ij) / (p_ij + n_ij + c),
    T_ij     = max(T_hat_ij, 0) / (sum_k max(T_hat_ik, 0) + c)        (row-stochastic).
"""

from typing import Optional

import numpy as np

from core.config import EPSILON


class TrustworthinessCalculator:
    def __init__(
        self,
        pos_matrix: np.ndarray,
        neg_matrix: np.ndarray,
        epsilon: float = EPSILON,
    ):
        self.pos_matrix = np.asarray(pos_matrix, dtype=np.float64)
        self.neg_matrix = np.asarray(neg_matrix, dtype=np.float64)
        self.epsilon = float(epsilon)

    def compute_raw_trust(self) -> np.ndarray:
        """T_hat_ij = (p_ij - n_ij) / (p_ij + n_ij + epsilon)."""
        return (self.pos_matrix - self.neg_matrix) / (
            self.pos_matrix + self.neg_matrix + self.epsilon
        )

    def normalize_trust(self, T: Optional[np.ndarray] = None) -> np.ndarray:
        """Row-wise normalization with negative entries clipped to zero."""
        if T is None:
            T = self.compute_raw_trust()
        T_pos = np.maximum(T, 0.0)
        row_sums = T_pos.sum(axis=1, keepdims=True)
        nz = row_sums.squeeze(-1) > 0
        out = np.zeros_like(T_pos)
        out[nz] = T_pos[nz] / (row_sums[nz] + self.epsilon)
        return out

    def compute_local_trust(self) -> np.ndarray:
        return self.normalize_trust(self.compute_raw_trust())
