"""Backward adjustment R_tilde = R_hat - pi + rho followed by simplex projection
(paper Algorithm 1 lines 10-11)."""

import numpy as np

from core.config import EPSILON


class ReputationBackwardPropagation:
    def __init__(self, epsilon: float = EPSILON):
        self.epsilon = float(epsilon)

    def apply_backward_propagation(
        self,
        forward_reputation: np.ndarray,
        penalty_vector: np.ndarray,
        reward_vector: np.ndarray,
    ) -> np.ndarray:
        adjusted = (
            np.asarray(forward_reputation)
            - np.asarray(penalty_vector)
            + np.asarray(reward_vector)
        )
        adjusted = np.maximum(adjusted, 0.0)
        return adjusted / (adjusted.sum() + self.epsilon)
