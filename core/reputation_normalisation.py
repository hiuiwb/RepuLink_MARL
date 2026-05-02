"""L1 simplex projection used after every reputation update
(paper Eq. eq:reputation_normalization)."""

import numpy as np

from core.config import EPSILON


class ReputationNormalizer:
    def __init__(self, epsilon: float = EPSILON):
        self.epsilon = float(epsilon)

    def normalize(self, reputation: np.ndarray) -> np.ndarray:
        """Clip to the non-negative orthant, then L1-normalize.

        Returns ``max(R, 0) / (||max(R, 0)||_1 + c)``.
        """
        clipped = np.maximum(np.asarray(reputation), 0.0)
        return clipped / (clipped.sum() + self.epsilon)
