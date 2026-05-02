"""Endorsement-matrix bookkeeping and the canonical signal-driven update
(paper Sec. Endorsement Updating):

    E' = E (.) (1 . (g(N) (.) r(P))^T),    E'_{ij} = E_{ij} g(N_j) r(P_j),

followed by row-renormalization. Rows are kept L1-normalized (sum to 1) at
all times, which corresponds to the row-stochastic E used everywhere else
in the model.
"""

import logging
from typing import Dict, List

import numpy as np

logger = logging.getLogger(__name__)


def _renormalize_rows(M: np.ndarray) -> None:
    """In-place row L1-normalization; zero rows are left as zero."""
    row_sums = M.sum(axis=1, keepdims=True)
    nz = row_sums.squeeze(-1) > 0
    M[nz] = M[nz] / row_sums[nz]


class EndorsementManager:
    def __init__(
        self,
        endorsement_matrix: np.ndarray,
        nodes: List,
        node_to_index: Dict,
    ):
        """``endorsement_matrix`` is N x N; rows are normalized in-place."""
        self.endorsement_matrix = np.asarray(endorsement_matrix, dtype=np.float64).copy()
        self.nodes = list(nodes)
        self.node_to_index = dict(node_to_index)
        _renormalize_rows(self.endorsement_matrix)

    def normalize_all_rows(self) -> None:
        _renormalize_rows(self.endorsement_matrix)

    # ------------------------------------------------------------------
    def add_endorsement(self, from_node, to_node) -> None:
        """Add an endorsement and keep the row L1-normalized."""
        if from_node not in self.node_to_index or to_node not in self.node_to_index:
            logger.warning("add_endorsement: unknown node '%s' or '%s'.", from_node, to_node)
            return
        i = self.node_to_index[from_node]
        j = self.node_to_index[to_node]
        if self.endorsement_matrix[i, j] > 0:
            return  # already endorsed
        n = int(np.count_nonzero(self.endorsement_matrix[i, :]))
        if n > 0:
            self.endorsement_matrix[i, :] *= n / (n + 1)
        self.endorsement_matrix[i, j] = 1.0 / (n + 1)

    def remove_endorsement(self, from_node, to_node) -> None:
        """Remove an endorsement and re-normalize the row."""
        if from_node not in self.node_to_index or to_node not in self.node_to_index:
            logger.warning("remove_endorsement: unknown node '%s' or '%s'.", from_node, to_node)
            return
        i = self.node_to_index[from_node]
        j = self.node_to_index[to_node]
        if self.endorsement_matrix[i, j] == 0:
            return
        self.endorsement_matrix[i, j] = 0.0
        s = self.endorsement_matrix[i, :].sum()
        if s > 0:
            self.endorsement_matrix[i, :] /= s

    # ------------------------------------------------------------------
    def update_endorsements_with_signals(
        self,
        penalty_signal: np.ndarray,
        reward_signal: np.ndarray,
    ) -> None:
        """Canonical paper update: E'_{ij} = E_{ij} * g(N_j) * r(P_j), then row-renormalize.

        ``penalty_signal`` is g(N) in (0, 1] and ``reward_signal`` is r(P) in (1, 2);
        their product (0, 2) is applied along the endorsee dimension (columns).
        """
        scale = np.asarray(penalty_signal, dtype=self.endorsement_matrix.dtype) * \
                np.asarray(reward_signal, dtype=self.endorsement_matrix.dtype)
        self.endorsement_matrix = self.endorsement_matrix * scale[np.newaxis, :]
        _renormalize_rows(self.endorsement_matrix)
