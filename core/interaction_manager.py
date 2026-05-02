"""Maintain (pos, neg) feedback aggregates per paper Sec. Impact of Interactions.

For every interaction with rating r in [-10, 10], the magnitude is accumulated
(paper: "Positive scores are aggregated into the cumulative positive feedback
p_ij, and the absolute values of negative scores are aggregated into the
cumulative negative feedback n_ij"):

    p_ij += max(r, 0)
    n_ij += max(-r, 0)

The interactions DataFrame is expected to have columns
``["src", "dst", "rating", "timestamp", "month"]``.
"""

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class InteractionManager:
    def __init__(self, interactions: pd.DataFrame, nodes: List, node_to_index: Dict):
        self.interactions = interactions.copy()
        self.nodes = list(nodes)
        self.node_to_index = dict(node_to_index)

        N = len(self.nodes)
        self.pos_counts = np.zeros((N, N), dtype=np.float64)
        self.neg_counts = np.zeros((N, N), dtype=np.float64)
        self._initialize_counts()

    def _initialize_counts(self) -> None:
        if len(self.interactions) == 0:
            return
        s = self.interactions["src"].map(self.node_to_index)
        d = self.interactions["dst"].map(self.node_to_index)
        r = self.interactions["rating"].to_numpy(dtype=np.float64)
        valid = (~s.isna()) & (~d.isna())
        si = s[valid].to_numpy(dtype=np.int64)
        di = d[valid].to_numpy(dtype=np.int64)
        rv = r[valid.to_numpy()]
        np.add.at(self.pos_counts, (si, di), np.maximum(rv, 0.0))
        np.add.at(self.neg_counts, (si, di), np.maximum(-rv, 0.0))

    def add_interaction(
        self, src, dst, rating: float, timestamp: float, month: int,
    ) -> None:
        """Append an interaction and update p_ij/n_ij with the rating magnitude."""
        if src not in self.node_to_index or dst not in self.node_to_index:
            logger.warning("Skipping interaction: '%s' or '%s' not in network.", src, dst)
            return

        record = {"src": src, "dst": dst, "rating": rating,
                  "timestamp": timestamp, "month": month}
        self.interactions = pd.concat(
            [self.interactions, pd.DataFrame([record])], ignore_index=True,
        )
        i = self.node_to_index[src]
        j = self.node_to_index[dst]
        if rating > 0:
            self.pos_counts[i, j] += float(rating)
        elif rating < 0:
            self.neg_counts[i, j] += float(-rating)

    def resize(self, new_nodes: List, new_node_to_index: Dict) -> None:
        """Grow the feedback matrices to a superset of nodes, preserving values."""
        new_N = len(new_nodes)
        new_pos = np.zeros((new_N, new_N), dtype=np.float64)
        new_neg = np.zeros((new_N, new_N), dtype=np.float64)
        for node, old_i in self.node_to_index.items():
            new_i = new_node_to_index.get(node)
            if new_i is None:
                continue
            for other, old_j in self.node_to_index.items():
                new_j = new_node_to_index.get(other)
                if new_j is None:
                    continue
                new_pos[new_i, new_j] = self.pos_counts[old_i, old_j]
                new_neg[new_i, new_j] = self.neg_counts[old_i, old_j]
        self.pos_counts = new_pos
        self.neg_counts = new_neg
        self.nodes = list(new_nodes)
        self.node_to_index = dict(new_node_to_index)
