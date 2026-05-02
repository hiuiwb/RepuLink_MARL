"""Node bookkeeping with active/inactive status and per-node histories
(paper Sec. Node Arrival and Departure)."""

import logging
from typing import Dict, List

logger = logging.getLogger(__name__)


class Node:
    def __init__(self, node_id):
        self.id = node_id
        self.active = True
        self.interaction_history: List[dict] = []
        self.endorsement_history: List[dict] = []
        self.reputation_history: List[float] = []

    def mark_inactive(self) -> None:
        self.active = False

    def mark_active(self) -> None:
        self.active = True

    def add_interaction(self, interaction: dict) -> None:
        self.interaction_history.append(interaction)

    def add_endorsement_change(self, endorsement_change: dict) -> None:
        self.endorsement_history.append(endorsement_change)

    def add_reputation_snapshot(self, reputation_value: float) -> None:
        self.reputation_history.append(float(reputation_value))

    def __repr__(self):
        return (f"Node(id={self.id}, active={self.active}, "
                f"interactions={len(self.interaction_history)}, "
                f"endorsements={len(self.endorsement_history)}, "
                f"reputation_history={self.reputation_history})")


class NodeManager:
    def __init__(self):
        self.nodes: Dict = {}

    def load_nodes(self, node_list) -> None:
        for node_id in node_list:
            if node_id not in self.nodes:
                self.nodes[node_id] = Node(node_id)
            else:
                self.nodes[node_id].mark_active()

    def add_node(self, node_id) -> None:
        """Add a new node (or reactivate an existing one)."""
        if node_id in self.nodes:
            node = self.nodes[node_id]
            if not node.active:
                node.mark_active()
                logger.debug("Reactivated node %s.", node_id)
        else:
            self.nodes[node_id] = Node(node_id)
            logger.debug("Added new node %s.", node_id)

    def remove_node(self, node_id) -> None:
        """Mark a node as inactive (preserves history; paper Sec. Node Arrival and Departure)."""
        if node_id in self.nodes:
            self.nodes[node_id].mark_inactive()
            logger.debug("Node %s marked inactive.", node_id)
        else:
            logger.warning("remove_node: node %s not found.", node_id)

    def active_nodes(self) -> List:
        return [nid for nid, n in self.nodes.items() if n.active]

    def inactive_nodes(self) -> List:
        return [nid for nid, n in self.nodes.items() if not n.active]

    def count_nodes(self) -> int:
        return len(self.nodes)

    def count_active_nodes(self) -> int:
        return sum(1 for n in self.nodes.values() if n.active)

    def count_inactive_nodes(self) -> int:
        return sum(1 for n in self.nodes.values() if not n.active)
