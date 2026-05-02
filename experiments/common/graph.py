"""Small synthetic graph generators for official smoke and sweep jobs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np


@dataclass
class GraphSpec:
    N: int
    initial_E: np.ndarray
    quality: np.ndarray
    name: str
    flip_targets: List[int] = field(default_factory=list)


def _row_normalize(A: np.ndarray) -> np.ndarray:
    A = A.astype(np.float64, copy=False)
    np.fill_diagonal(A, 0.0)
    row_sums = A.sum(axis=1, keepdims=True)
    nz = row_sums.squeeze(-1) > 0
    E = np.zeros_like(A, dtype=np.float64)
    E[nz] = A[nz] / row_sums[nz]
    return E


def _quality_and_flips(
    N: int,
    rng: np.random.Generator,
    flip_fraction: float,
) -> tuple[np.ndarray, List[int]]:
    q = rng.beta(2.0, 2.0, size=N)
    flips: List[int] = []
    if flip_fraction > 0:
        cands = np.where(q > 0.5)[0]
        k = int(flip_fraction * len(cands))
        flips = list(rng.choice(cands, size=k, replace=False)) if k > 0 else []
    return q, flips


def er_graph(N: int, p: float, seed: int = 0, flip_fraction: float = 0.0) -> GraphSpec:
    rng = np.random.default_rng(seed)
    A = (rng.random((N, N)) < p).astype(np.float64)
    q, flips = _quality_and_flips(N, rng, flip_fraction)
    return GraphSpec(
        N=N,
        initial_E=_row_normalize(A),
        quality=q,
        name=f"er_N{N}_p{p:g}_flip{flip_fraction:g}",
        flip_targets=flips,
    )


def ba_graph(N: int, m: int, seed: int = 0, flip_fraction: float = 0.0) -> GraphSpec:
    """Barabasi-Albert style preferential-attachment graph.

    Edges are stored as directed weights, but the synthetic topology is generated
    from an undirected PA backbone and then row-normalized for endorsement flow.
    """

    rng = np.random.default_rng(seed)
    A = np.zeros((N, N), dtype=np.float64)
    if N > 1:
        m = max(1, min(int(m), N - 1))
        init = min(max(m + 1, 2), N)
        for i in range(init):
            for j in range(i + 1, init):
                A[i, j] = 1.0
                A[j, i] = 1.0
        for node in range(init, N):
            degrees = A[:node, :node].sum(axis=1)
            if degrees.sum() <= 0:
                probs = np.full(node, 1.0 / node)
            else:
                probs = degrees / degrees.sum()
            targets = rng.choice(node, size=min(m, node), replace=False, p=probs)
            A[node, targets] = 1.0
            A[targets, node] = 1.0
    q, flips = _quality_and_flips(N, rng, flip_fraction)
    return GraphSpec(
        N=N,
        initial_E=_row_normalize(A),
        quality=q,
        name=f"ba_N{N}_m{m:g}_flip{flip_fraction:g}",
        flip_targets=flips,
    )


def sbm_graph(
    N: int,
    groups: int,
    p_in: float,
    p_out: float,
    seed: int = 0,
    flip_fraction: float = 0.0,
) -> GraphSpec:
    rng = np.random.default_rng(seed)
    groups = max(1, min(int(groups), max(N, 1)))
    labels = np.arange(N) % groups
    rng.shuffle(labels)
    same_group = labels[:, None] == labels[None, :]
    probs = np.where(same_group, p_in, p_out)
    A = (rng.random((N, N)) < probs).astype(np.float64)
    q, flips = _quality_and_flips(N, rng, flip_fraction)
    return GraphSpec(
        N=N,
        initial_E=_row_normalize(A),
        quality=q,
        name=f"sbm_N{N}_g{groups}_pin{p_in:g}_pout{p_out:g}_flip{flip_fraction:g}",
        flip_targets=flips,
    )


def ws_graph(
    N: int,
    k: int,
    beta: float,
    seed: int = 0,
    flip_fraction: float = 0.0,
) -> GraphSpec:
    """Watts-Strogatz small-world graph with a symmetric ring backbone."""

    rng = np.random.default_rng(seed)
    A = np.zeros((N, N), dtype=np.float64)
    if N > 1:
        k = max(2, min(int(k), N - 1))
        if k % 2 == 1:
            k -= 1
        k = max(2, k)
        half = k // 2
        for i in range(N):
            for d in range(1, half + 1):
                j = (i + d) % N
                A[i, j] = 1.0
                A[j, i] = 1.0
        for i in range(N):
            for d in range(1, half + 1):
                j = (i + d) % N
                if A[i, j] <= 0 or rng.random() >= beta:
                    continue
                candidates = np.where((np.arange(N) != i) & (A[i] <= 0))[0]
                if len(candidates) == 0:
                    continue
                new_j = int(rng.choice(candidates))
                A[i, j] = 0.0
                A[j, i] = 0.0
                A[i, new_j] = 1.0
                A[new_j, i] = 1.0
    q, flips = _quality_and_flips(N, rng, flip_fraction)
    return GraphSpec(
        N=N,
        initial_E=_row_normalize(A),
        quality=q,
        name=f"ws_N{N}_k{k:g}_b{beta:g}_flip{flip_fraction:g}",
        flip_targets=flips,
    )
