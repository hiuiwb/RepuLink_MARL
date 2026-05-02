"""Torch-native mirror of the `core/` numpy pipeline used by stage-2/3 MARL.

Why a separate module:
  * `core/` (numpy/scipy) is the canonical, paper-aligned implementation.
    It is the one the goldens in `tests/test_paper_example.py` pin.
  * Stage-2 and Stage-3 MARL need to keep the entire env state on GPU to
    avoid per-step CPU<->GPU sync. This module provides functional,
    torch-native counterparts of the same algorithms.

Numerical equivalence with `core/` is tested in
`tests/test_torch_pipeline.py` (atol = 1e-5 with float64 / atol = 1e-3 with
float32 because GPU power-iter convergence is non-deterministic).

Naming convention matches the paper:
  T = row-normalized trustworthiness (paper symbol T)
  E = row-normalized endorsement (paper symbol E)
"""

from __future__ import annotations

from typing import Optional

import torch

# Defaults match core/config.py.
EPSILON = 1e-6
TAU_PRIOR = 1.0
BETA = 0.1
LAMBDA = 0.3
GAMMA = 0.5
MAX_ITER = 1000
CONVERGENCE_THRESHOLD = 1e-5


# ============================================================
# Trustworthiness
# ============================================================
def trust_local(pos: torch.Tensor, neg: torch.Tensor, eps: float = EPSILON) -> torch.Tensor:
    """Row-normalized trustworthiness T (paper Eq. eq:normalized_trustworthiness)."""
    raw = (pos - neg) / (pos + neg + eps)
    raw = torch.clamp(raw, min=0.0)
    row_sums = raw.sum(dim=1, keepdim=True)
    nz = (row_sums.squeeze(-1) > 0).unsqueeze(-1)
    safe = torch.where(nz, row_sums + eps, torch.ones_like(row_sums))
    out = torch.where(nz, raw / safe, torch.zeros_like(raw))
    return out


# ============================================================
# Adaptive alpha (paper Eq. eq:adaptive-alpha)
# ============================================================
def compute_adaptive_alpha(
    R: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    E: torch.Tensor,
    tau: float = TAU_PRIOR,
    eps: float = EPSILON,
) -> torch.Tensor:
    """Per-node Bayesian mixing coefficient alpha_j."""
    P = R @ pos
    N_vec = R @ neg
    M = R @ E

    a_T = P + tau
    b_T = N_vec + tau
    sum_T = a_T + b_T
    sigma_T_sq = (a_T * b_T) / (sum_T * sum_T * (sum_T + 1.0))

    sigma_max_sq = 1.0 / (4.0 * (2.0 * tau + 1.0))
    sigma_E_sq = sigma_max_sq / (1.0 + M)

    alpha = sigma_E_sq / (sigma_T_sq + sigma_E_sq + eps)
    return torch.clamp(alpha, 0.0, 1.0)


# ============================================================
# Endorsement signal-driven update
# ============================================================
def update_endorsements_with_signals(
    E: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    eps: float = EPSILON,
) -> torch.Tensor:
    """E'_{ij} = E_{ij} * g(N_j) * r(P_j), then row-renormalize."""
    scale = g * r
    out = E * scale.unsqueeze(0)
    row_sums = out.sum(dim=1, keepdim=True)
    nz = (row_sums.squeeze(-1) > 0).unsqueeze(-1)
    safe = torch.where(nz, row_sums, torch.ones_like(row_sums))
    out = torch.where(nz, out / safe, torch.zeros_like(out))
    return out


# ============================================================
# Forward propagation (paper Eq. eq:reputation)
# ============================================================
def forward_propagate(
    T: torch.Tensor,
    E: torch.Tensor,
    pos: torch.Tensor,
    neg: torch.Tensor,
    R0: Optional[torch.Tensor] = None,
    tau: float = TAU_PRIOR,
    max_iter: int = MAX_ITER,
    tol: float = CONVERGENCE_THRESHOLD,
    eps: float = EPSILON,
    refine_iters: int = 50,
) -> torch.Tensor:
    """Adaptive power iteration with post-convergence linear refinement."""
    N = T.shape[0]
    device = T.device
    dtype = T.dtype
    if R0 is None:
        R = torch.full((N,), 1.0 / N, device=device, dtype=dtype)
    else:
        R = R0.to(device=device, dtype=dtype).clone()
        R = R / (R.sum() + eps)

    Tt = T.T.contiguous()
    Et = E.T.contiguous()

    alpha = compute_adaptive_alpha(R, pos, neg, E, tau=tau, eps=eps)
    for _ in range(max_iter):
        alpha = compute_adaptive_alpha(R, pos, neg, E, tau=tau, eps=eps)
        R_new = alpha * (Tt @ R) + (1.0 - alpha) * (Et @ R)
        R_new = R_new / (R_new.sum() + eps)
        if torch.linalg.norm(R_new - R, ord=1) < tol:
            R = R_new
            break
        R = R_new

    for _ in range(int(refine_iters)):
        R_new = alpha * (Tt @ R) + (1.0 - alpha) * (Et @ R)
        R_new = R_new / (R_new.sum() + eps)
        if torch.linalg.norm(R_new - R, ord=1) < tol:
            R = R_new
            break
        R = R_new
    return R


# ============================================================
# BEPP penalty (paper Eq. eq:endorser penalty)
# ============================================================
def bepp_penalty(
    E: torch.Tensor,
    neg_vec: torch.Tensor,
    gamma: float = GAMMA,
    beta: float = BETA,
    max_iter: int = MAX_ITER,
    tol: float = CONVERGENCE_THRESHOLD,
) -> torch.Tensor:
    """pi = sum_{k=1..K} gamma^k E^k (1 - g(N))."""
    if not (0.0 < gamma < 1.0):
        raise ValueError(f"gamma must be in (0, 1); got {gamma}")
    g_N = torch.exp(-beta * neg_vec)
    signal = 1.0 - g_N
    if torch.linalg.norm(signal, ord=1) < tol:
        return torch.zeros_like(signal)
    pi = torch.zeros_like(signal)
    Ek_s = signal.clone()
    for k in range(1, max_iter + 1):
        Ek_s = E @ Ek_s
        term_k = (gamma ** k) * Ek_s
        pi = pi + term_k
        if torch.sum(torch.abs(term_k)) < tol:
            break
    return pi


# ============================================================
# BERP reward (paper Eq. eq:endorser rewards)
# ============================================================
def berp_reward(
    E: torch.Tensor,
    pos_vec: torch.Tensor,
    gamma: float = GAMMA,
    lambda_param: float = LAMBDA,
    max_iter: int = MAX_ITER,
    tol: float = CONVERGENCE_THRESHOLD,
) -> torch.Tensor:
    """rho = sum_{k=1..K} gamma^k E^k (r(P) - 1)."""
    if not (0.0 < gamma < 1.0):
        raise ValueError(f"gamma must be in (0, 1); got {gamma}")
    rP = 2.0 - torch.exp(-lambda_param * pos_vec)
    signal = rP - 1.0
    if torch.linalg.norm(signal, ord=1) < tol:
        return torch.zeros_like(signal)
    rho = torch.zeros_like(signal)
    Ek_s = signal.clone()
    for k in range(1, max_iter + 1):
        Ek_s = E @ Ek_s
        term_k = (gamma ** k) * Ek_s
        rho = rho + term_k
        if torch.sum(torch.abs(term_k)) < tol:
            break
    return rho


# ============================================================
# Backward + simplex projection (paper Algo 1 lines 10-11)
# ============================================================
def backward_propagate(
    R_hat: torch.Tensor,
    pi: torch.Tensor,
    rho: torch.Tensor,
    eps: float = EPSILON,
) -> torch.Tensor:
    adjusted = R_hat - pi + rho
    adjusted = torch.clamp(adjusted, min=0.0)
    return adjusted / (adjusted.sum() + eps)


def simplex_project(R: torch.Tensor, eps: float = EPSILON) -> torch.Tensor:
    """L1 simplex projection used after every reputation update."""
    clipped = torch.clamp(R, min=0.0)
    return clipped / (clipped.sum() + eps)
