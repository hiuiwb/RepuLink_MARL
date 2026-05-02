"""Shared PPO policy for official.

The action space has three heads:

* endorsement mask: Bernoulli over every possible target;
* service behaviour: good/bad service;
* rating behaviour: truthful/dishonest reporting.

Individual games enable only the relevant scalar heads; endorsement is always
enabled.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 8


class FullActorCritic(nn.Module):
    def __init__(self, N: int, hidden: int = 128, architecture: str = "shared"):
        super().__init__()
        self.N = int(N)
        self.architecture = str(architecture)
        if self.architecture not in ("shared", "separate_actor"):
            raise ValueError(f"unknown policy architecture {architecture!r}")

        def make_trunk() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(OBS_DIM, hidden), nn.Tanh(),
                nn.Linear(hidden, hidden // 2), nn.Tanh(),
            )

        if self.architecture == "shared":
            self.trunk = make_trunk()
        else:
            self.trunk_endorse = make_trunk()
            self.trunk_service = make_trunk()
            self.trunk_rating = make_trunk()
            self.trunk_value = make_trunk()

        self.head_endorse = nn.Linear(hidden // 2, self.N)
        self.head_service = nn.Linear(hidden // 2, 1)
        self.head_rating = nn.Linear(hidden // 2, 1)
        self.head_value = nn.Linear(hidden // 2, 1)

    def _features(self, obs: torch.Tensor):
        if self.architecture == "shared":
            h = self.trunk(obs)
            return h, h, h, h
        return (
            self.trunk_endorse(obs),
            self.trunk_service(obs),
            self.trunk_rating(obs),
            self.trunk_value(obs),
        )

    def forward(self, obs: torch.Tensor):
        h_endorse, h_service, h_rating, h_value = self._features(obs)
        endorse_logits = self.head_endorse(h_endorse)
        service_logit = self.head_service(h_service).squeeze(-1)
        rating_logit = self.head_rating(h_rating).squeeze(-1)
        value = self.head_value(h_value).squeeze(-1)
        return endorse_logits, service_logit, rating_logit, value

    @torch.no_grad()
    def act(
        self,
        obs: torch.Tensor,
        agent_idx: torch.Tensor,
        use_service: bool,
        use_rating: bool,
    ):
        endorse_logits, service_logit, rating_logit, value = self.forward(obs)
        mask = F.one_hot(agent_idx, num_classes=self.N).bool()
        endorse_logits = endorse_logits.masked_fill(mask, -1e9)
        endorse_dist = torch.distributions.Bernoulli(logits=endorse_logits)
        endorse_action = endorse_dist.sample()
        logp = endorse_dist.log_prob(endorse_action).sum(dim=-1)
        entropy = endorse_dist.entropy().masked_fill(mask, 0.0).sum(dim=-1)

        service_action = torch.ones(obs.shape[0], device=obs.device)
        if use_service:
            service_dist = torch.distributions.Bernoulli(logits=service_logit)
            service_action = service_dist.sample()
            logp = logp + service_dist.log_prob(service_action)
            entropy = entropy + service_dist.entropy()

        rating_action = torch.ones(obs.shape[0], device=obs.device)
        if use_rating:
            rating_dist = torch.distributions.Bernoulli(logits=rating_logit)
            rating_action = rating_dist.sample()
            logp = logp + rating_dist.log_prob(rating_action)
            entropy = entropy + rating_dist.entropy()

        endorse_logp = endorse_dist.log_prob(endorse_action).sum(dim=-1)
        service_logp = torch.zeros(obs.shape[0], device=obs.device)
        rating_logp = torch.zeros(obs.shape[0], device=obs.device)
        if use_service:
            service_logp = service_dist.log_prob(service_action)
        if use_rating:
            rating_logp = rating_dist.log_prob(rating_action)

        return (
            endorse_action,
            service_action,
            rating_action,
            logp,
            value,
            entropy,
            endorse_logp,
            service_logp,
            rating_logp,
        )

    def evaluate(
        self,
        obs: torch.Tensor,
        agent_idx: torch.Tensor,
        endorse_action: torch.Tensor,
        service_action: torch.Tensor,
        rating_action: torch.Tensor,
        use_service: bool,
        use_rating: bool,
    ):
        endorse_logits, service_logit, rating_logit, value = self.forward(obs)
        mask = F.one_hot(agent_idx, num_classes=self.N).bool()
        endorse_logits = endorse_logits.masked_fill(mask, -1e9)
        endorse_dist = torch.distributions.Bernoulli(logits=endorse_logits)
        logp = endorse_dist.log_prob(endorse_action).sum(dim=-1)
        entropy = endorse_dist.entropy().masked_fill(mask, 0.0).sum(dim=-1)

        if use_service:
            service_dist = torch.distributions.Bernoulli(logits=service_logit)
            logp = logp + service_dist.log_prob(service_action)
            entropy = entropy + service_dist.entropy()

        if use_rating:
            rating_dist = torch.distributions.Bernoulli(logits=rating_logit)
            logp = logp + rating_dist.log_prob(rating_action)
            entropy = entropy + rating_dist.entropy()

        return logp, value, entropy

    def evaluate_components(
        self,
        obs: torch.Tensor,
        agent_idx: torch.Tensor,
        endorse_action: torch.Tensor,
        service_action: torch.Tensor,
        rating_action: torch.Tensor,
        use_service: bool,
        use_rating: bool,
    ):
        endorse_logits, service_logit, rating_logit, value = self.forward(obs)
        mask = F.one_hot(agent_idx, num_classes=self.N).bool()
        endorse_logits = endorse_logits.masked_fill(mask, -1e9)
        endorse_dist = torch.distributions.Bernoulli(logits=endorse_logits)
        endorse_logp = endorse_dist.log_prob(endorse_action).sum(dim=-1)
        endorse_entropy = endorse_dist.entropy().masked_fill(mask, 0.0).sum(dim=-1)

        service_logp = torch.zeros(obs.shape[0], device=obs.device)
        service_entropy = torch.zeros(obs.shape[0], device=obs.device)
        if use_service:
            service_dist = torch.distributions.Bernoulli(logits=service_logit)
            service_logp = service_dist.log_prob(service_action)
            service_entropy = service_dist.entropy()

        rating_logp = torch.zeros(obs.shape[0], device=obs.device)
        rating_entropy = torch.zeros(obs.shape[0], device=obs.device)
        if use_rating:
            rating_dist = torch.distributions.Bernoulli(logits=rating_logit)
            rating_logp = rating_dist.log_prob(rating_action)
            rating_entropy = rating_dist.entropy()

        logp = endorse_logp + service_logp + rating_logp
        entropy = endorse_entropy + service_entropy + rating_entropy
        return {
            "logp": logp,
            "value": value,
            "entropy": entropy,
            "endorse_logp": endorse_logp,
            "service_logp": service_logp,
            "rating_logp": rating_logp,
            "endorse_entropy": endorse_entropy,
            "service_entropy": service_entropy,
            "rating_entropy": rating_entropy,
        }

    @torch.no_grad()
    def policy_kl_against(
        self,
        ref: "FullActorCritic",
        obs: torch.Tensor,
        agent_idx: torch.Tensor,
        use_service: bool,
        use_rating: bool,
    ) -> torch.Tensor:
        l1, s1, r1, _ = self.forward(obs)
        l2, s2, r2, _ = ref.forward(obs)
        mask = F.one_hot(agent_idx, num_classes=self.N).bool()
        l1 = l1.masked_fill(mask, -1e9)
        l2 = l2.masked_fill(mask, -1e9)
        eps = 1e-8
        p1 = torch.sigmoid(l1)
        p2 = torch.sigmoid(l2)
        kl = (
            p1 * (torch.log(p1 + eps) - torch.log(p2 + eps))
            + (1 - p1) * (torch.log(1 - p1 + eps) - torch.log(1 - p2 + eps))
        )
        kl = kl.masked_fill(mask, 0.0).sum(dim=-1)

        if use_service:
            kl = kl + _bernoulli_kl(torch.sigmoid(s1), torch.sigmoid(s2), eps)
        if use_rating:
            kl = kl + _bernoulli_kl(torch.sigmoid(r1), torch.sigmoid(r2), eps)
        return kl.mean()


def _bernoulli_kl(p: torch.Tensor, q: torch.Tensor, eps: float) -> torch.Tensor:
    return (
        p * (torch.log(p + eps) - torch.log(q + eps))
        + (1 - p) * (torch.log(1 - p + eps) - torch.log(1 - q + eps))
    )


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    epochs: int = 4
    minibatches: int = 4
    entropy_start: float = 0.01
    entropy_end: float = 0.001
    value_coef: float = 0.5
    max_grad_norm: float = 0.5

    def entropy_coef(self, frac: float) -> float:
        frac = max(0.0, min(1.0, frac))
        return float(self.entropy_start + (self.entropy_end - self.entropy_start) * frac)


def compute_gae(rewards, values, dones, last_values, gamma: float, lam: float):
    T, N = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(N, device=rewards.device)
    for t in reversed(range(T)):
        next_value = last_values if t == T - 1 else values[t + 1]
        next_nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * next_nonterminal - values[t]
        last_gae = delta + gamma * lam * next_nonterminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values
