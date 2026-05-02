"""Four semantic variants of the RepuLink MARL environment.

The legacy Stage-2 environment overloaded ``behave`` as malicious reporting:
agent i choosing 0 gave negative reports to its endorsees. This module makes
the semantics explicit by separating service behaviour, reporting behaviour,
and endorsement behaviour.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch

from core.torch_pipeline import (
    bepp_penalty,
    berp_reward,
    compute_adaptive_alpha,
    forward_propagate,
    trust_local,
    update_endorsements_with_signals,
)
from experiments.common.graph import GraphSpec

GameName = Literal[
    "endorsement_game",
    "reporting_game",
    "service_game",
    "reporting_accountability_game",
    "full_game",
]
MechanismName = Literal["forward", "bepp", "berp", "full"]
ReportReliabilityMode = Literal["none", "downweight", "downweight_penalty"]
BerpPositiveSource = Literal["reported", "audited_positive", "high_q"]
BerpStateMode = Literal["full", "rho_only", "e_update_only"]


@dataclass
class FullGameConfig:
    game: GameName
    mechanism: MechanismName = "full"
    gamma_pen: float = 0.10
    gamma_rew: float = 0.1
    beta: float = 0.1
    lambda_: float = 0.3
    horizon: int = 50
    edge_cost: float = 0.005
    reward_scale: float = 10.0
    penalty_budget: Optional[float] = 0.20
    max_loss_fraction: Optional[float] = None
    mu_pen0: float = 0.0
    mu_rew0: float = 0.0
    rater_penalty: float = 0.0
    report_reliability_mode: ReportReliabilityMode = "none"
    audit_rate: float = 1.0
    audit_eta: float = 3.0
    min_report_reliability: float = 0.05
    good_service_payoff: float = 0.0
    bad_service_payoff: float = 0.0
    berp_positive_source: BerpPositiveSource = "reported"
    berp_state_mode: BerpStateMode = "full"
    berp_q_threshold: float = 0.8
    device: str = "cpu"


@dataclass
class StepInfo:
    R: torch.Tensor
    pi_chain_raw: torch.Tensor
    pi_self_raw: torch.Tensor
    pi_chain: torch.Tensor
    pi_rater: torch.Tensor
    rho: torch.Tensor
    rho_self: torch.Tensor
    alpha: torch.Tensor
    total_endorse_count: int
    honest_endorse_count: int
    good_service_count: int
    bad_service_count: int
    truthful_rating_count: int
    dishonest_rating_count: int
    malicious_reporting_count: int
    positive_report_count: int
    negative_report_count: int
    penalty_mass_raw: float
    penalty_mass_used: float
    penalty_budget_used: float
    penalty_clip_rate: float
    report_reliability: torch.Tensor
    audit_total_count: int
    audit_mismatch_count: int
    audit_mismatch_rate: float
    mean_report_reliability: float
    mean_report_reliability_good_quality: float
    mean_report_reliability_bad_quality: float
    mean_report_reliability_truthful_action: float
    mean_report_reliability_dishonest_action: float
    mean_pi_rater_truthful_action: float
    mean_pi_rater_dishonest_action: float
    mean_pi_chain_good_quality: float
    mean_pi_chain_bad_quality: float
    mean_rho_good_quality: float
    mean_rho_bad_quality: float
    mean_neg_channel: float
    max_neg_channel: float
    mean_pos_channel: float
    max_pos_channel: float
    mean_pos_berp_channel: float
    max_pos_berp_channel: float
    trust_min: float
    trust_max: float
    trust_row_sum_abs_error: float
    endorsement_density: float
    endorsement_churn_rate: float
    reputation_entropy: float
    reputation_gini: float
    service_payoff: torch.Tensor
    reward_total: torch.Tensor
    reward_endorse: torch.Tensor
    reward_service: torch.Tensor
    reward_rating: torch.Tensor


class RepuLinkFullEnv:
    """Tensor-batched semantic environment for one of the four game variants."""

    def __init__(self, spec: GraphSpec, config: FullGameConfig):
        self.spec = spec
        self.cfg = config
        self.device = torch.device(config.device)
        self.dtype = torch.float32
        self.N = int(spec.N)
        self.use_bepp = config.mechanism in ("bepp", "full")
        self.use_berp = config.mechanism in ("berp", "full")
        self.q_initial = torch.as_tensor(spec.quality, device=self.device, dtype=self.dtype)
        self.E_initial = torch.as_tensor(spec.initial_E, device=self.device, dtype=self.dtype)
        self.reset()

    def reset(self) -> torch.Tensor:
        self.t = 0
        self.q = self.q_initial.clone()
        self.E = self.E_initial.clone()
        self.pos = torch.zeros((self.N, self.N), device=self.device, dtype=self.dtype)
        self.neg = torch.zeros((self.N, self.N), device=self.device, dtype=self.dtype)
        self.R = torch.full((self.N,), 1.0 / self.N, device=self.device, dtype=self.dtype)
        self.last_R = self.R.clone()
        self.last_pi = torch.zeros(self.N, device=self.device, dtype=self.dtype)
        self.last_rho = torch.zeros(self.N, device=self.device, dtype=self.dtype)
        self.last_alpha = torch.full((self.N,), 0.5, device=self.device, dtype=self.dtype)
        self.audit_total = torch.zeros(self.N, device=self.device, dtype=self.dtype)
        self.audit_mismatch = torch.zeros(self.N, device=self.device, dtype=self.dtype)
        self.audit_pos_confirmed = torch.zeros((self.N, self.N), device=self.device, dtype=self.dtype)
        self.report_reliability = torch.ones(self.N, device=self.device, dtype=self.dtype)
        return self.observations()

    def observations(self) -> torch.Tensor:
        nbr_R = self.E @ self.R
        denom = self.pos.sum(dim=0) + self.neg.sum(dim=0) + 1e-6
        target_neg_ratio = self.neg.sum(dim=0) / denom
        out_degree = (self.E > 0).to(self.dtype).sum(dim=1) / max(self.N - 1, 1)
        time_feat = torch.full((self.N,), self.t / max(self.cfg.horizon, 1),
                               device=self.device, dtype=self.dtype)
        return torch.stack(
            [
                self.R,
                self.last_pi,
                self.last_rho,
                nbr_R,
                target_neg_ratio,
                out_degree,
                self.last_alpha,
                time_feat,
            ],
            dim=1,
        )

    def step(
        self,
        endorse_mat: torch.Tensor,
        service_behavior: Optional[torch.Tensor] = None,
        rating_behavior: Optional[torch.Tensor] = None,
    ):
        """Advance one round.

        Args:
            endorse_mat: (N, N) binary endorsement/action matrix.
            service_behavior: (N,) binary vector; 1 = good service.
            rating_behavior: (N,) binary vector; 1 = truthful reporting.
        """
        N = self.N
        endorse_mat = endorse_mat.to(device=self.device, dtype=self.dtype)
        diag_zero = 1.0 - torch.eye(N, device=self.device, dtype=self.dtype)
        mask_mat = endorse_mat * diag_zero
        active = mask_mat > 0
        row_sums = mask_mat.sum(dim=1, keepdim=True)
        nz = (row_sums.squeeze(-1) > 0).unsqueeze(-1)
        new_E = torch.where(
            nz,
            mask_mat / torch.where(nz, row_sums, torch.ones_like(row_sums)),
            torch.zeros_like(mask_mat),
        )

        if service_behavior is None:
            service_behavior = (self.q > 0.5).to(torch.long)
        else:
            service_behavior = service_behavior.to(device=self.device, dtype=torch.long)
        if rating_behavior is None:
            rating_behavior = torch.ones(N, device=self.device, dtype=torch.long)
        else:
            rating_behavior = rating_behavior.to(device=self.device, dtype=torch.long)

        true_good_by_target = (service_behavior == 1).unsqueeze(0).expand(N, N)
        truthful_by_rater = (rating_behavior == 1).unsqueeze(1).expand(N, N)

        if self.cfg.game == "reporting_game":
            # Legacy semantics: dishonest reporters badmouth every active target.
            latent_good = (self.q > 0.5).unsqueeze(0).expand(N, N)
            positive_report = active & truthful_by_rater & latent_good
            negative_report = active & ((~truthful_by_rater) | (~latent_good))
            honest_target = latent_good
            bad_service_count = 0
            malicious_reporting_count = int((rating_behavior == 0).sum().item())
        elif self.cfg.game in ("service_game", "endorsement_game"):
            # Reports are truthful; the endorsee's service action determines outcome.
            positive_report = active & true_good_by_target
            negative_report = active & (~true_good_by_target)
            honest_target = true_good_by_target
            bad_service_count = int((service_behavior == 0).sum().item())
            malicious_reporting_count = 0
        elif self.cfg.game in ("reporting_accountability_game", "full_game"):
            # Dishonest reporters flip the true outcome. In full_game, the true
            # outcome is endogenous service behaviour; in reporting_accountability
            # it defaults to latent q unless service_behavior is supplied.
            if self.cfg.game == "reporting_accountability_game" and service_behavior is None:
                true_good_by_target = (self.q > 0.5).unsqueeze(0).expand(N, N)
            positive_report = active & (
                (truthful_by_rater & true_good_by_target)
                | ((~truthful_by_rater) & (~true_good_by_target))
            )
            negative_report = active & (
                (truthful_by_rater & (~true_good_by_target))
                | ((~truthful_by_rater) & true_good_by_target)
            )
            honest_target = true_good_by_target
            bad_service_count = int((service_behavior == 0).sum().item()) \
                if self.cfg.game == "full_game" else 0
            malicious_reporting_count = int((rating_behavior == 0).sum().item())
        else:
            raise ValueError(f"unknown game {self.cfg.game!r}")

        self.pos = self.pos + positive_report.to(self.dtype)
        self.neg = self.neg + negative_report.to(self.dtype)
        audit_total_count, audit_mismatch_count, audit_mismatch_rate, audited = self._audit_reports(
            active, positive_report, true_good_by_target,
        )
        self.audit_pos_confirmed = self.audit_pos_confirmed + (
            audited & positive_report & true_good_by_target
        ).to(self.dtype)

        report_weight = self._report_weight()
        pos_effective = self.pos * report_weight.unsqueeze(1)
        neg_effective = self.neg * report_weight.unsqueeze(1)

        T = self._reliability_adjusted_trustworthiness(report_weight)
        prev_endorse_active = self.E > 0
        # The endorsement actions chosen for this slot are the accountability
        # basis for BEPP/BERP. Signal-based endorsement shrinking/amplification
        # is applied only after backward penalties/rewards have been defined.
        E_for_backward = new_E
        E_for_forward = new_E
        pos_vec = self.R @ pos_effective
        neg_vec = self.R @ neg_effective
        pos_vec_berp = self._berp_positive_vector(report_weight)
        g_vec = torch.ones_like(pos_vec)
        r_vec = torch.ones_like(pos_vec)
        if self.use_bepp or self.use_berp:
            if self.use_bepp:
                g_vec = torch.exp(-self.cfg.beta * neg_vec)
            if self.use_berp:
                r_vec = 2.0 - torch.exp(-self.cfg.lambda_ * pos_vec_berp)
            if new_E.sum() > 0:
                r_for_update = r_vec
                if self.use_berp and self.cfg.berp_state_mode == "rho_only":
                    r_for_update = torch.ones_like(r_vec)
                E_for_forward = update_endorsements_with_signals(new_E, g_vec, r_for_update)

        R_hat = forward_propagate(T, E_for_forward, pos_effective, neg_effective, R0=self.R)
        alpha = compute_adaptive_alpha(R_hat, pos_effective, neg_effective, E_for_forward)
        pi_raw = torch.zeros(N, device=self.device, dtype=self.dtype)
        pi_self_raw = torch.zeros(N, device=self.device, dtype=self.dtype)
        rho = torch.zeros(N, device=self.device, dtype=self.dtype)
        rho_self = torch.zeros(N, device=self.device, dtype=self.dtype)
        if self.use_bepp and E_for_backward.sum() > 0:
            pi_raw = bepp_penalty(
                E_for_backward, neg_vec, gamma=self.cfg.gamma_pen, beta=self.cfg.beta,
            )
        if self.use_bepp and self.cfg.mu_pen0 > 0.0:
            pi_self_raw = float(self.cfg.mu_pen0) * (1.0 - g_vec)
            pi_raw = pi_raw + pi_self_raw
        if self.use_berp and self.cfg.berp_state_mode != "e_update_only" and E_for_backward.sum() > 0:
            rho = berp_reward(
                E_for_backward, pos_vec_berp, gamma=self.cfg.gamma_rew,
                lambda_param=self.cfg.lambda_,
            )
        if self.use_berp and self.cfg.mu_rew0 > 0.0:
            rho_self = float(self.cfg.mu_rew0) * (r_vec - 1.0)
            rho = rho + rho_self

        pi_chain, budget_used, clip_rate = self._budget_penalty(pi_raw, R_hat)
        pi_rater = self._rater_penalty()
        adjusted = torch.clamp(R_hat - pi_chain - pi_rater + rho, min=0.0)
        R_new = adjusted / (adjusted.sum() + 1e-6)
        offdiag_mask = ~torch.eye(N, device=self.device, dtype=torch.bool)
        new_endorse_active = E_for_forward > 0
        endorsement_density = float(new_endorse_active[offdiag_mask].to(self.dtype).mean().item())
        endorsement_churn_rate = float(
            (prev_endorse_active[offdiag_mask] != new_endorse_active[offdiag_mask]).to(self.dtype).mean().item()
        )

        self.E = E_for_forward
        self.last_R = self.R.clone()
        self.R = R_new
        self.last_pi = pi_chain + pi_rater
        self.last_rho = rho
        self.last_alpha = alpha
        self.t += 1

        service_payoff = (
            float(self.cfg.good_service_payoff) * (service_behavior == 1).to(self.dtype)
            + float(self.cfg.bad_service_payoff) * (service_behavior == 0).to(self.dtype)
        )
        adjusted_service = torch.clamp(R_hat - pi_chain, min=0.0)
        adjusted_rating = torch.clamp(R_hat - pi_chain - pi_rater, min=0.0)
        R_service = adjusted_service / (adjusted_service.sum() + 1e-6)
        R_rating = adjusted_rating / (adjusted_rating.sum() + 1e-6)
        reputation_total = (self.R - self.last_R) * self.cfg.reward_scale
        reputation_service = (R_service - self.last_R) * self.cfg.reward_scale
        reputation_rating = (R_rating - self.last_R) * self.cfg.reward_scale
        edge_cost = self.cfg.edge_cost * mask_mat.sum(dim=1) / max(N - 1, 1)
        reward = reputation_total + service_payoff - edge_cost
        reward = torch.clamp(reward, -1.0, 1.0)
        reward_endorse = torch.clamp(reputation_total - edge_cost, -1.0, 1.0)
        reward_service = torch.clamp(reputation_service + service_payoff, -1.0, 1.0)
        reward_rating = torch.clamp(reputation_rating, -1.0, 1.0)
        done = self.t >= self.cfg.horizon
        done_vec = torch.full((N,), float(done), device=self.device, dtype=self.dtype)
        quality_good = self.q_initial > 0.5
        quality_bad = ~quality_good
        truthful_action = rating_behavior == 1
        dishonest_action = rating_behavior == 0
        info = StepInfo(
            R=self.R.clone(),
            pi_chain_raw=pi_raw.clone(),
            pi_self_raw=pi_self_raw.clone(),
            pi_chain=pi_chain.clone(),
            pi_rater=pi_rater.clone(),
            rho=rho.clone(),
            rho_self=rho_self.clone(),
            alpha=alpha.clone(),
            total_endorse_count=int(active.sum().item()),
            honest_endorse_count=int((active & honest_target).sum().item()),
            good_service_count=int((service_behavior == 1).sum().item()),
            bad_service_count=bad_service_count,
            truthful_rating_count=int((rating_behavior == 1).sum().item()),
            dishonest_rating_count=int((rating_behavior == 0).sum().item()),
            malicious_reporting_count=malicious_reporting_count,
            positive_report_count=int(positive_report.sum().item()),
            negative_report_count=int(negative_report.sum().item()),
            penalty_mass_raw=float(pi_raw.sum().item()),
            penalty_mass_used=float(pi_chain.sum().item()),
            penalty_budget_used=budget_used,
            penalty_clip_rate=clip_rate,
            report_reliability=self.report_reliability.clone(),
            audit_total_count=audit_total_count,
            audit_mismatch_count=audit_mismatch_count,
            audit_mismatch_rate=audit_mismatch_rate,
            mean_report_reliability=float(self.report_reliability.mean().item()),
            mean_report_reliability_good_quality=self._masked_mean(self.report_reliability, quality_good),
            mean_report_reliability_bad_quality=self._masked_mean(self.report_reliability, quality_bad),
            mean_report_reliability_truthful_action=self._masked_mean(self.report_reliability, truthful_action),
            mean_report_reliability_dishonest_action=self._masked_mean(self.report_reliability, dishonest_action),
            mean_pi_rater_truthful_action=self._masked_mean(pi_rater, truthful_action),
            mean_pi_rater_dishonest_action=self._masked_mean(pi_rater, dishonest_action),
            mean_pi_chain_good_quality=self._masked_mean(pi_chain, quality_good),
            mean_pi_chain_bad_quality=self._masked_mean(pi_chain, quality_bad),
            mean_rho_good_quality=self._masked_mean(rho, quality_good),
            mean_rho_bad_quality=self._masked_mean(rho, quality_bad),
            mean_neg_channel=float(neg_vec.mean().item()),
            max_neg_channel=float(neg_vec.max().item()) if neg_vec.numel() else 0.0,
            mean_pos_channel=float(pos_vec.mean().item()),
            max_pos_channel=float(pos_vec.max().item()) if pos_vec.numel() else 0.0,
            mean_pos_berp_channel=float(pos_vec_berp.mean().item()),
            max_pos_berp_channel=float(pos_vec_berp.max().item()) if pos_vec_berp.numel() else 0.0,
            trust_min=float(T.min().item()) if T.numel() else 0.0,
            trust_max=float(T.max().item()) if T.numel() else 0.0,
            trust_row_sum_abs_error=float(torch.abs(T.sum(dim=1) - 1.0).mean().item()) if T.numel() else 0.0,
            endorsement_density=endorsement_density,
            endorsement_churn_rate=endorsement_churn_rate,
            reputation_entropy=self._normalized_entropy(self.R),
            reputation_gini=self._gini(self.R),
            service_payoff=service_payoff.clone(),
            reward_total=reward.clone(),
            reward_endorse=reward_endorse.clone(),
            reward_service=reward_service.clone(),
            reward_rating=reward_rating.clone(),
        )
        return self.observations(), reward, done_vec, info

    def _masked_mean(self, values: torch.Tensor, mask: torch.Tensor) -> float:
        if values.numel() == 0 or not bool(mask.any().item()):
            return 0.0
        return float(values[mask].mean().item())

    def _normalized_entropy(self, values: torch.Tensor) -> float:
        if values.numel() <= 1:
            return 0.0
        p = torch.clamp(values, min=1e-12)
        entropy = -(p * torch.log(p)).sum()
        return float((entropy / torch.log(torch.as_tensor(float(values.numel()), device=self.device))).item())

    def _gini(self, values: torch.Tensor) -> float:
        if values.numel() == 0:
            return 0.0
        sorted_values = torch.sort(torch.clamp(values, min=0.0)).values
        n = sorted_values.numel()
        denom = n * sorted_values.sum()
        if float(denom.item()) <= 1e-12:
            return 0.0
        index = torch.arange(1, n + 1, device=self.device, dtype=self.dtype)
        return float(((2.0 * (index * sorted_values).sum()) / denom - (n + 1.0) / n).item())

    def _budget_penalty(self, pi_raw: torch.Tensor, R_hat: torch.Tensor):
        budget = self.cfg.penalty_budget
        if budget is None:
            return pi_raw, 0.0, 0.0
        mass = pi_raw.sum()
        if float(mass.item()) <= 1e-12:
            return torch.zeros_like(pi_raw), 0.0, 0.0
        # Budget is an upper bound on total penalty mass, not a target to
        # spend every round. This preserves weak BEPP signals and only scales
        # down high-gamma / high-volume regimes that would otherwise collapse
        # endorsement into a do-nothing policy.
        scale = torch.clamp(torch.as_tensor(float(budget), device=self.device, dtype=self.dtype) / (mass + 1e-12), max=1.0)
        pi = pi_raw * scale
        clip_rate = 0.0
        if self.cfg.max_loss_fraction is not None:
            cap = float(self.cfg.max_loss_fraction) * R_hat
            clipped = pi > cap
            clip_rate = float(clipped.to(self.dtype).mean().item())
            pi = torch.minimum(pi, cap)
        budget_used = float(pi.sum().item() / max(float(budget), 1e-12))
        return pi, budget_used, clip_rate

    def _supports_report_accountability(self) -> bool:
        return self.cfg.game in ("reporting_accountability_game", "full_game")

    def _report_weight(self) -> torch.Tensor:
        if not self._supports_report_accountability():
            return torch.ones(self.N, device=self.device, dtype=self.dtype)
        if self.cfg.report_reliability_mode not in ("downweight", "downweight_penalty"):
            return torch.ones(self.N, device=self.device, dtype=self.dtype)
        return self.report_reliability

    def _neutral_prior(self) -> torch.Tensor:
        if self.N <= 1:
            return torch.zeros((self.N, self.N), device=self.device, dtype=self.dtype)
        U = torch.full(
            (self.N, self.N),
            1.0 / max(self.N - 1, 1),
            device=self.device,
            dtype=self.dtype,
        )
        U.fill_diagonal_(0.0)
        return U

    def _reliability_adjusted_trustworthiness(self, report_weight: torch.Tensor) -> torch.Tensor:
        F = trust_local(self.pos, self.neg)
        if not self._supports_report_accountability():
            return F
        if self.cfg.report_reliability_mode not in ("downweight", "downweight_penalty"):
            return F
        q = report_weight.to(device=self.device, dtype=self.dtype).unsqueeze(1)
        U = self._neutral_prior()
        return q * F + (1.0 - q) * U

    def _berp_positive_vector(self, report_weight: torch.Tensor) -> torch.Tensor:
        source = self.cfg.berp_positive_source
        if source == "reported":
            pos_for_berp = self.pos * report_weight.unsqueeze(1)
        elif source == "audited_positive":
            pos_for_berp = self.audit_pos_confirmed
        elif source == "high_q":
            high_q = (report_weight >= float(self.cfg.berp_q_threshold)).to(self.dtype)
            pos_for_berp = self.pos * (report_weight * high_q).unsqueeze(1)
        else:
            raise ValueError(f"unknown BERP positive source {source!r}")
        return self.R @ pos_for_berp

    def _audit_reports(
        self,
        active: torch.Tensor,
        positive_report: torch.Tensor,
        true_good_by_target: torch.Tensor,
    ) -> tuple[int, int, float, torch.Tensor]:
        empty = torch.zeros_like(active, dtype=torch.bool)
        if not self._supports_report_accountability():
            return 0, 0, 0.0, empty
        if self.cfg.report_reliability_mode not in ("downweight", "downweight_penalty"):
            return 0, 0, 0.0, empty

        audit_rate = max(0.0, min(1.0, float(self.cfg.audit_rate)))
        if audit_rate <= 0.0:
            return 0, 0, 0.0, empty
        if audit_rate >= 1.0:
            audited = active
        else:
            sample = torch.rand(active.shape, device=self.device, dtype=self.dtype)
            audited = active & (sample < audit_rate)

        mismatch = active & (positive_report != true_good_by_target)
        audited_mismatch = audited & mismatch
        audited_by_rater = audited.to(self.dtype).sum(dim=1)
        mismatch_by_rater = audited_mismatch.to(self.dtype).sum(dim=1)
        self.audit_total = self.audit_total + audited_by_rater
        self.audit_mismatch = self.audit_mismatch + mismatch_by_rater

        mismatch_rate = self.audit_mismatch / torch.clamp(self.audit_total, min=1.0)
        q_min = float(self.cfg.min_report_reliability)
        q_report = q_min + (1.0 - q_min) * torch.exp(-float(self.cfg.audit_eta) * mismatch_rate)
        q_report = torch.clamp(
            q_report,
            min=q_min,
            max=1.0,
        )
        self.report_reliability = torch.where(
            self.audit_total > 0,
            q_report,
            torch.ones_like(q_report),
        )

        total_count = int(audited.sum().item())
        mismatch_count = int(audited_mismatch.sum().item())
        round_rate = mismatch_count / max(total_count, 1)
        return total_count, mismatch_count, float(round_rate), audited

    def _rater_penalty(self) -> torch.Tensor:
        if not self._supports_report_accountability():
            return torch.zeros(self.N, device=self.device, dtype=self.dtype)
        if self.cfg.rater_penalty <= 0.0:
            return torch.zeros(self.N, device=self.device, dtype=self.dtype)
        if self.cfg.report_reliability_mode != "downweight_penalty":
            return torch.zeros(self.N, device=self.device, dtype=self.dtype)
        return float(self.cfg.rater_penalty) * (1.0 - self.report_reliability)
