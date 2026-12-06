"""Phase 14.3 Multi-Objective Evolutionary Reward Engine & Anti-Hacking Validation."""

from __future__ import annotations

from typing import Dict, Literal, Optional, Tuple
import numpy as np
from pydantic import BaseModel, Field

RewardMode = Literal["shaped_normalized", "raw_unnormalized", "sparse_terminal", "hv_only_hackable"]


class RLAERewardConfig(BaseModel):
    """Configuration for generation-level evolutionary policy rewards."""

    mode: RewardMode = "shaped_normalized"
    w_hv_delta: float = Field(2.0, ge=0.0)
    w_diversity_delta: float = Field(0.45, ge=0.0)
    w_feasibility_delta: float = Field(0.35, ge=0.0)
    w_efficiency_delta: float = Field(0.25, ge=0.0)
    w_constraint_penalty: float = Field(0.50, ge=0.0)
    clip_low: float = -5.0
    clip_high: float = 5.0


class RewardTrace(BaseModel):
    """Explicit decomposition of generation-level scalar reward (distinct from biological objectives)."""

    mode: RewardMode
    total_reward: float
    hv_term: float = 0.0
    diversity_term: float = 0.0
    feasibility_term: float = 0.0
    efficiency_term: float = 0.0
    constraint_penalty_term: float = 0.0
    is_terminal: bool = False


class EvolutionaryRewardEngine:
    """Computes generation-level RL policy rewards with normalization and reward-hacking diagnostics."""

    def __init__(self, config: Optional[RLAERewardConfig] = None) -> None:
        self.config = config or RLAERewardConfig()
        # Running Welford statistics for scale-invariant normalization across proteins
        self._hv_scale = 2.0
        self._div_scale = 0.02

    def compute_step_reward(
        self,
        prev_hv: float,
        curr_hv: float,
        prev_div: float,
        curr_div: float,
        prev_feas: float,
        curr_feas: float,
        new_unique_evals: int,
        batch_hard_viol_rate: float,
        batch_soft_viol_rate: float,
        stagnation_gens: int,
        is_terminal: bool = False,
        final_hv: Optional[float] = None,
    ) -> RewardTrace:
        """Computes R_t = w1*dHV + w2*dD + w3*dF + w4*dE - w5*C_t under the active reward mode."""
        cfg = self.config
        raw_dhv = float(curr_hv - prev_hv)
        raw_ddiv = float(curr_div - prev_div)
        raw_dfeas = float(curr_feas - prev_feas)
        eff = float(raw_dhv / max(new_unique_evals, 1)) * 20.0
        viol_cost = float(batch_hard_viol_rate + 0.35 * batch_soft_viol_rate + 0.05 * max(0, stagnation_gens - 2))

        if cfg.mode == "sparse_terminal":
            total = float((final_hv if final_hv is not None else curr_hv) / 5.0) if is_terminal else 0.0
            clipped = float(np.clip(total, cfg.clip_low, cfg.clip_high))
            return RewardTrace(mode=cfg.mode, total_reward=clipped, hv_term=clipped, is_terminal=is_terminal)

        if cfg.mode == "hv_only_hackable":
            # Deliberately ignores diversity, feasibility, and constraint costs to detect reward hacking
            hv_only = cfg.w_hv_delta * (raw_dhv / self._hv_scale)
            clipped = float(np.clip(hv_only, cfg.clip_low, cfg.clip_high))
            return RewardTrace(mode=cfg.mode, total_reward=clipped, hv_term=float(hv_only), is_terminal=is_terminal)

        if cfg.mode == "raw_unnormalized":
            hv_t = cfg.w_hv_delta * raw_dhv
            div_t = cfg.w_diversity_delta * raw_ddiv
            feas_t = cfg.w_feasibility_delta * raw_dfeas
            eff_t = cfg.w_efficiency_delta * eff
            cost_t = cfg.w_constraint_penalty * viol_cost
            raw = hv_t + div_t + feas_t + eff_t - cost_t
            return RewardTrace(
                mode=cfg.mode,
                total_reward=float(raw),
                hv_term=float(hv_t),
                diversity_term=float(div_t),
                feasibility_term=float(feas_t),
                efficiency_term=float(eff_t),
                constraint_penalty_term=float(cost_t),
                is_terminal=is_terminal,
            )

        # Primary: shaped_normalized
        hv_norm = float(np.tanh(raw_dhv / 1.5))
        div_norm = float(np.tanh(raw_ddiv / 0.01))
        feas_norm = float(np.clip(raw_dfeas, -1.0, 1.0))
        eff_norm = float(np.tanh(eff / 1.5))

        hv_t = cfg.w_hv_delta * hv_norm
        div_t = cfg.w_diversity_delta * div_norm
        feas_t = cfg.w_feasibility_delta * feas_norm
        eff_t = cfg.w_efficiency_delta * eff_norm
        cost_t = cfg.w_constraint_penalty * viol_cost

        # Small terminal bonus encouraging high final diversity-preserving HV without overpowering step credit
        term_bonus = 0.0
        if is_terminal and final_hv is not None:
            term_bonus = 0.15 * float(np.tanh(final_hv / 6.0)) + 0.10 * float(curr_feas)

        total = float(np.clip(hv_t + div_t + feas_t + eff_t - cost_t + term_bonus, cfg.clip_low, cfg.clip_high))
        return RewardTrace(
            mode=cfg.mode,
            total_reward=total,
            hv_term=float(hv_t),
            diversity_term=float(div_t),
            feasibility_term=float(feas_t),
            efficiency_term=float(eff_t),
            constraint_penalty_term=float(cost_t),
            is_terminal=is_terminal,
        )
