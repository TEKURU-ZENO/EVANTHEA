"""Phase 14.4 Static Evolutionary Baselines & Heuristic Adaptive Controller."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

from evanthea.rl.actions import EvolutionaryAction
from evanthea.rl.policies.base import BaseStrategyPolicy


class StaticPolicyBaseline(BaseStrategyPolicy):
    """Fixed zero-adaptation policy reproducing static NSGA-II, NSGA-III, SPEA2, MOEA/D, or Phase 13 MOEI."""

    STATIC_ACTION_MAP = {
        "static_nsga2": 11,      # pareto_crowded, sem_trust=0 via env memory_mode="disabled"
        "static_nsga3": 6,       # nsga3_niching
        "static_spea2": 2,       # spea2_strength
        "static_moead": 7,       # moead_tchebycheff
        "static_moei": 3,        # explore_sem_hotspots (Pareto + diversity + SEM)
    }

    def __init__(self, policy_name: str = "static_moei") -> None:
        self.name = policy_name
        self.is_trainable = False
        self.fixed_action_id = self.STATIC_ACTION_MAP.get(policy_name, 3)

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        return self.fixed_action_id, {"entropy": 0.0, "fallback": False}


class HeuristicAdaptivePolicy(BaseStrategyPolicy):
    """Rule-based adaptive controller using Phase 13 telemetry (stagnation, diversity, budget progress)."""

    def __init__(self, seed: int = 42) -> None:
        self.name = "heuristic_adaptive"
        self.is_trainable = False
        self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        info: Optional[Dict[str, Any]] = None,
        deterministic: bool = False,
    ) -> Tuple[int, Dict[str, Any]]:
        # markov_obs indices: 0=eval_frac_used, 6=stagnation_norm, 20=diversity_pressure, 21=hard_feasible_rate
        used = float(markov_obs[0])
        stag = float(markov_obs[6])
        div_p = float(markov_obs[20])
        feas = float(markov_obs[21])

        if feas < 0.55:
            act_id = 11  # recover_conservative_pareto
        elif stag >= 0.30:
            act_id = 10  # recover_sem_reseed
        elif div_p >= 0.55:
            act_id = 6   # diversify_nsga3_niching
        elif used < 0.45:
            act_id = 3   # explore_sem_hotspots
        elif used < 0.78:
            act_id = 0   # exploit_pareto_conservative
        else:
            act_id = 1   # exploit_fitness_greedy_sem
        return act_id, {"entropy": 0.0, "fallback": False}
