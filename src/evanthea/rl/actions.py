"""Phase 14.2 Typed Evolutionary Action & Constraint-Safe Execution Space."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence
import numpy as np
from pydantic import BaseModel, Field

from evanthea.optimization.selection import SelectionRegime

EvolutionaryMacroStrategy = Literal["explore", "exploit", "diversify", "recover"]
MutationIntensity = Literal["conservative", "balanced", "aggressive"]
CrossoverMode = Literal["off", "single_point", "pareto_elites"]
ReplacementMode = Literal["pareto_crowded", "nsga3_niching", "spea2_strength", "moead_tchebycheff", "diversity_guarded"]


class EvolutionaryAction(BaseModel):
    """Typed high-level and operator-level action executed safely inside the evolution engine."""

    action_id: int = Field(..., ge=0)
    name: str
    macro_strategy: EvolutionaryMacroStrategy
    selection_regime: SelectionRegime
    mutation_intensity: MutationIntensity = "balanced"
    max_step_mutations: int = Field(1, ge=1, le=3)
    crossover_mode: CrossoverMode = "single_point"
    crossover_prob: float = Field(0.35, ge=0.0, le=0.90)
    sem_trust: float = Field(0.75, ge=0.0, le=1.0)
    hotspot_bias: float = Field(0.50, ge=0.0, le=0.90)
    diversity_weight: float = Field(0.50, ge=0.0, le=1.0)
    novelty_pressure: float = Field(0.25, ge=0.0, le=1.0)
    replacement_mode: ReplacementMode = "pareto_crowded"

    @classmethod
    def from_continuous_vector(
        cls,
        vec: Sequence[float],
        action_id: int = 999,
        sem_available: bool = True,
    ) -> "EvolutionaryAction":
        """Maps a continuous vector in [-1, 1]^5 cleanly to a typed constraint-safe EvolutionaryAction."""
        arr = np.clip(np.asarray(vec, dtype=np.float64), -1.0, 1.0)
        while arr.size < 5:
            arr = np.append(arr, 0.0)
        exp_exp, mut_raw, xover_raw, sem_raw, div_raw = [float(x) for x in arr[:5]]

        if exp_exp <= -0.35:
            macro: EvolutionaryMacroStrategy = "exploit"
            sel: SelectionRegime = "feasible_fitness"
        elif exp_exp >= 0.45:
            macro = "explore"
            sel = "diversity_exploratory"
        elif div_raw >= 0.35:
            macro = "diversify"
            sel = "diversity_exploratory"
        elif mut_raw >= 0.55 and sem_raw < 0.0:
            macro = "recover"
            sel = "uniform_random"
        else:
            macro = "exploit" if exp_exp < 0.0 else "explore"
            sel = "pareto_crowded"

        if mut_raw < -0.33:
            mut_int: MutationIntensity = "conservative"
            max_step = 1
        elif mut_raw > 0.33:
            mut_int = "aggressive"
            max_step = 2
        else:
            mut_int = "balanced"
            max_step = 1

        xover_p = float(np.clip(0.5 * (xover_raw + 1.0) * 0.75, 0.0, 0.75))
        xover_m: CrossoverMode = "off" if xover_p < 0.15 else ("pareto_elites" if exp_exp < 0.0 else "single_point")

        sem_t = float(0.5 * (sem_raw + 1.0)) if sem_available else 0.0
        div_w = float(0.5 * (div_raw + 1.0))
        rep: ReplacementMode = "diversity_guarded" if div_w >= 0.55 else ("nsga3_niching" if macro == "diversify" else "pareto_crowded")

        return cls(
            action_id=action_id,
            name=f"continuous_{macro}_{mut_int}",
            macro_strategy=macro,
            selection_regime=sel,
            mutation_intensity=mut_int,
            max_step_mutations=max_step,
            crossover_mode=xover_m,
            crossover_prob=xover_p,
            sem_trust=sem_t,
            hotspot_bias=float(np.clip(0.75 * sem_t, 0.0, 0.85)),
            diversity_weight=div_w,
            novelty_pressure=float(np.clip(0.5 * (exp_exp + 1.0), 0.0, 1.0)),
            replacement_mode=rep,
        )


CANONICAL_STRATEGY_ACTIONS: List[EvolutionaryAction] = [
    # 0-2: Exploit / refine top Pareto frontier
    EvolutionaryAction(
        action_id=0,
        name="exploit_pareto_conservative",
        macro_strategy="exploit",
        selection_regime="pareto_crowded",
        mutation_intensity="conservative",
        max_step_mutations=1,
        crossover_mode="pareto_elites",
        crossover_prob=0.35,
        sem_trust=0.90,
        hotspot_bias=0.70,
        diversity_weight=0.35,
        novelty_pressure=0.15,
        replacement_mode="pareto_crowded",
    ),
    EvolutionaryAction(
        action_id=1,
        name="exploit_fitness_greedy_sem",
        macro_strategy="exploit",
        selection_regime="feasible_fitness",
        mutation_intensity="conservative",
        max_step_mutations=1,
        crossover_mode="off",
        crossover_prob=0.0,
        sem_trust=1.00,
        hotspot_bias=0.80,
        diversity_weight=0.15,
        novelty_pressure=0.10,
        replacement_mode="pareto_crowded",
    ),
    EvolutionaryAction(
        action_id=2,
        name="exploit_spea2_balanced",
        macro_strategy="exploit",
        selection_regime="pareto_crowded",
        mutation_intensity="balanced",
        max_step_mutations=1,
        crossover_mode="single_point",
        crossover_prob=0.30,
        sem_trust=0.75,
        hotspot_bias=0.55,
        diversity_weight=0.45,
        novelty_pressure=0.20,
        replacement_mode="spea2_strength",
    ),
    # 3-5: Explore / widen search radius
    EvolutionaryAction(
        action_id=3,
        name="explore_sem_hotspots",
        macro_strategy="explore",
        selection_regime="pareto_crowded",
        mutation_intensity="balanced",
        max_step_mutations=1,
        crossover_mode="single_point",
        crossover_prob=0.45,
        sem_trust=0.95,
        hotspot_bias=0.75,
        diversity_weight=0.60,
        novelty_pressure=0.55,
        replacement_mode="diversity_guarded",
    ),
    EvolutionaryAction(
        action_id=4,
        name="explore_aggressive_jump",
        macro_strategy="explore",
        selection_regime="diversity_exploratory",
        mutation_intensity="aggressive",
        max_step_mutations=2,
        crossover_mode="single_point",
        crossover_prob=0.55,
        sem_trust=0.55,
        hotspot_bias=0.40,
        diversity_weight=0.75,
        novelty_pressure=0.75,
        replacement_mode="diversity_guarded",
    ),
    EvolutionaryAction(
        action_id=5,
        name="explore_unbiased_novelty",
        macro_strategy="explore",
        selection_regime="diversity_exploratory",
        mutation_intensity="aggressive",
        max_step_mutations=2,
        crossover_mode="off",
        crossover_prob=0.0,
        sem_trust=0.20,
        hotspot_bias=0.15,
        diversity_weight=0.85,
        novelty_pressure=0.90,
        replacement_mode="diversity_guarded",
    ),
    # 6-8: Diversify / structured Pareto niching & decomposition
    EvolutionaryAction(
        action_id=6,
        name="diversify_nsga3_niching",
        macro_strategy="diversify",
        selection_regime="pareto_crowded",
        mutation_intensity="balanced",
        max_step_mutations=1,
        crossover_mode="pareto_elites",
        crossover_prob=0.40,
        sem_trust=0.65,
        hotspot_bias=0.45,
        diversity_weight=0.80,
        novelty_pressure=0.50,
        replacement_mode="nsga3_niching",
    ),
    EvolutionaryAction(
        action_id=7,
        name="diversify_moead_subproblems",
        macro_strategy="diversify",
        selection_regime="pareto_crowded",
        mutation_intensity="balanced",
        max_step_mutations=1,
        crossover_mode="single_point",
        crossover_prob=0.40,
        sem_trust=0.70,
        hotspot_bias=0.50,
        diversity_weight=0.70,
        novelty_pressure=0.45,
        replacement_mode="moead_tchebycheff",
    ),
    EvolutionaryAction(
        action_id=8,
        name="diversify_heavy_crossover",
        macro_strategy="diversify",
        selection_regime="diversity_exploratory",
        mutation_intensity="conservative",
        max_step_mutations=1,
        crossover_mode="pareto_elites",
        crossover_prob=0.75,
        sem_trust=0.60,
        hotspot_bias=0.40,
        diversity_weight=0.90,
        novelty_pressure=0.60,
        replacement_mode="diversity_guarded",
    ),
    # 9-11: Recover from stagnation / escape local optima safely
    EvolutionaryAction(
        action_id=9,
        name="recover_random_restart",
        macro_strategy="recover",
        selection_regime="uniform_random",
        mutation_intensity="aggressive",
        max_step_mutations=2,
        crossover_mode="off",
        crossover_prob=0.0,
        sem_trust=0.25,
        hotspot_bias=0.15,
        diversity_weight=1.00,
        novelty_pressure=0.95,
        replacement_mode="diversity_guarded",
    ),
    EvolutionaryAction(
        action_id=10,
        name="recover_sem_reseed",
        macro_strategy="recover",
        selection_regime="diversity_exploratory",
        mutation_intensity="balanced",
        max_step_mutations=2,
        crossover_mode="single_point",
        crossover_prob=0.35,
        sem_trust=0.85,
        hotspot_bias=0.65,
        diversity_weight=0.90,
        novelty_pressure=0.70,
        replacement_mode="diversity_guarded",
    ),
    EvolutionaryAction(
        action_id=11,
        name="recover_conservative_pareto",
        macro_strategy="recover",
        selection_regime="pareto_crowded",
        mutation_intensity="conservative",
        max_step_mutations=1,
        crossover_mode="pareto_elites",
        crossover_prob=0.25,
        sem_trust=0.60,
        hotspot_bias=0.45,
        diversity_weight=0.75,
        novelty_pressure=0.40,
        replacement_mode="pareto_crowded",
    ),
]

MACRO_TO_ACTION_IDS: Dict[EvolutionaryMacroStrategy, List[int]] = {
    "exploit": [0, 1, 2],
    "explore": [3, 4, 5],
    "diversify": [6, 7, 8],
    "recover": [9, 10, 11],
}


class ConstraintSafeActionExecutor:
    """Sanitizes and validates RL evolutionary actions against hard safety and budget bounds."""

    def __init__(self, max_allowed_mutations: int = 4, sem_available: bool = True) -> None:
        self.max_allowed_mutations = max(1, max_allowed_mutations)
        self.sem_available = sem_available

    def sanitize(
        self,
        action: EvolutionaryAction,
        track: str = "blind_library_screening",
        remaining_budget: int = 180,
    ) -> EvolutionaryAction:
        """Clamps operator bounds so no RL action can violate biological or budget limits."""
        updates: Dict[str, object] = {}
        if not self.sem_available:
            updates["sem_trust"] = 0.0
            updates["hotspot_bias"] = 0.0
        if track == "blind_library_screening":
            # Library candidates are drawn from qualified held-out multi-mutant records; crossover off
            updates["crossover_mode"] = "off"
            updates["crossover_prob"] = 0.0
        capped_step = min(action.max_step_mutations, self.max_allowed_mutations)
        if remaining_budget <= 10 and action.macro_strategy == "recover":
            # Near budget exhaustion, preserve hard-feasible Pareto elites rather than chaotic jumps
            updates["selection_regime"] = "pareto_crowded"
        updates["max_step_mutations"] = max(1, capped_step)
        updates["crossover_prob"] = float(np.clip(updates.get("crossover_prob", action.crossover_prob), 0.0, 0.85))
        return action.model_copy(update=updates)


def resolve_discrete_action(action_id: int) -> EvolutionaryAction:
    idx = int(action_id) % len(CANONICAL_STRATEGY_ACTIONS)
    return CANONICAL_STRATEGY_ACTIONS[idx]
