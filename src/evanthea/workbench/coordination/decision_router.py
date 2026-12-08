"""Phase 17.3 Evidence-Aware Decision Router & Conflict Resolution across MOEI, RLAE, SEM, SI & UCAL."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from evanthea.rl.actions import CANONICAL_STRATEGY_ACTIONS, EvolutionaryAction, resolve_discrete_action
from evanthea.rl.policies.base import BaseStrategyPolicy
from evanthea.workbench.monitoring.intervention_controller import HumanInterventionController


class CoordinationDecision(BaseModel):
    """Typed, provenance-stamped coordination decision for one evolutionary generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generation: int
    raw_rl_action: Union[int, List[float]]
    final_action_index: int
    action_name: str
    macro_strategy: str
    active_acquisition_strategy: str
    overridden_by_human: bool = False
    conflict_resolutions: List[str] = Field(default_factory=list)
    rationale: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DecisionRouter:
    """Routes & reconciles decisions across RLAE, MOEI, SEM, SI, UCAL, and Human Oversight."""

    def __init__(self, adaptive_coordination: bool = True) -> None:
        self.adaptive_coordination = adaptive_coordination

    def route_generation_decision(
        self,
        generation: int,
        policy: BaseStrategyPolicy,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        env_info: Dict[str, Any],
        default_acquisition_strategy: str,
        ucal_enabled: bool,
        intervention_ctrl: Optional[HumanInterventionController] = None,
        deterministic: bool = True,
    ) -> CoordinationDecision:
        conflicts: List[str] = []
        acq_strat = default_acquisition_strategy

        # 1. Human oversight explicit strategy override takes top priority (audited, never hidden)
        if intervention_ctrl is not None and intervention_ctrl.forced_action_index is not None:
            forced_idx = int(intervention_ctrl.forced_action_index) % len(CANONICAL_STRATEGY_ACTIONS)
            act_obj: EvolutionaryAction = resolve_discrete_action(forced_idx)
            return CoordinationDecision(
                generation=generation,
                raw_rl_action=forced_idx,
                final_action_index=forced_idx,
                action_name=act_obj.name,
                macro_strategy=act_obj.macro_strategy,
                active_acquisition_strategy=acq_strat,
                overridden_by_human=True,
                conflict_resolutions=["human_override_applied"],
                rationale=f"Human operator forced discrete strategy action {forced_idx} ({act_obj.name}).",
            )

        # 2. Query RLAE strategy policy
        raw_act, meta = policy.select_action(pomdp_obs, markov_obs, info=env_info, deterministic=deterministic)
        if isinstance(raw_act, (int, np.integer)):
            chosen_idx = int(raw_act) % len(CANONICAL_STRATEGY_ACTIONS)
            raw_repr: Union[int, List[float]] = chosen_idx
        else:
            arr = [float(x) for x in np.asarray(raw_act).ravel().tolist()]
            raw_repr = arr
            cont_act = EvolutionaryAction.from_continuous_vector(arr)
            # Map continuous macro_strategy to closest canonical discrete index for clean auditability
            macro_map = {"exploit": 0, "explore": 3, "diversify": 6, "recover": 9}
            chosen_idx = macro_map.get(cont_act.macro_strategy, 0)

        act_obj = resolve_discrete_action(chosen_idx)

        # 3. Evidence-aware cross-subsystem conflict resolution (when adaptive coordination enabled)
        if self.adaptive_coordination:
            al_tel = env_info.get("active_learning_telemetry") or {}
            st_tel = env_info.get("structural_telemetry") or {}
            ood_rate = float(al_tel.get("al_ood_fraction", 0.0))
            cal_drift = float(al_tel.get("al_calibration_drift_z", 1.0))
            rem_frac = float(al_tel.get("al_remaining_budget_frac", 1.0))
            disruption_rate = float(st_tel.get("si_disruption_hotspot_frac", 0.0))

            # Conflict A: Greedy exploitation under severe OOD / uncalibrated drift -> guard with conservative Pareto exploit
            if act_obj.action_id == 1 and (ood_rate > 0.65 or cal_drift > 2.2):
                chosen_idx = 0  # exploit_pareto_conservative (diversity_weight=0.35, pareto_elites)
                act_obj = resolve_discrete_action(chosen_idx)
                conflicts.append(
                    f"high_ood_or_drift(ood={ood_rate:.2f},drift={cal_drift:.2f})->downgraded_greedy_to_pareto_conservative"
                )

            # Conflict B: High structural disruption under aggressive exploration -> switch to balanced hotspot explore
            if act_obj.mutation_intensity == "aggressive" and disruption_rate > 0.50:
                chosen_idx = 3  # explore_sem_hotspots (balanced step=1)
                act_obj = resolve_discrete_action(chosen_idx)
                conflicts.append(
                    f"high_structural_disruption({disruption_rate:.2f})->tempered_aggressive_mutation_to_balanced"
                )

            # Conflict C: Final budget tranche (<20% remaining) with pure uncertainty sampling -> shift to pareto/hybrid
            if ucal_enabled and rem_frac <= 0.20 and acq_strat in {"uncertainty_sampling", "diversity_sampling"}:
                acq_strat = "hybrid_ucal"
                conflicts.append(f"terminal_budget_tranche(rem={rem_frac:.2f})->switched_acquisition_to_hybrid_ucal")

        rationale = (
            f"RLAE selected '{act_obj.name}' ({act_obj.macro_strategy}); "
            f"acquisition='{acq_strat}'; conflicts_resolved={len(conflicts)}."
        )
        return CoordinationDecision(
            generation=generation,
            raw_rl_action=raw_repr,
            final_action_index=chosen_idx,
            action_name=act_obj.name,
            macro_strategy=act_obj.macro_strategy,
            active_acquisition_strategy=acq_strat,
            overridden_by_human=False,
            conflict_resolutions=conflicts,
            rationale=rationale,
        )
