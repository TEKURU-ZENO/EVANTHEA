"""Phase 17.3 Close-Out Verified Evidence-Aware Decision Router (Triggers, Overlap, Reset & Control Modes)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from evanthea.rl.actions import CANONICAL_STRATEGY_ACTIONS, EvolutionaryAction, resolve_discrete_action
from evanthea.rl.policies.base import BaseStrategyPolicy
from evanthea.workbench.monitoring.intervention_controller import HumanInterventionController
from evanthea.workbench.schemas.experiment_spec import RouterModeType


class CoordinationDecision(BaseModel):
    """Typed, provenance-stamped coordination decision for one evolutionary generation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    generation: int
    router_mode: RouterModeType = "enabled"
    raw_rl_action: Union[int, List[float]]
    final_action_index: int
    action_name: str
    macro_strategy: str
    active_acquisition_strategy: str
    triggers_detected: List[str] = Field(default_factory=list)
    rules_selected: List[str] = Field(default_factory=list)
    overridden_by_human: bool = False
    conflict_resolutions: List[str] = Field(default_factory=list)
    trigger_telemetry_observed: Dict[str, float] = Field(default_factory=dict)
    rationale: str
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class DecisionRouter:
    """Routes & reconciles decisions across RLAE, MOEI, SEM, SI, UCAL, and Human Oversight.

    Supports four controlled evaluation modes (Audit 2):
      - `enabled`: true evidence-driven trigger detection & deterministic conflict resolution
      - `disabled`: raw RLAE policy & default acquisition passed through untouched
      - `randomized_triggers`: replaces trigger telemetry with uniform random draws (negative control)
      - `shuffled_triggers`: permutes the four trigger signals across dimensions (negative control)
    """

    def __init__(
        self,
        adaptive_coordination: bool = True,
        router_mode: Optional[RouterModeType] = None,
        seed: int = 42,
    ) -> None:
        if router_mode is not None:
            self.router_mode: RouterModeType = router_mode
        else:
            self.router_mode = "enabled" if adaptive_coordination else "disabled"
        self.adaptive_coordination = self.router_mode != "disabled"
        self.rng = np.random.default_rng(seed + 1703)

    def _extract_trigger_telemetry(self, env_info: Dict[str, Any]) -> Dict[str, float]:
        al_tel = env_info.get("active_learning_telemetry") or {}
        st_tel = env_info.get("structural_telemetry") or {}
        ood = float(al_tel.get("al_ood_rate", al_tel.get("al_ood_fraction", 0.0)))
        drift = float(al_tel.get("al_cal_drift", al_tel.get("al_calibration_drift_z", 1.0)))
        rem = float(al_tel.get("al_budget_rem_frac", al_tel.get("al_remaining_budget_frac", 1.0)))
        disrupt = float(st_tel.get("struct_disruption_rate", st_tel.get("si_disruption_hotspot_frac", 0.0)))

        if self.router_mode == "randomized_triggers":
            ood = float(self.rng.uniform(0.0, 1.0))
            drift = float(self.rng.uniform(0.5, 3.0))
            disrupt = float(self.rng.uniform(0.0, 1.0))
            rem = float(self.rng.uniform(0.0, 1.0))
        elif self.router_mode == "shuffled_triggers":
            vec = [ood, min(1.0, drift / 3.0), disrupt, rem]
            perm = self.rng.permutation(4)
            s = [vec[int(i)] for i in perm]
            ood, drift, disrupt, rem = s[0], s[1] * 3.0, s[2], s[3]

        return {
            "ood_fraction": round(ood, 6),
            "calibration_drift_z": round(drift, 6),
            "structural_disruption_fraction": round(disrupt, 6),
            "remaining_budget_fraction": round(rem, 6),
        }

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
        triggers: List[str] = []
        rules: List[str] = []
        acq_strat = default_acquisition_strategy
        tel = self._extract_trigger_telemetry(env_info)

        # 1. Human oversight explicit strategy override takes top priority
        if intervention_ctrl is not None and intervention_ctrl.forced_action_index is not None:
            forced_idx = int(intervention_ctrl.forced_action_index) % len(CANONICAL_STRATEGY_ACTIONS)
            act_obj: EvolutionaryAction = resolve_discrete_action(forced_idx)
            return CoordinationDecision(
                generation=generation,
                router_mode=self.router_mode,
                raw_rl_action=forced_idx,
                final_action_index=forced_idx,
                action_name=act_obj.name,
                macro_strategy=act_obj.macro_strategy,
                active_acquisition_strategy=acq_strat,
                triggers_detected=["human_operator_override"],
                rules_selected=["RULE_0_HUMAN_SUPREMACY"],
                overridden_by_human=True,
                conflict_resolutions=["human_override_applied"],
                trigger_telemetry_observed=tel,
                rationale=f"Human operator forced discrete strategy action {forced_idx} ({act_obj.name}).",
            )

        # 2. Query RLAE strategy policy (fresh each generation so desaparecer of triggers restores policy control!)
        raw_act, _meta = policy.select_action(pomdp_obs, markov_obs, info=env_info, deterministic=deterministic)
        if isinstance(raw_act, (int, np.integer)):
            chosen_idx = int(raw_act) % len(CANONICAL_STRATEGY_ACTIONS)
            raw_repr: Union[int, List[float]] = chosen_idx
        else:
            arr = [float(x) for x in np.asarray(raw_act).ravel().tolist()]
            raw_repr = arr
            cont_act = EvolutionaryAction.from_continuous_vector(arr)
            macro_map = {"exploit": 0, "explore": 3, "diversify": 6, "recover": 9}
            chosen_idx = macro_map.get(cont_act.macro_strategy, 0)

        act_obj = resolve_discrete_action(chosen_idx)

        # 3. Evidence-aware cross-subsystem trigger evaluation & prioritized conflict resolution
        if self.router_mode != "disabled":
            ood_rate = tel["ood_fraction"]
            cal_drift = tel["calibration_drift_z"]
            disruption_rate = tel["structural_disruption_fraction"]
            rem_frac = tel["remaining_budget_fraction"]

            if ood_rate > 0.65:
                triggers.append("TRIGGER_OOD_HIGH")
            if cal_drift > 2.2:
                triggers.append("TRIGGER_CALIBRATION_DRIFT")
            if disruption_rate > 0.50:
                triggers.append("TRIGGER_STRUCTURAL_DISRUPTION")
            if rem_frac <= 0.20:
                triggers.append("TRIGGER_TERMINAL_BUDGET")

            # Rule 1: Structural disruption tempers aggressive or unconstrained exploration -> balanced hotspot explore (3) or conservative pareto (0)
            if "TRIGGER_STRUCTURAL_DISRUPTION" in triggers and (
                act_obj.mutation_intensity == "aggressive" or act_obj.macro_strategy in {"explore", "diversify"}
            ):
                chosen_idx = 3
                act_obj = resolve_discrete_action(chosen_idx)
                rules.append("RULE_SI_TEMPER_DISRUPTION")
                conflicts.append(
                    f"high_structural_disruption({disruption_rate:.2f})->tempered_to_explore_sem_hotspots"
                )

            # Rule 2 (Higher safety precedence over Rule 1 on overlap): High OOD or severe calibration drift
            # prevents greedy exploitation AND switches UCAL toward diversity-guarded Pareto conservative (0)
            if ("TRIGGER_OOD_HIGH" in triggers or "TRIGGER_CALIBRATION_DRIFT" in triggers):
                if act_obj.action_id == 1 or act_obj.macro_strategy in {"exploit", "explore"}:
                    chosen_idx = 0
                    act_obj = resolve_discrete_action(chosen_idx)
                    rules.append("RULE_UCAL_GUARD_OOD_DRIFT")
                    conflicts.append(
                        f"high_ood_or_drift(ood={ood_rate:.2f},drift={cal_drift:.2f})->guarded_pareto_conservative"
                    )
                if ucal_enabled and acq_strat in {"greedy", "expected_improvement"}:
                    acq_strat = "pareto_acquisition"
                    rules.append("RULE_ACQ_SHIFT_PARETO_UNDER_DRIFT")
                    conflicts.append("shifted_greedy_acquisition_to_pareto_acquisition_under_ood_drift")

            # Rule 3 (Terminal budget precedence): When <=20% budget remains, consolidate Pareto front rather than pure exploration
            if "TRIGGER_TERMINAL_BUDGET" in triggers:
                if act_obj.macro_strategy in {"explore", "diversify"} and "TRIGGER_OOD_HIGH" not in triggers:
                    chosen_idx = 0
                    act_obj = resolve_discrete_action(chosen_idx)
                    rules.append("RULE_BUDGET_TERMINAL_CONSOLIDATE")
                    conflicts.append(f"terminal_budget(rem={rem_frac:.2f})->consolidated_to_pareto_conservative")
                if ucal_enabled and acq_strat in {"uncertainty_sampling", "diversity_sampling", "information_gain"}:
                    acq_strat = "hybrid_ucal"
                    rules.append("RULE_BUDGET_TERMINAL_ACQ_HYBRID")
                    conflicts.append(f"terminal_budget_tranche(rem={rem_frac:.2f})->switched_acquisition_to_hybrid_ucal")

        rationale = (
            f"mode='{self.router_mode}'; RLAE->{act_obj.name} ({act_obj.macro_strategy}); "
            f"acq='{acq_strat}'; triggers={triggers}; conflicts_resolved={len(conflicts)}."
        )
        return CoordinationDecision(
            generation=generation,
            router_mode=self.router_mode,
            raw_rl_action=raw_repr,
            final_action_index=chosen_idx,
            action_name=act_obj.name,
            macro_strategy=act_obj.macro_strategy,
            active_acquisition_strategy=acq_strat,
            triggers_detected=triggers,
            rules_selected=rules,
            overridden_by_human=False,
            conflict_resolutions=conflicts,
            trigger_telemetry_observed=tel,
            rationale=rationale,
        )
