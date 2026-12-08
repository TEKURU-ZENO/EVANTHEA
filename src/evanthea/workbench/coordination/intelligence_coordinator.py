"""Phase 17.3 Unified Intelligence Coordinator across MOEI, RLAE, SEM, SI & UCAL."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from evanthea.active_learning.acquisition_engine import ActiveLearningAcquisitionEngine
from evanthea.active_learning.integration import ActiveLearningMemoryBridge
from evanthea.rl.policies.base import BaseStrategyPolicy
from evanthea.structure.integration import (
    StructuralMemoryBridge,
    StructuralObjectiveAdapter,
    TargetStructuralProfile,
)
from evanthea.uncertainty.aggregation import MultiSourceUncertaintyAggregator
from evanthea.workbench.coordination.decision_router import CoordinationDecision, DecisionRouter
from evanthea.workbench.monitoring.intervention_controller import HumanInterventionController
from evanthea.workbench.schemas.experiment_spec import RouterModeType


class IntelligenceCoordinator:
    """Coordinates existing Phase 12–16 intelligence modules without duplicating domain logic."""

    def __init__(
        self,
        policy: BaseStrategyPolicy,
        default_acquisition_strategy: str = "hybrid_ucal",
        ucal_enabled: bool = True,
        adaptive_coordination: bool = True,
        router_mode: Optional[RouterModeType] = None,
        seed: int = 42,
        structural_profile: Optional[TargetStructuralProfile] = None,
        structural_adapter: Optional[StructuralObjectiveAdapter] = None,
        structural_memory: Optional[StructuralMemoryBridge] = None,
        uncertainty_aggregator: Optional[MultiSourceUncertaintyAggregator] = None,
        acquisition_engine: Optional[ActiveLearningAcquisitionEngine] = None,
        active_learning_memory: Optional[ActiveLearningMemoryBridge] = None,
    ) -> None:
        self.policy = policy
        self.default_acquisition_strategy = default_acquisition_strategy
        self.ucal_enabled = ucal_enabled
        self.structural_profile = structural_profile
        self.structural_adapter = structural_adapter
        self.structural_memory = structural_memory
        self.uncertainty_aggregator = uncertainty_aggregator
        self.acquisition_engine = acquisition_engine
        self.active_learning_memory = active_learning_memory
        self.router = DecisionRouter(
            adaptive_coordination=adaptive_coordination,
            router_mode=router_mode,
            seed=seed,
        )
        self.decisions: List[CoordinationDecision] = []

    def reset_episode(self) -> None:
        self.policy.reset_episode()
        self.decisions.clear()
        if self.acquisition_engine is not None:
            self.acquisition_engine.strategy = self.default_acquisition_strategy  # type: ignore[assignment]

    def decide_generation(
        self,
        generation: int,
        pomdp_obs: np.ndarray,
        markov_obs: np.ndarray,
        env_info: Dict[str, Any],
        intervention_ctrl: Optional[HumanInterventionController] = None,
        deterministic: bool = True,
    ) -> CoordinationDecision:
        dec = self.router.route_generation_decision(
            generation=generation,
            policy=self.policy,
            pomdp_obs=pomdp_obs,
            markov_obs=markov_obs,
            env_info=env_info,
            default_acquisition_strategy=self.default_acquisition_strategy,
            ucal_enabled=self.ucal_enabled,
            intervention_ctrl=intervention_ctrl,
            deterministic=deterministic,
        )
        # Always synchronize acquisition strategy (restores default_acquisition_strategy when trigger disappears!)
        if self.acquisition_engine is not None:
            self.acquisition_engine.strategy = dec.active_acquisition_strategy  # type: ignore[assignment]
        self.decisions.append(dec)
        return dec
