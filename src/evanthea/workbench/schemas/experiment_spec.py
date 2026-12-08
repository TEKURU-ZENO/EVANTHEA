"""Phase 17.1 Validated, Versioned Experiment Specification Schema (`ExperimentSpec` v17.1)."""

from __future__ import annotations

from typing import Any, Dict, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

from evanthea.active_learning.acquisition import AcquisitionStrategyName
from evanthea.prospective import compute_canonical_sha256

TargetRoleType = Literal[
    "development",
    "confirmatory_frozen",
    "external_evaluation",
    "reproduction",
    "final_validation",
]
EvaluationTrackType = Literal["blind_library_screening", "unconstrained_de_novo"]
SplitProtocolType = Literal["mutation_order", "position_held_out", "random", "replicate_grouped", "family_held_out"]
RLControllerName = Literal["dqn", "ppo_gru", "ppo_markov", "linucb", "static_moei", "heuristic", "hierarchical"]
SemanticMemoryModeType = Literal["enabled", "disabled", "randomized", "shuffled"]
StructuralModeType = Literal["none", "wt_context", "mutation_aware", "interaction_network", "ensemble_aware", "full_si"]
RouterModeType = Literal["enabled", "disabled", "randomized_triggers", "shuffled_triggers"]
CalibrationMethodType = Literal[
    "uncalibrated",
    "split_conformal",
    "isotonic_variance_scaling",
    "temperature_scaling",
    "quantile_residual",
]
ExecutionProfileName = Literal["gpu_full", "cpu_fallback", "low_memory_strict"]
ResumePolicyType = Literal["strict", "allow_fallback", "disabled"]
BudgetExhaustionPolicyType = Literal["checkpoint_and_stop", "fail_hard"]
HumanApprovalMode = Literal[
    "required_for_restricted_actions",
    "always_require_generation_approval",
    "autonomous_unrestricted_dev_only",
]


class TargetDatasetSpec(BaseModel):
    """Explicit target dataset, benchmark role, track, and split configuration."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str = Field(..., min_length=1)
    target_role: TargetRoleType
    evaluation_track: EvaluationTrackType
    split_protocol: SplitProtocolType = "mutation_order"
    max_library_size: int = Field(25000, ge=20)


class OptimizationSubsystemSpec(BaseModel):
    """Coordinated MOEI, RLAE, SEM, SI, UCAL, and DecisionRouter subsystem parameters."""

    model_config = ConfigDict(extra="forbid")

    moei_enabled: bool = True
    rlae_controller: RLControllerName = "dqn"
    semantic_memory_mode: SemanticMemoryModeType = "enabled"
    structural_intelligence_mode: StructuralModeType = "full_si"
    ucal_enabled: bool = True
    acquisition_strategy: AcquisitionStrategyName = "hybrid_ucal"
    calibration_method: CalibrationMethodType = "split_conformal"
    diversity_weight: float = Field(0.25, ge=0.0, le=1.0)
    population_size: int = Field(20, ge=4, le=500)
    max_generations: int = Field(9, ge=1, le=200)
    router_mode: RouterModeType = "enabled"
    disable_hard_biological_constraints: bool = False


class BudgetAndStoppingSpec(BaseModel):
    """Explicit evaluation, compute, wall-time, memory, and exhaustion stopping bounds."""

    model_config = ConfigDict(extra="forbid")

    unique_candidates: int = Field(..., ge=4, le=100000)
    max_compute_units: Optional[float] = Field(None, gt=0.0)
    max_wall_time_sec: Optional[float] = Field(None, gt=0.0)
    max_memory_gb: Optional[float] = Field(None, gt=0.0)
    max_gpu_memory_gb: Optional[float] = Field(None, gt=0.0)
    on_budget_exhaustion: BudgetExhaustionPolicyType = "checkpoint_and_stop"
    require_explicit_resource_limits: bool = False
    stagnation_patience: Optional[int] = Field(None, ge=1)
    enforce_exact_cache: bool = True


class ExecutionAndOversightSpec(BaseModel):
    """Runtime execution profile, persistence/recovery rules, and human oversight policy."""

    model_config = ConfigDict(extra="forbid")

    execution_profile: ExecutionProfileName = "gpu_full"
    checkpointing_enabled: bool = True
    checkpoint_every_n_gens: int = Field(1, ge=1)
    resume_policy: ResumePolicyType = "strict"
    strict_persistence: bool = False
    allow_surrogate_fallback: bool = True
    human_approval_mode: HumanApprovalMode = "required_for_restricted_actions"
    persist_sqlite_memory: bool = True
    output_dir: str = Field(..., min_length=1)


class ExperimentSpec(BaseModel):
    """Frozen, cryptographically hashable Phase 17/18 experiment specification."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "17.1.0"
    experiment_name: str = Field(..., min_length=1)
    protocol_version: str = "17.1"
    seed: int = Field(..., ge=0)
    target: TargetDatasetSpec
    optimization: OptimizationSubsystemSpec
    budget: BudgetAndStoppingSpec
    execution: ExecutionAndOversightSpec
    metadata: Dict[str, Any] = Field(default_factory=dict)

    def compute_spec_sha256(self) -> str:
        """Computes canonical SHA-256 digest over the complete specification."""
        return compute_canonical_sha256(self.model_dump(mode="json"))
