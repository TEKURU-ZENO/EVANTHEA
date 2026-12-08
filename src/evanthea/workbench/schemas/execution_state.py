"""Phase 17.5–17.9 Close-Out Hardened Execution State, Ledger, Interval, Oversight & Dossier Schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field

from evanthea.active_learning.acquisition_engine import AcquisitionDecisionRecord, PostEvaluationOutcome
from evanthea.workbench.schemas.lifecycle import ExperimentLifecycleState, LifecycleTransitionEvent

InterventionActionType = Literal[
    "PAUSE",
    "RESUME",
    "ABORT",
    "APPROVE",
    "REJECT",
    "REVOKE",
    "OVERRIDE_STRATEGY",
]

EvaluationEventStatus = Literal[
    "EVALUATED_NOVEL",
    "DUPLICATE_SUBMISSION",
    "DUPLICATE_EVALUATION_REQUEST",
    "CACHE_HIT",
    "REPEATED_LEGITIMATE_EVALUATION",
    "FAILED_EVALUATION",
    "RETRY_ATTEMPT",
]

CalibrationStatusType = Literal[
    "CALIBRATED",
    "UNCALIBRATED",
    "INSUFFICIENT_DATA",
    "UNAVAILABLE",
]

PortfolioSelectionRole = Literal[
    "pareto_anchor_function",
    "pareto_anchor_structure",
    "pareto_anchor_plausibility",
    "pareto_anchor_novelty",
    "pareto_crowding_representative",
    "dominated_supplement",
]


class EvaluationLedgerEvent(BaseModel):
    """Explicit evaluation submission/request event distinguishing duplicates, cache hits, retries & failures."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    submission_id: str
    evaluation_request_id: str
    candidate_id: str
    cache_key: str
    evaluation_attempt: int = Field(1, ge=1)
    evaluation_status: EvaluationEventStatus
    result_id: str
    generation: int = 0
    compute_units_delta: float = 0.0


class DossierPredictionInterval(BaseModel):
    """Explicitly typed predictive interval separating calibrated intervals from uncalibrated dispersion."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    lower_bound: Optional[float]
    upper_bound: Optional[float]
    confidence_level: float = 0.90
    calibration_status: CalibrationStatusType
    calibration_method: str
    calibration_dataset: Optional[str] = None
    model_version: str = "phase16_committee_v1"
    provenance: str


class CandidateObjectiveRankings(BaseModel):
    """Separate multi-objective rankings preventing single-objective collapse in candidate dossiers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    pareto_front_rank: int
    predicted_function_rank: int
    structural_plausibility_rank: Optional[int] = None
    sequence_plausibility_rank: int
    uncertainty_adjusted_priority_rank: int
    feasibility_rank: int


class SerializedIndividualRecord(BaseModel):
    """JSON-safe persistent snapshot of an evaluated or proposed Individual."""

    model_config = ConfigDict(extra="forbid")

    variant_id: str
    protein_id: str
    sequence: str
    sequence_hash: str
    mutations: List[Dict[str, Any]]
    generation: int
    parent_ids: List[str]
    origin: str = "workbench"
    fitness_values: Dict[str, Optional[float]] = Field(default_factory=dict)
    objectives_vector: Optional[List[Optional[float]]] = None
    is_evaluated: bool = True
    is_feasible: bool = True
    feasibility_violations: List[str] = Field(default_factory=list)
    rank: Optional[int] = None
    crowding_distance: Optional[float] = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GenerationBatchRecord(BaseModel):
    """Ordered generation evaluation log enabling zero-recompute SEM/SI/AL-memory replay on resume."""

    model_config = ConfigDict(extra="forbid")

    generation: int
    budget_used: int
    evaluated_hashes: List[str]
    population_hashes: List[str] = Field(default_factory=list)
    archive_hashes: List[str]
    curr_hv: float


class ResourceSnapshot(BaseModel):
    """Point-in-time host & process compute telemetry."""

    model_config = ConfigDict(extra="forbid")

    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    cpu_logical_cores: int
    ram_total_gb: float
    ram_avail_gb: float
    ram_used_gb: float = 0.0
    disk_free_gb: float
    gpu_available: bool
    gpu_allocated_mb: float
    gpu_peak_allocated_mb: float = 0.0
    active_profile: str
    degraded_mode: bool = False
    warnings: List[str] = Field(default_factory=list)


class HumanInterventionEvent(BaseModel):
    """Immutable audit record of human oversight, pause/resume/abort/revoke, or strategy override."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    action: InterventionActionType
    actor: str = "human_operator"
    generation: int = 0
    reason: str
    parameters: Dict[str, Any] = Field(default_factory=dict)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ApprovalRequest(BaseModel):
    """Experiment- and spec-hash-bound approval checkpoint for restricted operations."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    experiment_id: str = ""
    bound_spec_sha256: str = ""
    approval_scope: str = "single_operation"
    restricted_operation: str
    reason: str
    generation: int = 0
    status: Literal["PENDING", "APPROVED", "REJECTED", "REVOKED"] = "PENDING"
    approved_by: Optional[str] = None
    decided_at_utc: Optional[str] = None
    revoked_reason: Optional[str] = None


class GenerationTelemetrySnapshot(BaseModel):
    """Per-generation live observability record emitted by ExperimentMonitor."""

    model_config = ConfigDict(extra="forbid")

    generation: int
    unique_evaluations: int
    cache_hits: int
    compute_units_total: float
    hypervolume: float
    best_hypervolume: float
    hamming_diversity: float
    hard_feasible_rate: float
    rl_action_name: str
    rl_macro_strategy: str
    acquisition_strategy: str
    mean_epistemic_uncertainty: float
    ood_candidate_fraction: float
    structural_coverage_fraction: float
    active_profile: str
    wall_time_elapsed_sec: float


class CheckpointEnvelope(BaseModel):
    """SHA-256 integrity-sealed atomic experiment snapshot."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "17.1.0"
    experiment_id: str
    spec_sha256: str
    lifecycle_state: ExperimentLifecycleState
    generation: int
    seed: int
    unique_evaluations: int
    curr_hv: float
    best_hv: float
    stagnant_gens: int
    curr_div: float
    curr_feas: float
    stopping_reason: str = ""
    action_history: List[int] = Field(default_factory=list)
    rng_states: Dict[str, Any] = Field(default_factory=dict)
    state_engine_state: Dict[str, Any] = Field(default_factory=dict)
    scheduler_state: Dict[str, Any] = Field(default_factory=dict)
    population_hashes: List[str] = Field(default_factory=list)
    population_individuals: List[SerializedIndividualRecord] = Field(default_factory=list)
    archive_hashes: List[str] = Field(default_factory=list)
    archive_individuals: List[SerializedIndividualRecord] = Field(default_factory=list)
    archive_history_hashes: List[List[str]] = Field(default_factory=list)
    discovered_individuals: Dict[str, SerializedIndividualRecord] = Field(default_factory=dict)
    by_id_individuals: Dict[str, SerializedIndividualRecord] = Field(default_factory=dict)
    generation_batches: List[GenerationBatchRecord] = Field(default_factory=list)
    coordination_decisions: List[Dict[str, Any]] = Field(default_factory=list)
    acquisition_decisions: List[AcquisitionDecisionRecord] = Field(default_factory=list)
    acquisition_outcomes: List[PostEvaluationOutcome] = Field(default_factory=list)
    lifecycle_events: List[LifecycleTransitionEvent] = Field(default_factory=list)
    interventions: List[HumanInterventionEvent] = Field(default_factory=list)
    approval_requests: List[ApprovalRequest] = Field(default_factory=list)
    telemetry_history: List[GenerationTelemetrySnapshot] = Field(default_factory=list)
    degraded_events: List[str] = Field(default_factory=list)
    created_at_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    payload_sha256: str = ""


class CandidateDossierRecord(BaseModel):
    """End-to-end provenance dossier preserving Pareto portfolio trade-offs and honest calibration status."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    spec_sha256: str
    target_id: str
    target_role: str
    evaluation_track: str
    dataset_sha256: str = ""
    split_protocol: str = "mutation_order"
    split_manifest_sha256: str = ""
    surrogate_model_id: str = "TabularBootstrapSurrogate_v1"
    portfolio_index: int
    portfolio_role: PortfolioSelectionRole
    rankings: CandidateObjectiveRankings
    variant_id: str
    sequence_hash: str
    canonical_mutations: str
    num_mutations: int
    sequence: str
    generation_discovered: int
    parent_ids: List[str]
    origin_operator: str
    is_hard_feasible: bool
    is_soft_feasible: bool
    feasibility_violations: List[str]
    computational_objectives: Dict[str, float]
    objective_evidence_classes: Dict[str, str]
    structural_source_id: Optional[str] = None
    structural_source_sha256: Optional[str] = None
    structural_evidence_class: str
    structural_metrics: Dict[str, Optional[float]]
    uncertainty_vector: Dict[str, Optional[float]]
    prediction_interval: DossierPredictionInterval
    out_of_distribution: bool
    acquisition_strategy: Optional[str] = None
    acquisition_decision_id: Optional[str] = None
    acquisition_rationale: Optional[str] = None
    evaluation_cost_units: float = 1.0
    experimental_verification_status: Literal["UNMEASURED", "EXACT_MATCH_POSTHOC_VERIFIED"] = "UNMEASURED"
    posthoc_experimental_score: Optional[float] = None
    limitations: List[str] = Field(default_factory=list)

    @property
    def rank(self) -> int:
        """Portfolio display index (1-based)."""
        return self.portfolio_index
