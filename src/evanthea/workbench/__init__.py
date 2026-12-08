"""Phase 17 Autonomous Evolutionary Workbench (AEW)."""

from evanthea.workbench.configuration import (
    ConfigurationValidationError,
    ExperimentConfigLoader,
    ExperimentConfigValidator,
    ValidationReport,
)
from evanthea.workbench.coordination import (
    CoordinationDecision,
    DecisionRouter,
    IntelligenceCoordinator,
)
from evanthea.workbench.execution import (
    AutonomousExecutionEngine,
    CandidatePipelineAssessment,
    EvaluationPipeline,
    FaultSafeStructuralAdapter,
)
from evanthea.workbench.monitoring import (
    ExperimentMonitor,
    HumanInterventionController,
    RestrictedActionApprovalRequiredError,
)
from evanthea.workbench.orchestration import (
    DependencyOverrides,
    DependencyResolver,
    ExperimentLifecycleManager,
    ExperimentOrchestrator,
    InvalidLifecycleTransitionError,
    ResolvedWorkbenchStack,
)
from evanthea.workbench.reporting import (
    AutonomousExperimentResult,
    CandidateDossierEngine,
    ScientificReportGenerator,
)
from evanthea.workbench.resources import (
    ComputeResourceManager,
    ResourceMonitor,
    probe_system_ram_gb,
)
from evanthea.workbench.schemas import (
    ALLOWED_LIFECYCLE_TRANSITIONS,
    ApprovalRequest,
    BudgetAndStoppingSpec,
    CandidateDossierRecord,
    CheckpointEnvelope,
    ExecutionAndOversightSpec,
    ExperimentLifecycleState,
    ExperimentSpec,
    GenerationBatchRecord,
    GenerationTelemetrySnapshot,
    HumanInterventionEvent,
    LifecycleTransitionEvent,
    OptimizationSubsystemSpec,
    ResourceSnapshot,
    SerializedIndividualRecord,
    TargetDatasetSpec,
)
from evanthea.workbench.state import (
    CheckpointCorruptionError,
    CheckpointManager,
    ExperimentStateManager,
    RecoveryManager,
)

__all__ = [
    "ALLOWED_LIFECYCLE_TRANSITIONS",
    "ApprovalRequest",
    "AutonomousExecutionEngine",
    "AutonomousExperimentResult",
    "BudgetAndStoppingSpec",
    "CandidateDossierEngine",
    "CandidateDossierRecord",
    "CandidatePipelineAssessment",
    "CheckpointCorruptionError",
    "CheckpointEnvelope",
    "CheckpointManager",
    "ComputeResourceManager",
    "ConfigurationValidationError",
    "CoordinationDecision",
    "DecisionRouter",
    "DependencyOverrides",
    "DependencyResolver",
    "EvaluationPipeline",
    "ExecutionAndOversightSpec",
    "ExperimentConfigLoader",
    "ExperimentConfigValidator",
    "ExperimentLifecycleManager",
    "ExperimentLifecycleState",
    "ExperimentMonitor",
    "ExperimentOrchestrator",
    "ExperimentSpec",
    "ExperimentStateManager",
    "FaultSafeStructuralAdapter",
    "GenerationBatchRecord",
    "GenerationTelemetrySnapshot",
    "HumanInterventionController",
    "HumanInterventionEvent",
    "IntelligenceCoordinator",
    "InvalidLifecycleTransitionError",
    "LifecycleTransitionEvent",
    "OptimizationSubsystemSpec",
    "RecoveryManager",
    "ResolvedWorkbenchStack",
    "ResourceMonitor",
    "ResourceSnapshot",
    "RestrictedActionApprovalRequiredError",
    "ScientificReportGenerator",
    "SerializedIndividualRecord",
    "TargetDatasetSpec",
    "ValidationReport",
    "probe_system_ram_gb",
]
