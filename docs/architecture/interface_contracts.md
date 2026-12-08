# EVANTHEA Cross-Subsystem Interface Contracts & Schema Versioning (`P17-C`)

## 1. Typed Contract Matrix (No Unstructured Inter-Subsystem Dictionaries)

| Contract Boundary | Canonical Producer -> Consumer | Versioned Typed Schema | Validation & Failure Semantics |
|---|---|---|---|
| **Experiment Config** | `config_loader` -> `ExperimentOrchestrator` | `ExperimentSpec` (`pydantic.BaseModel`, `schema_version="17.0.0"`) | Strict schema validation (`extra="forbid"`); computes `spec_sha256`; no silent defaults for seed, track, target, or budget |
| **Sequence & Variant** | `data` / `mutation` -> All subsystems | `ProteinRecord`, `VariantRecord`, `Mutation`, `Individual` | Canonical uppercase 20-AA validation; `compute_sequence_hash` key invariant |
| **Population & Lineage** | `EvolutionaryStrategyEnv` -> `StateManager` / `DossierEngine` | `Population`, `LineageTracker`, `PopulationStateSnapshot` | Preserves parent DAG, generation indices, and unique `sequence_hash` set |
| **Multi-Objective Fitness** | `TypedMultiObjectiveEvaluator` -> `IntelligenceCoordinator` / `EvaluationPipeline` | `ObjectiveSpec`, `EvaluatedObjectiveValue`, `ObjectiveVectorResult` | Exact cache deduplication; preserves direction, units, and `ObjectiveProvenance` |
| **Structural Evaluation** | `TargetStructuralProfile` / `StructuralObjectiveAdapter` -> `EvaluationPipeline` | `StructuralObjectiveBundle`, `StructuralQCReport` | Explicit `None` + `UNAVAILABLE` on missing/rejected structures or unmapped termini |
| **Uncertainty Quantification** | `MultiSourceUncertaintyAggregator` + `CalibrationEngine` -> `EvaluationPipeline` / `UCAL` | `MultiSourceUncertaintyReport`, `PredictionInterval` | Enforces 7 explicit uncertainty keys; rejects confirmatory label fitting (`ValueError`) |
| **Active Acquisition** | `ActiveLearningAcquisitionEngine` -> `EvaluationPipeline` / `RLAE` | Frozen `AcquisitionDecisionRecord` + `PostEvaluationOutcome` | `frozen=True` immutability guard prevents hindsight leakage before evaluation |
| **Semantic Memory** | `SemanticMemoryOrchestrator` / `ActiveLearningMemoryBridge` -> `IntelligenceCoordinator` | `MemoryEvidenceProvenance`, `MemoryRetrievalResult`, typed telemetry payload | Rejects `held_out_test` entries; temporal ordering preserved |
| **RL Strategy Action** | `BaseStrategyPolicy` / `HierarchicalRLController` -> `IntelligenceCoordinator` / `Env` | `EvolutionaryAction` + `ConstraintSafeActionExecutor` | Action bounds clamped safely against biological constraints |
| **Evaluation Budget & Compute** | `ComputeResourceManager` -> All Execution Steps | `AdaptiveEvaluationScheduler`, `EvaluationCostTracker`, `ResourceSnapshot` | Single source of truth for `unique_candidates_evaluated` & `compute_units_total` |
| **Lifecycle & Oversight** | `ExperimentOrchestrator` <-> `ExperimentMonitor` / `HumanInterventionController` | `ExperimentLifecycleState`, `HumanInterventionEvent`, `ApprovalRequest` | Restricted actions require explicit approval token; every intervention logged |

## 2. Schema Versioning Policy
- All persisted YAML/JSON payloads under `evanthea.workbench` embed `schema_version` (`MAJOR.MINOR.PATCH`).
- `MAJOR` bump: incompatible schema structure (rejected cleanly by `ExperimentConfigValidator` & `RecoveryManager`).
- `MINOR` bump: additive backwards-compatible optional fields.
- `PATCH` bump: bug/constraint refinement preserving serialization compatibility.
