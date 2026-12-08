# EVANTHEA Autonomous Evolutionary Workbench System Architecture (`17.0`)

EVANTHEA's **Autonomous Evolutionary Workbench (`src/evanthea/workbench/`)** coordinates Phases 9–16 through eight decoupled layers without duplicating underlying domain engines:

| Layer | Workbench Modules | Wrapped Existing Subsystems | Primary Responsibility |
|---|---|---|---|
| **1. Experiment Control Plane** | `schemas/`, `configuration/`, `orchestration/` | `BenchmarkDataset`, `DatasetRegistry`, `prospective` hashing | Validated `ExperimentSpec`, dependency resolution, FSM lifecycle, cancellation |
| **2. Evolutionary Execution Engine** | `execution/execution_engine.py`, `execution/evaluation_pipeline.py` | `EvolutionaryStrategyEnv`, `TypedMultiObjectiveEvaluator`, `BiologicalConstraintEngine` | Population creation, biological filtering, blind vs de novo tracks, unified evaluation sequence |
| **3. Intelligence Coordination** | `coordination/intelligence_coordinator.py`, `coordination/decision_router.py` | Phase 12 `SEM`, Phase 13 `MOEI`, Phase 14 `RLAE`, Phase 16 `UCAL` | Typed decision requests, conflict resolution, priority & strategy routing |
| **4. Structural Evaluation** | Wrapped via `EvaluationPipeline` & `StructuralAdapter` | Phase 15 `StructureRegistry`, `QCEngine`, `NetworkX`, `OpenMM`, `Ensembles` | Provenance-typed structural evidence with strict missingness (`UNAVAILABLE`/`None`) |
| **5. Resource & Evaluation Scheduler** | `resources/compute_manager.py`, `resources/resource_monitor.py` | Phase 16 `AdaptiveEvaluationScheduler`, `EvaluationCostTracker` | RAM/VRAM/CPU/GPU allocation, queue deduplication, timeouts, retries, budget caps |
| **6. Persistent Experiment State** | `state/state_manager.py`, `state/checkpoint_manager.py`, `state/recovery_manager.py` | `PersistentMemoryStore`, `EvolutionaryMemory`, `EvolutionaryStrategyEnv` snapshots | Atomic SHA-256 snapshots, interrupted restart without duplicates |
| **7. Scientific Evidence Layer** | `reporting/report_generator.py`, `reporting/candidate_dossier.py` | `ExactMatchExperimentalEvaluator`, `MultiSourceUncertaintyAggregator` | Auditable run reports, multi-modal `CandidateDossier`s, computational vs experimental split |
| **8. Monitoring & Human Oversight** | `monitoring/experiment_monitor.py`, `monitoring/intervention_controller.py` | — | Live telemetry, drift/coverage alerts, approval gates, pause/resume/abort/override audit log |
