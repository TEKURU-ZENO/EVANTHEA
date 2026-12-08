# Phase 17 Master Blueprint: Autonomous Evolutionary Workbench (`17.0–17.11`)

**Linked Protocol**: [`PHASE17_MASTER_PROTOCOL.md`](PHASE17_MASTER_PROTOCOL.md)  
**Prerequisite Audit**: [`PRE_PHASE17_INTEGRATION_READINESS.md`](PRE_PHASE17_INTEGRATION_READINESS.md)

## 1. Reconciled Package Structure (`src/evanthea/workbench/`)

```text
src/evanthea/workbench/
├── __init__.py
├── schemas/
│   ├── __init__.py
│   ├── experiment_spec.py          # ExperimentSpec, TargetConfig, BudgetSpec, OversightPolicy (schema_version="17.0.0")
│   ├── execution_state.py          # PopulationStateSnapshot, CheckpointEnvelope, HumanInterventionEvent, ResourceSnapshot
│   └── lifecycle.py                # ExperimentLifecycleState FSM & LifecycleTransitionEvent
├── configuration/
│   ├── __init__.py
│   ├── config_loader.py            # YAML/JSON/dict loader + canonical SHA-256 spec hash
│   └── config_validator.py         # Strict scientific consistency, split boundary & resource-profile validation
├── orchestration/
│   ├── __init__.py
│   ├── lifecycle_manager.py        # Allowed FSM transition guards + event history
│   ├── dependency_resolver.py      # Registry/surrogate/ESM2/structural/SEM/UCAL/RLAE dependency wiring
│   └── experiment_orchestrator.py  # ExperimentOrchestrator (run, pause, resume, abort, fault handling)
├── coordination/
│   ├── __init__.py
│   ├── decision_router.py          # Evidence-aware MOEI/RLAE/SEM/SI/UCAL coordination & conflict resolution
│   └── intelligence_coordinator.py # Unified IntelligenceCoordinator emitting typed CoordinationDecision
├── execution/
│   ├── __init__.py
│   ├── evaluation_pipeline.py      # 8-stage evaluation pipeline preserving EvidenceClass & missingness
│   └── execution_engine.py         # Stateful evolutionary execution wrapping EvolutionaryStrategyEnv + state IO
├── state/
│   ├── __init__.py
│   ├── checkpoint_manager.py       # Atomic .tmp -> fsync -> os.replace + SHA-256 verification + backup
│   ├── recovery_manager.py         # Resumption verification, corruption fallback, duplicate prevention
│   └── state_manager.py            # Unified ExperimentStateManager coordinating checkpoints + recovery
├── resources/
│   ├── __init__.py
│   ├── resource_monitor.py         # Cross-platform RAM/VRAM/disk/CPU probe (no hard psutil dependency)
│   └── compute_manager.py          # Reuses AdaptiveEvaluationScheduler & EvaluationCostTracker + timeout/retry/OOM fallback
├── monitoring/
│   ├── __init__.py
│   ├── experiment_monitor.py       # Live generation telemetry, calibration/uncertainty drift, structural coverage
│   └── intervention_controller.py  # Human approval gates, pause/resume/abort/strategy override + immutable audit log
├── reporting/
│   ├── __init__.py
│   ├── candidate_dossier.py        # Multi-modal CandidateDossierBuilder separating predicted vs UNMEASURED
│   └── report_generator.py         # Reproducible JSON/CSV/Markdown ScientificReportGenerator
└── benchmarks.py                   # Phase 17 W0–W5 matched-budget integration, ablation, recovery & fault benchmarks
```

## 2. Key Architectural Contracts
1. **Zero Duplicate Intelligence**: Every subsystem (`MOEI`, `RLAE`, `SEM`, `SI`, `UCAL`) is invoked through its verified Phase 12–16 class — never reimplemented.
2. **State Symmetry (`EvolutionaryStrategyEnv` <-> `ExperimentStateManager`)**: Interrupting an autonomous experiment at any generation `g` serializes RNG bit-generator state, `evaluated_hashes`, `EvaluationCostTracker`, `Population`, `ParetoArchiveManager`, SEM stats, and `AcquisitionDecisionRecord` logs so resuming produces exact HV & evaluation parity.
3. **Observability & Safety**: Restricted actions (`confirmatory_frozen` unlock, budget cap override, strict-constraint disable) block cleanly unless a signed `ApprovalDecision` is supplied via `HumanInterventionController`.
