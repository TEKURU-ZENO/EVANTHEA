# Pre-Phase 17 Dependency Map (`P17-A`)

## 1. Internal Acyclic Subsystem Layering (Verified: `0` Circular Import SCCs)

```
Layer 0 (Core Schemas & Constants):
  constants, exceptions, config, data/{schemas, provenance, validation, splits, cache}, protein/sequence

Layer 1 (Domain Priors & Persistence):
  protein/language_model, mutation/{constraints, point_mutations, proposals},
  predictors/{features, ridge, closed_loop_plm},
  memory/{schema, storage, vector_index, manager}

Layer 2 (Intelligence Subsystems):
  - evolution/* + optimization/*        (Phase 13 MOEI: TypedMultiObjectiveEvaluator, BiologicalConstraintEngine, Pareto)
  - memory/{semantic, policies}/*       (Phase 12 SEM: SemanticMemoryOrchestrator)
  - structure/*                         (Phase 15 SI: StructureRegistry, QCEngine, interactions, AMBER14, ensembles)
  - uncertainty/*                       (Phase 16: MultiModelCommittee, StructuralUncertaintyEngine, Calibration, Aggregator)
  - active_learning/*                   (Phase 16 UCAL: Acquisitions, BatchDiversitySelector, Scheduler, Engine)

Layer 3 (Execution & Control):
  - rl/*                                (Phase 14 RLAE: EvolutionaryStrategyEnv, Policies, HierarchicalRLController)
  - verification, prospective           (Blind ExactMatchExperimentalEvaluator & SHA-256 Frozen Manifests)
  - benchmark/*                         (DatasetRegistry, ProteinGym/FireProtDB adapters, manifests)
  - platform/*                          (HTML visual dashboard)

Layer 4 (Phase 17 Target Layer):
  - workbench/*                         (AEW: ExperimentSpec, Orchestrator, Coordinator, EvaluationPipeline,
                                         ExperimentStateManager, ComputeResourceManager, Monitor, Oversight, Dossiers)
```

## 2. Optional Dependency Audit (`try/except` Fallbacks Verified)

| Package | Where Optional | Runtime Status (Current Env) | Safe Fallback |
|---|---|---|---|
| `faiss` | `memory/vector_index.py` | `NOT_INSTALLED` | Pure NumPy exact vector cosine / $L_2$ search |
| `statsmodels` | Not required | `NOT_INSTALLED` | `scipy.stats` (`ttest_rel`, `wilcoxon`) + built-in Holm-Bonferroni |
| `psutil` | Not required in core | `NOT_INSTALLED` | `ctypes` `GlobalMemoryStatusEx` (Windows) / `/proc/meminfo` (POSIX) |
| `openmm` / `pdbfixer` | `structure/relaxation.py` | `openmm 8.6.1` (`['Reference', 'CPU', 'OpenCL']`) | Template/network SI without MD when disabled |
| `torch` + `transformers` | `optimization/orchestration.py`, `structure/predictor.py` | `torch 2.11.0+cu128`, `transformers 4.57.6` | `TabularBootstrapSurrogate` prior when offline/CPU-only |
