# Pre-Phase 17 Architecture Audit (`P17-A`)

**Baseline Commit**: `80a29cb` (Phase 16 synced on both `master` and `origin/master`, 240/240 tests verified passing)  
**Scope**: All `205` Python modules (`35,560` LOC) across `src/evanthea/`

## 1. Subsystem Ownership & Validation Status

| Subsystem Package | Modules | LOC | Primary Owner Responsibility | Validation Status |
|---|---:|---:|---|---|
| `evanthea` (root) | 7 | 3,747 | Config, exceptions, Phase 8 `EvolutionOrchestrator`, Phase 9.2 `verification`, Phase 9.3 `prospective` | Tested (240-test suite) |
| `data` | 6 | 1,021 | Protein/variant schemas (`Mutation`, `ProteinRecord`, `VariantRecord`), SQLite/HDF5 `EmbeddingCache`, splitting | Tested |
| `protein` | 5 | 918 | Canonical sequence mutation/hashing, ESM-2 LoRA & masked-marginal inference | Tested |
| `mutation` | 7 | 1,293 | BLOSUM62/random/biophysical mutation generators, `ConstraintPipeline`, `CandidateProposalAPI` | Tested |
| `predictors` | 12 | 2,927 | `TabularBootstrapSurrogate`, `PLMClosedLoopSurrogate`, `RidgeFitnessPredictor`, RF/HistGBDT | Tested |
| `evolution` | 14 | 1,876 | `Population`, `Individual`, `LineageTracker`, legacy NSGA-II/GA & `MultiObjectiveEvaluator` | Tested |
| `memory` | 31 | 4,268 | `PersistentMemoryStore` (SQLite WAL), NumPy `VectorIndex`, Phase 12 `SemanticMemoryOrchestrator` | Tested |
| `optimization` | 26 | 3,029 | Phase 13 MOEI (`TypedMultiObjectiveEvaluator`, `BiologicalConstraintEngine`, NSGA-III/SPEA2/MOEA/D) | Tested |
| `rl` | 24 | 4,442 | Phase 4/6 `ProteinDesignEnv` + Phase 14 `EvolutionaryStrategyEnv`, PPO/DQN/SAC/A2C/LinUCB, `HierarchicalRLController` | Tested |
| `structure` | 28 | 4,150 | Phase 7 `StructuralValidator` + Phase 15 `StructureRegistry`, `QCEngine`, NetworkX interactions, OpenMM AMBER14, ensembles | Tested |
| `uncertainty` | 15 | 1,247 | Phase 16 7D uncertainty taxonomy, committee/bootstrap/structural uncertainty, conformal calibration, `MultiSourceUncertaintyAggregator` | Tested |
| `active_learning` | 9 | 1,246 | Phase 16 11 acquisitions, `BatchDiversitySelector`, `AdaptiveEvaluationScheduler`, `ActiveLearningAcquisitionEngine` | Tested |
| `benchmark` | 16 | 4,380 | Phase 10 external runner + Phase 11 `DatasetRegistry`, ProteinGym/FireProtDB adapters, split manifests | Tested |
| `evaluation` | 3 | 405 | Pareto hypervolume and rank metrics | Tested |
| `platform` | 2 | 611 | Static HTML visualization workbench generator (`dashboard.py`) | Tested |

## 2. Structural Integrity Findings
- **Top-Level Import Graph**: `0` strongly connected components (circular import cycles) detected across all `205` `.py` modules.
- **Persistence Engines**: Exactly two SQLite engines exist (`src/evanthea/data/cache.py::EmbeddingCache` and `src/evanthea/memory/storage.py::PersistentMemoryStore`), both configured with `WAL` journaling.
- **Orchestration & Duplication Diagnosis**:
  1. Legacy `EvolutionOrchestrator` (`orchestrator.py`) holds mature Markov JSON checkpoint/restore (`save_checkpoint`, `from_checkpoint`) but executes Phase 8 pipelines rather than Phase 13–16 POMDP/SI/UCAL layers.
  2. `optimization/orchestration.py::_run_single_mo_episode` runs Phase 13 MOEI standalone loops without state serialization.
  3. `rl/evolution_env/env.py::EvolutionaryStrategyEnv` integrates MOEI + RLAE + SEM + SI + UCAL in-episode, **missing** experiment configuration specs, cross-run checkpoint/restore, crash recovery, resource/RAM governance, lifecycle state machine, and human intervention gates.
  4. **Phase 17 Design Decision**: Wrap and extend `EvolutionaryStrategyEnv`, `AdaptiveEvaluationScheduler`, `SemanticMemoryOrchestrator`, `TargetStructuralProfile`, `ActiveLearningAcquisitionEngine`, and `ExactMatchExperimentalEvaluator` inside `evanthea.workbench` without reimplementing any intelligence engine.

See [`PRE_PHASE17_MODULE_INVENTORY.csv`](PRE_PHASE17_MODULE_INVENTORY.csv) for the full 205-module inventory.
