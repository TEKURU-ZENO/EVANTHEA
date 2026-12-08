# Pre-Phase 17 Shared Execution & State Audit (`P17-D`)

## 1. Inventory of Existing Persistence, Caching & State Components

| Component | Location | Mechanism | Reusable for AEW? | Limitation Addressed in `17.6` |
|---|---|---|---|---|
| `EmbeddingCache` | `data/cache.py` | SQLite WAL + HDF5 gzip | **Yes** | Embeddings only; does not persist experiment run state |
| `PersistentMemoryStore` | `memory/storage.py` | SQLite WAL (`variants`, `evaluations`, `lineage_edges`, `structural_evaluations`) | **Yes** | Persists candidate records & lineage DAG, not RL/scheduler/RNG state |
| `EvolutionOrchestrator` checkpoint | `orchestrator.py` (`save_checkpoint`, `from_checkpoint`) | Single JSON Markov snapshot | **Pattern Reused** | Covers Phase 8 loop only, non-atomic write (not `.tmp` -> rename) |
| `TypedMultiObjectiveEvaluator` cache | `optimization/objectives/evaluator.py` | `_local_cache` + `EvolutionaryMemory` lookup | **Yes** | In-memory cache cleared across processes without snapshot |
| `AdaptiveEvaluationScheduler` | `active_learning/scheduler.py` | `evaluated_hashes: Set[str]` + `EvaluationCostTracker` | **Canonical Ledger** | Needs `to_state_dict()` / `from_state_dict()` serialization for restart idempotency |
| `EvolutionaryStrategyEnv` | `rl/evolution_env/env.py` | In-memory population, `discovered`, RNG, `archive_mgr`, RL history | **Extended** | Requires explicit state snapshot & deterministic restoration (`export_state` / `restore_state`) |
| `ActiveLearningAcquisitionEngine` | `active_learning/acquisition_engine.py` | Immutable `decisions` list + `outcomes` list + `_decision_by_hash` | **Extended** | Needs append-only/snapshot persistence so interrupted decisions never lose provenance or duplicate post-evals |

## 2. Canonical Reuse Decisions
1. **No duplicate cache**: `compute_sequence_hash(seq)` + `AdaptiveEvaluationScheduler.evaluated_hashes` + `PersistentMemoryStore` (optional SQLite) + `env.discovered` form one deduplication authority.
2. **Atomic Checkpoint Protocol**: All Phase 17 snapshots write to `<checkpoint>.tmp` with embedded canonical SHA-256 digest (`compute_canonical_sha256` reused from `prospective.py`), `flush()` + `os.fsync()`, and atomic `os.replace()`.
3. **Crash Recovery Guarantee**: If an evaluation interrupted mid-generation before checkpoint commit, `RecoverManager` inspects partial generation logs / SQLite journal, rolls back uncommitted partial batch or marks only verified hashes complete, and resumes without double-counting `unique_candidates_evaluated`.
