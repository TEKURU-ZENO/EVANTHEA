# Pre-Phase 17 Persistence & Recovery Design (`P17-D`)

## 1. Versioned Checkpoint Envelope (`v1`)
Every generation checkpoint and pause/interrupt snapshot saved by `ExperimentStateManager` / `CheckpointManager` conforms to an atomic JSON envelope:
- `schema_version`: `"17.0.0"`
- `experiment_id`: deterministic/run UUID string
- `spec_sha256`: canonical SHA-256 of frozen `ExperimentSpec` (reusing `compute_canonical_sha256`)
- `lifecycle_state`: `ExperimentLifecycleState` (`CREATED`, `VALIDATED`, `INITIALIZING`, `READY`, `RUNNING`, `PAUSED`, `RESUMING`, `COMPLETED`, `FAILED`, `CANCELLED`)
- `generation`: completed generation index
- `rng_states`: NumPy `bit_generator.state` for environment, acquisition engine, and SEM
- `scheduler_state`: `AdaptiveEvaluationScheduler` (`evaluated_hashes`, `EvaluationCostTracker` counters, `StoppingController` limits)
- `population_state`: serialized individuals (variants, fitness values, normalized vectors, feasibility flags, provenance metadata)
- `discovered_archive_hashes`: serialized discovered map preserving exact cache without re-querying oracle/surrogate
- `archive_state`: current Pareto front hashes and HV trajectory
- `acquisition_records`: frozen `AcquisitionDecisionRecord` & `PostEvaluationOutcome` lists
- `intervention_log`: audit trail of `HumanInterventionEvent` records
- `payload_sha256`: SHA-256 integrity seal over payload

## 2. Crash Consistency & Corruption Rejection
1. Writing uses write-temp -> compute SHA-256 -> fsync -> atomic `os.replace()` + rotating backup (`checkpoint_latest.json`, `checkpoint_prev.json`).
2. `RecoveryManager.load_and_verify()` validates `payload_sha256` and checks `spec_sha256` matches the supplied `ExperimentSpec`. Corrupted primary checkpoints automatically fall back to `checkpoint_prev.json` (logging an explicit `RECOVERY_FALLBACK` event); if both fail integrity checks, transition strictly to `FAILED` with explicit `CheckpointCorruptionError` (never silently starting fresh under the same `experiment_id`).
3. Already evaluated `sequence_hash` entries present in `scheduler_state.evaluated_hashes` are treated idempotently on restart: `unique_candidates_evaluated` never increments twice for previously completed hashes.
