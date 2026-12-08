# EVANTHEA Experiment Execution Lifecycle & Resource Accounting (`P17-D / 17.2`)

## 1. Finite State Machine (`ExperimentLifecycleState`)

```
CREATED ──(validate spec)──> VALIDATED ──(init models/datasets)──> INITIALIZING ──> READY
   │                              │                                      │            │
   └──(invalid)──> FAILED         └──(invalid)──> FAILED                 └(init err)─>┘
                                                                                      │
                    ┌─────────────────────────────────────────────────────────────────┘
                    ▼
                 RUNNING ──(pause / approval wait)──> PAUSED ──(resume + verify ckpt)──> RESUMING ──> RUNNING
                    │                                    │                                   │
                    ├──(budget / convergence / max_gen)──┼───────────────────────────────────┴──> COMPLETED
                    ├──(human abort / unapproved)────────┼──> CANCELLED
                    └──(unrecoverable exception)─────────┴──> FAILED
```

Every state transition appends an immutable `LifecycleTransitionEvent` (`timestamp_utc`, `from_state`, `to_state`, `reason`, `generation`, `unique_evaluations`).

## 2. Canonical Resource Accounting Contract (`P17-D`)
1. **Unique Evaluation Counter (`unique_candidates_evaluated`)**: Increments ONLY on the first evaluation of a unique canonical `sequence_hash`. Exact cache hits increment `exact_cache_hits` (`cost = 0.05` units) and NEVER count as duplicate evaluations.
2. **Separated Subsystem Call Ledgers**: `surrogate_calls`, `plm_calls`, `structural_calls`, `openmm_calls`, and `failed_evaluations` are tracked orthogonally inside `EvaluationCostTracker` so no optimization policy hides compute inside precomputations.
3. **Checkpoint Idempotency**: Restoring a checkpoint restores `evaluated_hashes`, `EvaluationCostTracker`, RNG states, population, Pareto archive, and `AcquisitionDecisionRecord` logs so resumed runs neither duplicate evaluations nor corrupt provenance.
