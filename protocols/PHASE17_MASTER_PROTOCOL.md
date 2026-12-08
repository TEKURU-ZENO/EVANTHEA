# Phase 17 Master Protocol: Autonomous Evolutionary Workbench (AEW)

**Milestone**: Phase 17 (`17.0–17.11`)  
**Prerequisite Baseline**: Pre-Phase 17 Readiness Complete ([`PRE_PHASE17_INTEGRATION_READINESS.md`](PRE_PHASE17_INTEGRATION_READINESS.md)), Commit `80a29cb`, `240/240` passing tests  
**Status**: Complete (`17.0–17.11` Executed, Verified, `18/18` DoD Gates Satisfied, `246/246` Tests Passed)

---

## 1. Central Research Question
Can an integrated autonomous computational system coordinate multi-objective protein evolution (`MOEI`), reinforcement learning (`RLAE`), semantic evolutionary memory (`SEM`), structural intelligence (`SI`), and uncertainty-aware active learning (`UCAL`) to configure, execute, monitor, and recover reproducible computational protein-evolution experiments under constrained compute budgets without manual subsystem coordination?

## 2. Formal Definition of Autonomy & Human Oversight Policy (`17.0.1`)

EVANTHEA's workbench enforces an explicit distinction between **autonomous computational decisions** and **human-gated restricted actions**:

| Decision Class | Permitted Autonomous Decisions | Human Approval / Restricted Boundary |
|---|---|---|
| **Routine Evolution Execution** | Candidate mutation generation, biological constraint enforcement, surrogate & committee scoring, structural evidence evaluation (when enabled), UCAL batch ranking, RLAE operator selection, SEM memory updates, checkpoint writing, GPU->CPU fallback on transient OOM | **Restricted (`approval_required=True`)**: Modifying locked `confirmatory_frozen` data roles, changing frozen `spec_sha256` mid-run, disabling biological safety hard constraints, overwriting existing verified checkpoints without reset authorization, exporting external wet-lab synthesis orders (`Phase 19+`), exceeding declared hard budget caps |
| **Intervention Semantics** | Automatic graceful pause/degrade on RAM starvation or unrecoverable budget exhaustion | Every manual `PAUSE`, `RESUME`, `ABORT`, `APPROVE`, or `OVERRIDE_STRATEGY` records an immutable `HumanInterventionEvent` with actor, timestamp, rationale, and target generation — never mutating prior records silently |

## 3. Lifecycle State Machine & Persistence Contract (`17.0.2`)
- **States**: `CREATED -> VALIDATED -> INITIALIZING -> READY -> RUNNING <-> PAUSED -> RESUMING -> RUNNING -> COMPLETED | FAILED | CANCELLED`
- **Resumption Invariant**: Every generation snapshot is SHA-256 sealed and atomically swapped (`os.replace`). Resuming from interruption MUST restore exact RNG state, population, archive, `evaluated_hashes`, and `EvaluationCostTracker` without incrementing `unique_candidates_evaluated` for already completed hashes.
- **No Unstructured Confirmatory Claims**: `ExactMatchExperimentalEvaluator` ground-truth remains strictly `"UNMEASURED"` (`None`) during autonomous evolution; computational rankings NEVER claim wet-lab confirmation.

## 4. Hypotheses & Controlled Experimental Design (`17.0.3`)
- **Systems Hypotheses (`H1–H7`)**:
  - `H1`: Unified orchestration lowers failed/incomplete experiment executions vs ad-hoc script stitching.
  - `H2`: Coordinated MOEI+RLAE+SEM+SI+UCAL outperforms isolated subsystems under matched `N_eval = 180`.
  - `H3`: UCAL-guided coordination improves HV/information gain per compute unit.
  - `H4`: Atomic persistent checkpoints recover interrupted runs with `0` duplicate evaluations and exact HV parity (`diff < 1e-9`).
  - `H5`: `ComputeResourceManager` reduces peak overhead and honors resource limits cleanly.
  - `H6`: `ScientificReportGenerator` & `CandidateDossierEngine` yield `100%` provenance traceability.
  - `H7`: `HumanInterventionController` cleanly pauses, overrides strategy, resumes, or cancels while preserving audit consistency.
- **Scientific Optimization Hypothesis (`H8`)**: Full integrated AEW produces higher quality/diversity/feasibility Pareto fronts than isolated Phase 13/14/15/16 baselines across `GFP` (dev), `GB1` (dev), frozen `YAP1` (confirmatory zero-shot — **never tuned upon**), and `TEM-1` (external).
- **Separate Tracks**: `blind_library_screening` vs `unconstrained_de_novo`, 20 paired seeds (`42..365`), `N_eval = 180`, Holm-Bonferroni corrected paired statistics + fault-injection suite (`FI-01`..`FI-11`).

---

## 5. Phase 17 Definition of Done (`18/18` Satisfied)

- [x] Research protocol and autonomy boundaries frozen (`PHASE17_MASTER_PROTOCOL.md`)
- [x] Typed versioned `ExperimentSpec` schema implemented (`workbench/schemas/`)
- [x] Configuration loading and strict validation implemented (`workbench/configuration/`)
- [x] Experiment finite-state lifecycle manager implemented (`workbench/orchestration/`)
- [x] Central `ExperimentOrchestrator` & dependency resolver implemented
- [x] Coordinated MOEI/RLAE/SEM/SI/UCAL decision router implemented (`workbench/coordination/`)
- [x] Unified `EvaluationPipeline` & execution engine implemented (`workbench/execution/`)
- [x] End-to-end `ScientificEvidenceEnvelope` provenance preserved across all layers
- [x] Persistent `ExperimentStateManager` & atomic `CheckpointManager` implemented (`workbench/state/`)
- [x] Interrupted checkpoint & crash `RecoveryManager` validated with exact parity
- [x] Duplicate sequence evaluation prevention (`0` double-counted hashes) validated
- [x] `ComputeResourceManager` reusing `AdaptiveEvaluationScheduler` implemented (`workbench/resources/`)
- [x] Compute/unique-evaluation budget enforcement & GPU->CPU fallback validated
- [x] `ExperimentMonitor` & `HumanInterventionController` (pause/resume/abort/override/approval) implemented (`workbench/monitoring/`)
- [x] `ScientificReportGenerator` & `CandidateDossierEngine` implemented (`workbench/reporting/`)
- [x] End-to-end benchmark & subsystem ablations (`W0–W5`) completed across dev/confirmatory/external targets
- [x] Fault-injection suite (`FI-01`..`FI-11`) & clean-checkout reproduction completed
- [x] Full test suite passes and `phase17_final_report.md` committed
