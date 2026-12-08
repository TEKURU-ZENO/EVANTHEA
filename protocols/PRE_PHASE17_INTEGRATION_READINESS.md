# Pre-Phase 17 Integration Readiness Gate (`P17-H`)

**Status**: `8/8` Workstreams Verified Complete (` master == origin/master @ 80a29cb `)  
**Summary**: Prior to writing `src/evanthea/workbench/`, all eight readiness workstreams completed and froze a single verifiable baseline across EVANTHEA's `205` modules (`35,560` LOC, `0` import cycles, `240` passing tests).

| Workstream | Outcome | Frozen Deliverables |
|---|---|---|
| `P17-A` Architecture Audit | `0` circular import SCCs; unified reuse plan over duplicate orchestrators & counters | [`PRE_PHASE17_ARCHITECTURE_AUDIT.md`](../reports/pre_phase17/PRE_PHASE17_ARCHITECTURE_AUDIT.md), [`PRE_PHASE17_MODULE_INVENTORY.csv`](../reports/pre_phase17/PRE_PHASE17_MODULE_INVENTORY.csv), [`PRE_PHASE17_DEPENDENCY_MAP.md`](../reports/pre_phase17/PRE_PHASE17_DEPENDENCY_MAP.md), [`PRE_PHASE17_TECHNICAL_DEBT.md`](../reports/pre_phase17/PRE_PHASE17_TECHNICAL_DEBT.md) |
| `P17-B` Evidence & Provenance | Strict 6-class taxonomy separating `EXPERIMENTAL_MEASURED` vs computational/`UNMEASURED` | [`PRE_PHASE17_EVIDENCE_AUDIT.md`](../reports/pre_phase17/PRE_PHASE17_EVIDENCE_AUDIT.md), [`evidence_provenance.md`](../docs/architecture/evidence_provenance.md) |
| `P17-C` Interface Contracts | Versioned Pydantic contracts (`schema_version="17.0.0"`) banning unstructured dicts | [`interface_contracts.md`](../docs/architecture/interface_contracts.md) |
| `P17-D` Execution & State | Single deduplicated ledger (`AdaptiveEvaluationScheduler`) + SHA-256 atomic checkpoints | [`EXECUTION_STATE_AUDIT.md`](../reports/pre_phase17/EXECUTION_STATE_AUDIT.md), [`PERSISTENCE_AND_RECOVERY_DESIGN.md`](../reports/pre_phase17/PERSISTENCE_AND_RECOVERY_DESIGN.md) |
| `P17-E` Reproducibility Baseline | `hv_diff = 0.0` across 18 deterministic paired runs (`GFP`, `GB1`, frozen `YAP1`) | [`PRE_PHASE17_REPRODUCIBILITY_REPORT.md`](../reports/pre_phase17/PRE_PHASE17_REPRODUCIBILITY_REPORT.md), [`baseline_execution_metrics.csv`](../reports/pre_phase17/baseline_execution_metrics.csv) |
| `P17-F` Compute Readiness | Profiled `16` CPUs, `24.72 GB` RAM (`0.57–2.42 GB` headroom), `RTX 5050` CUDA & OpenMM `OpenCL` | [`COMPUTE_READINESS_REPORT.md`](../reports/pre_phase17/COMPUTE_READINESS_REPORT.md), [`RESOURCE_LIMITS.yaml`](../configs/workbench/RESOURCE_LIMITS.yaml), [`EXECUTION_PROFILES.yaml`](../configs/workbench/EXECUTION_PROFILES.yaml) |
| `P17-G` Failure Injection Plan | Defined 11 fault-injection tests (`FI-01`..`FI-11`) & state-preservation invariants | [`FAULT_INJECTION_PLAN.md`](../reports/pre_phase17/FAULT_INJECTION_PLAN.md), [`INTEGRATION_TEST_MATRIX.csv`](../reports/pre_phase17/INTEGRATION_TEST_MATRIX.csv) |
| `P17-H` Protocol Freeze | Consolidated Pre-Phase 17 readiness & Phase 17.0 Master Protocol + Blueprint | [`PHASE17_MASTER_PROTOCOL.md`](PHASE17_MASTER_PROTOCOL.md), [`PHASE17_MASTER_BLUEPRINT.md`](PHASE17_MASTER_BLUEPRINT.md) |
