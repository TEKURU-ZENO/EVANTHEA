# Phase 17 Close-Out — Audit 3: 12-Dimension Scientific Provenance Completeness

## 1. Summary Verdict: **PASS (`0` Production Defects; `6/6` Injected Negative Controls Caught)**

- **Auditor**: [`src/evanthea/workbench/reporting/provenance_auditor.py`](../../src/evanthea/workbench/reporting/provenance_auditor.py) (`ScientificProvenanceAuditor`).
- **12 Audited Dimensions**: `sequence`, `dataset`, `split`, `model`, `training`, `prediction`, `structure` (6 Phase 15 classes), `uncertainty` (7D), `calibration`, `acquisition`, `evaluation`, `lineage`.
- **Legitimate Unavailable vs Defect Separation**: Confirmed `si_mode='none'` and `ucal_enabled=False` classify `LEGITIMATE_UNAVAILABLE` with `0` false defects, while `6` synthetic tampering controls (`SYNTH-DEF-01..06`) are caught with `100%` sensitivity (`INCOMPLETE_DEFECT` / `INVALID_DEFECT`).

## 2. Artifacts
- Completeness Table: [`provenance_completeness.csv`](provenance_completeness.csv)
- Negative-Control Defect Registry: [`provenance_failure_registry.csv`](provenance_failure_registry.csv)
