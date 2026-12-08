# Phase 17 Close-Out — Audit 1: Canonical Recovery & Ledger Integrity

## 1. Summary Verdict: **PASS (`18/18` Configurations, `9/9` Canonical SHA-256 Hashes Identical)**

- **Canonical State Serializer**: [`src/evanthea/workbench/state/canonical_state.py`](../../src/evanthea/workbench/state/canonical_state.py) (`CanonicalExperimentState`, `CanonicalStateHashes`).
- **Direct Evaluation Event Ledger**: [`src/evanthea/workbench/resources/compute_manager.py`](../../src/evanthea/workbench/resources/compute_manager.py) (`EvaluationLedgerEvent` capturing `submission_id`, `evaluation_request_id`, `candidate_id`, `cache_key`, `evaluation_attempt`, `evaluation_status`, `result_id`).
- **Empirical Verification**: Across all `18` paired interrupted-at-Gen-4 vs uninterrupted runs (`GFP`, `GB1`, frozen `YAP1` × 2 tracks × 3 seeds = `180` unique candidates each):
  - `18/18` achieved `0` post-resume duplicate evaluations.
  - `18/18` achieved `|ΔHV| = 0.000000000`.
  - `18/18` achieved bitwise-exact parity across all **9** separate SHA-256 digests (`complete_candidate_dossier_sha256`, `population_sha256`, `pareto_archive_sha256`, `lineage_sha256`, `memory_state_sha256`, `evaluation_ledger_sha256`, `acquisition_history_sha256`, `checkpoint_envelope_sha256`, `final_experiment_state_sha256`).

## 2. Artifacts
- Matrix: [`recovery_integrity_matrix.csv`](recovery_integrity_matrix.csv)
- Hash Manifest: [`recovery_hash_manifest.json`](recovery_hash_manifest.json)
