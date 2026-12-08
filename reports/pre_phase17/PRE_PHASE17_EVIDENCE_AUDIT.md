# Pre-Phase 17 Scientific Evidence & Provenance Audit (`P17-B`)

## 1. Cross-Phase Evidence Semantics Inventory
1. **Experimental & Split Verification (`verification.py`, `prospective.py`, `benchmark/`)**:
   - `ExactMatchExperimentalEvaluator`: resolves held-out oracle ground truth **strictly post-hoc** by exact sequence hash or canonical mutation key; returns `None` (`UNMEASURED`) for any novel sequence not present in the assay dataset.
   - `DatasetRegistry` & split manifests: enforce strict development (`GFP`, `GB1`) vs confirmatory frozen (`YAP1`) vs external evaluation (`TEM-1`, `FireProtDB`) boundaries.
2. **Semantic Evolutionary Memory (`memory/semantic/provenance.py`)**:
   - `MemoryEvidenceProvenance` enforces `MemoryEvidenceStatus` (`MEASURED`, `PREDICTED`, `INFERRED`, `PRIOR`, `CONSOLIDATED`) and rejects `held_out_test` contamination and surrogate-labeled `MEASURED` items via Pydantic `@model_validator`.
3. **Multi-Objective Optimization (`optimization/objectives/schemas.py`)**:
   - Every `EvaluatedObjectiveValue` stamps `ObjectiveProvenance` (`evidence_status`, `source_name`, `target_id`, `units`, `model_version`).
4. **Structural Intelligence (`structure/schemas.py`)**:
   - Six-level hierarchy (`EXPERIMENTAL_STRUCTURE`, `PREDICTED_STRUCTURE`, `TEMPLATE_DERIVED`, `COMPUTED_FEATURE`, `INFERRED_FEATURE`, `UNAVAILABLE`). Missing structures or unmapped termini (`FireProtDB_P00720` N/C gaps, missing AFDB) explicitly propagate `None` / `UNAVAILABLE` and separate `bfactor_only` from `plddt`.
5. **Uncertainty & Active Learning (`uncertainty/schemas/uncertainty_record.py`, `active_learning/acquisition_engine.py`)**:
   - Preserves 7 explicit dimensions (`aleatoric`, `epistemic`, `model_disagreement`, `structural_uncertainty`, `distributional_ood`, `data_missingness`, `calibration_uncertainty`), source availability (`available`, `partial`, `unavailable`), and immutable frozen `AcquisitionDecisionRecord` (`model_config = {"frozen": True}`) separated strictly from `PostEvaluationOutcome`.

## 2. End-to-End Provenance Audit Result
- **Boundary Integrity**: Zero path found in Phases 12–16 where oracle test labels leak into RL state, SEM retrieval, conformal calibration (`split_role != "confirmatory_frozen"` enforced in `CalibrationEngine`), or acquisition scores.
- **Gap Closed in Phase 17**: Existing outputs across modules are serialized across heterogeneous dictionaries (`metadata["structural"]`, `info["active_learning_telemetry"]`). Phase 17 introduces a unified typed `ScientificEvidenceEnvelope` and `CandidateDossier` record under [`docs/architecture/evidence_provenance.md`](../../docs/architecture/evidence_provenance.md).
