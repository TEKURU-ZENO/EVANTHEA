# EVANTHEA End-to-End Scientific Evidence & Provenance Contract (`P17-B`)

## 1. Mandatory Six-Class Evidence Treatment Contract

| Evidence Class | Canonical Meaning | Required Metadata Fields | Forbidden Misrepresentation |
|---|---|---|---|
| `EXPERIMENTAL_MEASURED` | Wet-lab measurement from verified dataset split or exact post-hoc match | `dataset_id`, `dataset_sha256`, `split_role`, `assay_name`, `units`, `score_column` | Never populated during search from test oracle; never tagged from surrogate output |
| `MODEL_PREDICTION` | Supervised ML / PLM surrogate or ensemble prediction | `model_name`, `model_version`, `feature_schema`, `train_split_role` | Never labeled `MEASURED` or used as ground truth in held-out verification |
| `STRUCTURAL_INFERENCE` | 3D/graph/MD/ensemble computational structure evidence | `StructuralEvidenceClass` (`EXPERIMENTAL_STRUCTURE`, `PREDICTED_STRUCTURE`, `TEMPLATE_DERIVED`, `COMPUTED_FEATURE`, `INFERRED_FEATURE`), `structure_id`, `qc_status` | Never conflate X-ray `bfactor_only` with AlphaFold `plddt`; never fabricate AFDB when unavailable |
| `UNCERTAINTY_ESTIMATE` | 7-dimension typed uncertainty & calibrated prediction interval | `uncertainty_vector` (`aleatoric`, `epistemic`, `model_disagreement`, `structural_uncertainty`, `distributional_ood`, `data_missingness`, `calibration_uncertainty`), `calibration_method`, `calibrator_split_role` | Never collapse into a single untyped scalar; never calibrate on `confirmatory_frozen` |
| `MISSING_UNAVAILABLE` | Unmeasured variant (`UNMEASURED`) or unmapped/rejected structure (`UNAVAILABLE`) | `missing_reason`, `unmapped_positions` or `exact_match=False` | Never replace missing experimental or structural fields with `0.0` or pseudo-oracle approximations |
| `DERIVED_SCORE` | Composite acquisition, MOEI scalarization, hypervolume, or ranking metric | `formula_name`, `input_component_ids`, `objective_weights`, `reference_point` | Never hide component provenance or mask underlying unmeasured status |

## 2. Unified `ScientificEvidenceEnvelope` Lineage Schema
Every candidate dossier and benchmark record produced by `evanthea.workbench` binds:
- `experiment_id`, `spec_sha256`, `target_id`, `target_role` (`development` | `confirmatory_frozen` | `external_evaluation`)
- `sequence_hash` (`SHA-256`), `canonical_mutations` (`ref + pos_1based + mut`), `generation_discovered`, `parent_ids`, `rl_operator`
- `objectives`: per-objective `EvaluatedObjectiveValue` + `ObjectiveProvenance`
- `structural_evidence`: `StructuralObjectiveBundle` preserving `None` and `StructuralEvidenceClass`
- `uncertainty`: full `MultiSourceUncertaintyReport` + calibrated `PredictionInterval`
- `acquisition`: immutable frozen `AcquisitionDecisionRecord` paired with temporal post-hoc `PostEvaluationOutcome`
- `experimental_verification`: strictly `"UNMEASURED"` (`None`) during autonomous optimization, populated only post-hoc by `ExactMatchExperimentalEvaluator`.
