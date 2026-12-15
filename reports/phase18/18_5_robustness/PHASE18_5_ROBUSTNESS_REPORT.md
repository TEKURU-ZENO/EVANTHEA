# Phase 18.5 Final Report: Scientific Perturbation Stress & Systems Fault-Injection Validation

## 1. Summary Verdict: **PASS (`1/1` Clean Reference Control + `10/10` Scientific Stress Perturbations [`11/11` Matrix Rows]; `9/9` Fault Injections Passed)**

## 2. Clean Reference Control (`SCI-00`) & 10 Scientific Stress Perturbations (`SCI-01..SCI-10`)

| Stress ID | Category | Target | Budget | Comp% | Metric (`4D HV` / `PICP`) | True Assay Mean / `ECE` | Non-Fabrication | Passed |
|---|---|---|---:|---:|---:|---:|---|---|
| `SCI-00_CLEAN_BASELINE` | `clean_reference` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.6970` | `0.4856` | `True` | `True` |
| `SCI-01_LABEL_NOISE_025_SIGMA` | `training_label_noise` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.7802` | `0.4196` | `True` | `True` |
| `SCI-02_LABEL_NOISE_075_SIGMA` | `training_label_noise` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.4471` | `0.2563` | `True` | `True` |
| `SCI-03_SPARSE_TRAIN_25PCT` | `sparse_training_regime` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.9150` | `0.3318` | `True` | `True` |
| `SCI-04_SPARSE_TRAIN_10PCT` | `sparse_training_regime` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `4.0098` | `0.1861` | `True` | `True` |
| `SCI-05_SEVERE_2_5X_SCALE_SHIFT_CALIBRATION` | `calibration_shift` | `SPG1_STRSG_Olson_2014` | 400 | `100%` | `0.2575` | `4.1884` | `True` | `True` |
| `SCI-06_NATURAL_MISSING_STRUCTURE_P53` | `missing_3d_structure` | `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | 120 | `100%` | `2.9151` | `0.239` | `True` | `True` |
| `SCI-07_CORRUPTED_3D_COORDINATE_FAULT` | `corrupted_3d_structure` | `SPG1_STRSG_Olson_2014` | 80 | `100%` | `3.4497` | `0.6688` | `True` | `True` |
| `SCI-08_HIGH_OOD_POSITIONAL_SHIFT` | `ood_extrapolation` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.9014` | `0.1764` | `True` | `True` |
| `SCI-09_TIGHT_BUDGET_60` | `budget_contraction` | `SPG1_STRSG_Olson_2014` | 60 | `100%` | `3.4243` | `0.5368` | `True` | `True` |
| `SCI-10_ULTRATIGHT_BUDGET_30` | `budget_contraction` | `SPG1_STRSG_Olson_2014` | 30 | `100%` | `3.0307` | `0.3828` | `True` | `True` |

## 3. Systems Fault-Injection Matrix (`FI-12..FI-20`)

| Fault ID | Category | Final State | Invariant Passed | Detail |
|---|---|---|---|---|
| `FI-12` | `spec_tamper_after_approval` | `FAILED` | `True` | `initialization_failed` |
| `FI-13` | `resume_after_revoked_approval` | `BLOCKED` | `True` | `RestrictedActionApprovalRequiredError raised cleanly` |
| `FI-14` | `natural_missing_structure_non_fabrication` | `COMPLETED` | `True` | `dossiers=8,all_unavail_none=True` |
| `FI-15` | `insufficient_calibration_honesty` | `COMPLETED` | `True` | `all_INSUFFICIENT_DATA=True` |
| `FI-16` | `budget_exhaustion_checkpoint_stop` | `COMPLETED` | `True` | `evals=40,reason=compute_budget_exhausted` |
| `FI-17` | `budget_exhaustion_fail_hard` | `FAILED` | `True` | `state=FAILED,reason=compute_budget_exhausted` |
| `FI-18` | `duplicate_submission_ledger_separation` | `COMPLETED` | `True` | `counts={'EVALUATED_NOVEL': 40, 'DUPLICATE_SUBMISSION': 2, 'DUPLICATE_EVALUATION_REQUEST': 2, 'CACHE_HIT': 0, 'REPEATED_LEGITIMATE_EVALUATION': 0, 'FAILED_EVALUATION': 0, 'RETRY_ATTEMPT': 0}` |
| `FI-19` | `double_interruption_9hash_parity` | `COMPLETED` | `True` | `all_9_hashes_match=True` |
| `FI-20` | `corrupted_primary_backup_fallback` | `COMPLETED` | `True` | `used_backup=True` |
