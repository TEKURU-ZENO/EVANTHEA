# Phase 18.5 Final Report: Scientific Perturbation Stress & Systems Fault-Injection Validation

## 1. Summary Verdict: **PASS (`11/11` Scientific Stress Tests, `9/9` Fault Injections Passed)**

## 2. Scientific Stress Matrix (`SCI-00..SCI-10`)

| Stress ID | Category | Target | Budget | Comp% | Metric (`4D HV` / `PICP`) | True Assay Mean / `ECE` | Non-Fabrication | Passed |
|---|---|---|---:|---:|---:|---:|---|---|
| `SCI-00_CLEAN_BASELINE` | `clean_reference` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.6510` | `0.4525` | `True` | `True` |
| `SCI-01_LABEL_NOISE_025_SIGMA` | `training_label_noise` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.8064` | `0.4451` | `True` | `True` |
| `SCI-02_LABEL_NOISE_075_SIGMA` | `training_label_noise` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.4156` | `0.3282` | `True` | `True` |
| `SCI-03_SPARSE_TRAIN_25PCT` | `sparse_training_regime` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.9211` | `0.3484` | `True` | `True` |
| `SCI-04_SPARSE_TRAIN_10PCT` | `sparse_training_regime` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `4.1125` | `0.2307` | `True` | `True` |
| `SCI-05_SEVERE_2_5X_SCALE_SHIFT_CALIBRATION` | `calibration_shift` | `SPG1_STRSG_Olson_2014` | 400 | `100%` | `0.2575` | `4.1884` | `True` | `True` |
| `SCI-06_NATURAL_MISSING_STRUCTURE_P53` | `missing_3d_structure` | `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | 120 | `100%` | `2.9125` | `0.2318` | `True` | `True` |
| `SCI-07_CORRUPTED_3D_COORDINATE_FAULT` | `corrupted_3d_structure` | `SPG1_STRSG_Olson_2014` | 80 | `100%` | `3.3516` | `0.6654` | `True` | `True` |
| `SCI-08_HIGH_OOD_POSITIONAL_SHIFT` | `ood_extrapolation` | `SPG1_STRSG_Olson_2014` | 120 | `100%` | `3.8545` | `0.3109` | `True` | `True` |
| `SCI-09_TIGHT_BUDGET_60` | `budget_contraction` | `SPG1_STRSG_Olson_2014` | 60 | `100%` | `3.4311` | `0.536` | `True` | `True` |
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
