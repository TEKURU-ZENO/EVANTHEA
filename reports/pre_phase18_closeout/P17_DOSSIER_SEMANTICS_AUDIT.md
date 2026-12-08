# Phase 17 Close-Out — Audit 5: Candidate Dossier Interval Honesty & Pareto Portfolio Semantics

## 1. Summary Verdict: **PASS (`4/4` Calibration Status Regimes Honest; 6 Rankings & Pareto Portfolio Verified)**

- **Prediction Interval Schema**: Replaced `calibrated_interval_90` with typed `DossierPredictionInterval` distinguishing `CALIBRATED` (fitted conformal/temperature/isotonic/quantile calibrator with `n >= 10`), `UNCALIBRATED` (uncalibrated committee/surrogate dispersion), `INSUFFICIENT_DATA` (`0 < n < 10` samples), and `UNAVAILABLE` (no uncertainty dispersion available).
- **Pareto-Aware Portfolio**: `CandidateDossierEngine` selects non-dominated Pareto anchors (`pareto_anchor_function`, `pareto_anchor_structure`, `pareto_anchor_plausibility`, `pareto_anchor_novelty`) + crowding-distance representatives (`pareto_crowding_representative`) before dominated supplements, and records 6 independent rankings (`pareto_front_rank`, `predicted_function_rank`, `structural_plausibility_rank`, `sequence_plausibility_rank`, `uncertainty_adjusted_priority_rank`, `feasibility_rank`).

## 2. Artifact
- Validation Matrix: [`dossier_validation_matrix.csv`](dossier_validation_matrix.csv)
