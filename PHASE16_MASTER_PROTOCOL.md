# Phase 16 Master Protocol: Uncertainty & Computational Active Learning (UCAL)

**Milestone**: Phase 16 (`16.0–16.9`)  
**Prerequisite Baseline**: Phase 15 Structural Intelligence (`439bf60`, 237 passing tests)  
**Verified Compute Tier**: Tier 3 GPU/CPU (`RTX 5050` CUDA/OpenCL, 16 CPUs, cached Phase 15 OpenMM AMBER14 + NMR/MD ensembles)  
**Status**: Complete (`16.0–16.9` Executed, Verified, `18/18` DoD Gates Satisfied, `240/240` Tests Passed)

---

## 1. Typed Seven-Dimension Uncertainty Taxonomy (`16.0.1`)

EVANTHEA forbids collapsing distinct sources of ignorance into a single opaque confidence scalar. Every candidate `UncertaintyProfile` carries an explicit decomposition:

| Uncertainty Type | Semantics | Measurable Signal / Example |
|---|---|---|
| `aleatoric` | Irreducible observational/assay noise | Observed replicate residual scale / target noise floor |
| `epistemic` | Parameter ignorance from finite training coverage | Bootstrap variance / Ridge Bayesian predictive variance / MC-Dropout dispersion |
| `model_disagreement` | Inter-architecture committee divergence | Standardized spread across `TabularBootstrap`, `RidgeSurrogate`, `RandomForest`, `HistGBDT`, `BiophysicalPrior`, and `ESM-2` log-odds |
| `structural_uncertainty` | Unreliability in 3D structure-derived features | Partial structure coverage (`1PGA`, `1JMQ`), ensemble RMSF mobility, `Exp vs AFDB` cross-model RMSD, and crystal vs AFDB confidence (`pLDDT` vs missing) |
| `distributional_ood` | Distance from training sequence/substitution support | Unseen position fraction, unseen substitution fraction, Hamming mutation-order shift (`order >= 2` when trained on singles) |
| `data_missingness` | Explicit absence of upstream inputs | Unmapped PDB termini, unavailable AlphaFoldDB (`P00720`), absent PLM logits (`never fabricated as 0.0`) |
| `calibration_uncertainty` | Reliability of stated confidence & intervals | Development-calibrated residual ratio / shift between `position_held_out` vs `random` and cross-target transfer |

---

## 2. Six Pre-Registered Hypotheses (`16.0.2`)

- **H1 (Calibrated Error Alignment)**: Development-calibrated predictive uncertainty (`split_conformal`, `isotonic_variance_scaling`, `quantile_residual`) achieves stronger uncertainty–error correlation (`Spearman rho`) and sharper 90% prediction interval coverage (`PICP ~ 0.90`) than raw uncalibrated surrogate std (`TabularBootstrap` / Phase 9–11 baselines), while honestly quantifying degradation under `position_held_out` and cross-target shift.
- **H2 (Sample-Efficient Active Learning Curves)**: Uncertainty-aware and hybrid active-learning candidate acquisition outperforms random and purely greedy selection in predictive accuracy gain (learning-curve AUC, held-out Spearman $\rho$, and top-K enrichment) over sequential acquisition rounds on `GFP`, `GB1`, and frozen `YAP1`.
- **H3 (Hybrid Utility–Uncertainty–Diversity Selection)**: Combining expected utility, calibrated epistemic uncertainty / disagreement, sequence diversity, and evaluation cost (`hybrid_ucal` / `pareto_acquisition`) selects higher-value, less redundant batches than pure `uncertainty_sampling` (which over-selects noisy outliers) or pure `expected_improvement` (which prematurely exploits).
- **H4 (Structural Uncertainty Complementarity)**: Multi-source aggregation combining Phase 15 structural uncertainty (`coverage`, `NMR/MD RMSF`, `Exp-vs-AFDB disagreement`, `mutation strain`) with sequence-model disagreement adds orthogonal error signal on partially modeled / conformationally flexible domains (`1PGA`, `1JMQ`) relative to sequence-only std.
- **H5 (Memory-Informed Active Learning)**: Recording decision-time uncertainty, realized post-evaluation error, and calibration drift inside `Semantic Evolutionary Memory` (`ActiveLearningMemoryBridge`) improves sequential acquisition efficiency without hindsight leakage.
- **H6 (De Novo Reliability Without Collapse)**: Integrating calibrated active acquisition into `EvolutionaryStrategyEnv` (MOEI + SEM + RLAE + SI) improves surrogate accuracy / frontier reliability across matched unique budgets (`N_eval = 180`, 20 seeds) on development targets and frozen `YAP1`, while transparently reporting any trade-off between exploratory accuracy gain and immediate scalar hypervolume.

---

## 3. Fairness, Anti-Leakage & Evaluation Rules (`16.0.3–16.0.4`)

1. **Development-Only Calibrator Fitting**: All calibrators (`SplitConformalCalibrator`, `IsotonicVarianceCalibrator`, `TemperatureScalingCalibrator`, `QuantileResidualCalibrator`) MUST be fitted strictly on development splits (`GFP` + `GB1` training/calibration singles only). Zero confirmatory `YAP1`, `TEM-1`, or `FireProtDB` held-out labels may ever enter calibrator fitting.
2. **Hindsight Leakage Guard**: Every candidate selected by `ActiveLearningAcquisitionEngine` logs an immutable `AcquisitionDecisionRecord` containing *only* decision-time features, uncertainty estimates, and rationale timestamps *before* oracle lookup. Updating calibrators or SEM afterwards appends a separate `PostEvaluationOutcome` record.
3. **Separated Compute Cost Accounting**: Unique candidate evaluations (`N_eval = 180`), surrogate committee calls, PLM calls, structural WT/graph evaluations, and Tier-3 OpenMM relaxations are logged separately via `EvaluationCostTracker` so policies cannot hide extra compute behind `cache_hit` or uncounted model calls.
4. **Separated Tracks & Preserved Negative Findings**: `blind_library_screening` (`100%` exact-match assay verification) and `unconstrained_de_novo` (`measured_coverage`, `UNMEASURED` retained) are benchmarked independently (`20` paired seeds `42..365`), with Holm-Bonferroni corrected paired tests and full preservation of neutral/negative findings.

---

## 4. Phase 16 Definition of Done (`18/18` Satisfied)

- [x] Research protocol and uncertainty taxonomy frozen (`PHASE16_MASTER_PROTOCOL.md`)
- [x] Predictive uncertainty engine implemented (`src/evanthea/uncertainty/sequence/`)
- [x] Ensemble and model-disagreement estimates validated
- [x] Structural uncertainty engine implemented (`src/evanthea/uncertainty/structural/`)
- [x] Missing-data and out-of-distribution handling implemented
- [x] Calibration and reliability engine implemented (`src/evanthea/uncertainty/calibration/`)
- [x] Conformal or equivalent uncertainty intervals validated
- [x] Multi-source uncertainty aggregation implemented (`MultiSourceUncertaintyAggregator`)
- [x] Acquisition strategy registry implemented (`src/evanthea/active_learning/acquisition/`)
- [x] Active candidate selection implemented (`ActiveLearningAcquisitionEngine`)
- [x] Batch selection and diversity controls validated (`BatchDiversitySelector`)
- [x] Cost-aware evaluation scheduler implemented (`AdaptiveEvaluationScheduler`)
- [x] SEM integration and hindsight-leakage safeguards validated
- [x] MOEI and RLAE integration completed
- [x] Matched-budget benchmarking completed (`N_eval = 180`, 20 paired seeds + pool active learning)
- [x] Ablations, cross-target transfer and statistical analysis completed
- [x] Clean-checkout reproduction completed
- [x] Full test suite passes and final report committed
