# Phase 16 Master Blueprint: Uncertainty & Computational Active Learning (UCAL)

**Milestone**: Phase 16 (`16.0–16.9`)  
**Linked Protocol**: [`PHASE16_MASTER_PROTOCOL.md`](PHASE16_MASTER_PROTOCOL.md)

---

## 1. Package Layout (`src/evanthea/uncertainty/` & `src/evanthea/active_learning/`)

```text
src/evanthea/
├── uncertainty/
│   ├── __init__.py
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── uncertainty_record.py      # 7-type typed taxonomy, OOD flags, missingness, MultiSourceReport
│   ├── sequence/
│   │   ├── __init__.py
│   │   ├── uncertainty_base.py        # BasePredictiveUncertaintyEstimator contract
│   │   ├── bootstrap_uncertainty.py   # Per-member dispersion over TabularBootstrapSurrogate
│   │   ├── ensemble_uncertainty.py    # Multi-model committee (Tabular + Ridge + RF + HGB + Biophysical)
│   │   ├── disagreement.py            # Variance/IQR/rank disagreement & applicability domain
│   │   ├── dropout_uncertainty.py     # MC-Dropout adapter for PLMClosedLoopSurrogate
│   │   └── residual_models.py         # Out-of-fold residual-variance predictor
│   ├── structural/
│   │   ├── __init__.py
│   │   └── structural_uncertainty.py  # Phase 15 structural QC, RMSF, Exp-vs-AFDB, coverage & strain uncertainty
│   ├── calibration/
│   │   ├── __init__.py
│   │   └── calibration_engine.py      # SplitConformal, IsotonicVarianceScaling, Temperature, Quantile, metrics
│   └── aggregation.py                 # MultiSourceUncertaintyAggregator (typed vector + explicit normalization)
└── active_learning/
    ├── __init__.py
    ├── acquisition/
    │   ├── __init__.py
    │   └── strategies.py              # Random, UncertaintySampling, QBC, EI, UCB, InfoGain, Diversity, CostAware, Pareto, HybridUCAL
    ├── selection/
    │   ├── __init__.py
    │   └── batch_selector.py          # Determinantal / greedy diversity batch selection & exact deduplication
    ├── scheduler.py                   # EvaluationCostModel, EvaluationCostTracker, AdaptiveEvaluationScheduler, StoppingController
    ├── acquisition_engine.py          # ActiveLearningAcquisitionEngine (hindsight-safe AcquisitionDecisionRecord log)
    ├── integration.py                 # ActiveLearningMemoryBridge + MOEI/RLAE telemetry & candidate screening hooks
    └── benchmarks.py                  # Sequential pool active learning curves + closed-loop matched-budget B0-B10 matrix
```

---

## 2. Key Architectural Contracts

1. **Non-Coercive Missingness**: Absent evidence sources (`PREDICTED_STRUCTURE`, `PLM_DERIVED`, unmapped PDB positions) produce explicit `available=False` flags and raise `data_missingness` uncertainty instead of inserting `0.0` predictions.
2. **Typed Vector Primary / Justified Acquisition Ranking Secondary**: `MultiSourceUncertaintyAggregator` emits structured `MultiSourceUncertaintyReport` first; acquisition scoring uses explicitly parameterized uncertainty + utility + diversity + cost terms.
3. **Sequential Learning Curve + Closed-Loop Evolution Verification**:
   - **Experiment 16.8A (Calibration & Reliability Audit)**: Development fit on `GFP` + `GB1` training folds; out-of-fold evaluation on `GFP`, `GB1` (`random` & `position_held_out`), zero-shot frozen `YAP1`, `TEM-1`, and `FireProtDB`. Metrics: `Spearman rho(unc, |err|)`, `90% PICP`, `MPIW`, `NLL`, `ECE_regression`, and `SelectiveRisk@50%`.
   - **Experiment 16.8B (Sequential Pool Active Learning)**: Fixed budget (`180` unique acquisitions across `6` rounds of `30` queries from seed `30` labeled singles) comparing `random`, `greedy`, `uncertainty_sampling`, `query_by_committee`, `expected_improvement`, `ucb`, `information_gain`, `diversity_sampling`, `cost_aware`, `pareto_acquisition`, and `hybrid_ucal` across `GFP`, `GB1`, frozen `YAP1`, and `TEM-1`.
   - **Experiment 16.8C (Closed-Loop Active Evolutionary Matrix & Ablations)**: Matched `N_eval = 180`, 20 paired seeds (`42..365`), `blind_library_screening` vs. `unconstrained_de_novo` across `GFP`, `GB1`, frozen `YAP1` evaluating full UCAL vs. Phase 13/14/15 baselines and 10 explicit ablations (`no_uncertainty`, `no_structural_uncertainty`, `no_calibration`, `no_semantic_memory`, `no_diversity`, `no_cost_awareness`, `no_pareto_awareness`, `uncertainty_only`, `randomized_uncertainty`, `shuffled_memory`).
4. **Backward Compatibility**: All existing Phase 1–15 public interfaces (`MARKOV_OBS_DIM=28`, `POMDP_OBS_DIM=84`, `TypedMultiObjectiveEvaluator`, `EvolutionaryStrategyEnv`) remain strictly unbroken (`237` legacy tests stay passing).
