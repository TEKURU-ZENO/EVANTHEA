# Phase 10 External Computational Evaluation Protocol (`YAP1_HUMAN_Araya_2012`)

> [!IMPORTANT]
> This protocol defines **computational external validation** on an untouched ProteinGym target.
> It is NOT wet-lab experimental validation. All configurations are frozen prior to execution
> (`frozen_configs_sha256 = 57191fd9d5ae121081d238bdd1bd10251d61c04b4a1f7f5b5dcd8f27dd6ab1ca`).

## 1. Frozen Split & Anti-Leakage Rules
- **Training / Validation**: Strictly `order=1` single mutants (`308` train / `54` val, `split_seed=42`).
- **Blind Test Set**: All `9,713` double mutants (`order=2`), strictly withheld from model fitting, scaling, and hyperparameter selection.
- **Exact-Sequence Leakage Check**: `passed=True` (`0` overlapping variants with prior targets; `0` train/val/test overlaps).
- **Homologous-Family Separation Check**: `passed=True` (`max_full_seq_identity=0.0992`, `max_domain_identity=0.2353`, `max_shared_6mers=0`).

## 2. Frozen Model Suite (Phase 10.3)
1. `RandomBaseline` (uniform/permutation reference)
2. `AdditiveSingleMutant` (sum of single-mutant effects relative to mean single baseline)
3. `RidgeFitnessPredictor` (`MUTATION_FEATURES` and `EMB_DIFF`, `standardize=True`)
4. `RandomForestFitnessPredictor` (`MUTATION_FEATURES` and `EMB_DIFF`, `n_estimators=50, max_depth=6`)
5. `HistGradientBoostingPredictor` (`MUTATION_FEATURES` and `EMB_DIFF`)
6. `TrueZeroShotESM2` (`facebook/esm2_t30_150M_UR50D` masked-marginal / masked-conditional LLR)
7. `PLMClosedLoopSurrogate` (E2E LoRA + ESM-2 masked-conditional LLR + Bootstrap, `plm_weight=0.55`)
8. `TabularBootstrapSurrogate` (existing EVANTHEA Phase 9.2 surrogate, `n_estimators=7`)

## 3. Frozen Search Suite (Phase 10.4)
- **Matched Budget**: `N_eval = 180`, `population_size = 20`, `max_generations = 9`, `max_mutations_per_variant = 2`, `10` paired seeds (`42..195`).
- **Algorithms**: `greedy`, `ga`, `nsga2` (memory-free), `memory_nsga2` (memory-aware), `ppo`, `adaptive_closed_loop` (memory-free), `adaptive_closed_loop` (memory-aware).
- **Oracle Isolation**: Zero search-time experimental label queries; frozen archives evaluated post-hoc via `ExactMatchExperimentalEvaluator`.

## 4. Metrics & Negative-Result Policy (Phase 10.5–10.6)
- Regression & ranking metrics: Spearman $\rho$, Pearson $r$, RMSE, MAE, Top-5%/10% enrichment, NDCG@50/100, Uncertainty-Error $\rho$, ECE, Coverage, Runtime, plus order-1 vs. order-2 breakdown.
- Any negative results (e.g., if PLM or memory does not outperform simpler baselines on YAP1) must be reported verbatim without tuning.
