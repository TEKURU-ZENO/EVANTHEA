# Phase 17 Close-Out — Audit 7: Benchmark Claim & Terminology Reconciliation

## 1. Summary Verdict: **PASS (All Claims Reconciled in `phase17_final_report.md` & `README.md`)**

| Claim Domain | Reconciled Scientific Statement | Status |
|---|---|---|
| `YAP1_HUMAN_Araya_2012` Regime | Frozen confirmatory benchmark (`confirmatory_frozen`): zero architecture/hyperparameter tuning on `YAP1` and **zero-shot transfer** of dev-trained Phase 14 RL policies and Phase 16 uncertainty calibrators (`GFP`+`GB1`), paired with a **within-target supervised fitness surrogate** fitted strictly on `YAP1`'s allowed `order <= 1` singles (`WT + 362` singles; `9,713` doubles withheld). Strictly separated from zero-label family holdout (Phase 18 Track C). | `RECONCILED` |
| `W5` vs `W3` Router Parity | Under default `W0–W5` trajectories where extreme OOD (`>0.65`) and structural disruption (`>0.50`) safety thresholds are not crossed (`conflicts = 0`), `DecisionRouter` abstains (`ΔHV = 0.0` vs `W3`); when stress triggers cross thresholds (verified in Audit 2 `SCEN-02..06`), `DecisionRouter` overrides greedy exploitation. | `RECONCILED` |
| Compute Overhead Trade-Off | Full 5D SI+UCAL (`W3`/`W5`) consumes `~1325–1347` compute units vs `~883–900` for sequence-only `W0`/`W1`, lowering raw `HV/100u` even where absolute Pareto hypervolume increases. | `PRESERVED` |
| Single-Mutant Endpoint (`TEM-1`) | `BLAT_ECOLX_Firnberg_2014` contains only single mutants (`order = 1`); multi-step `unconstrained_de_novo` steps into `order >= 2` space with `0.0%` exact-match assay coverage (`UNMEASURED`). | `PRESERVED` |
