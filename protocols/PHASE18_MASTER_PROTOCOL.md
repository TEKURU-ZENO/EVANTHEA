# EVANTHEA — Phase 18 Master Protocol: Final Computational Validation Programme

**Protocol Version**: `18.0.0` (Pre-Registered Freeze Prior to Confirmatory Runs)  
**Baseline Commit**: Phase 17 Close-Out (`cb9151a`, built on `40d799a`)  
**Scope**: Complete computational verification (`18.0–18.9`) of EVANTHEA across Phases 9–17. Wet-lab experimental synthesis and assay testing remain strictly outside computational scope (Phase 19+).

---

## 1. Central Scientific & Systems Hypotheses (`H1–H8`)

| ID | Category | Hypothesis Statement | Primary Falsification / Acceptance Criterion |
|---|---|---|---|
| `H1` | Integrity | All registered datasets, split manifests, 3D structures, and model checkpoints maintain cryptographic SHA-256 integrity and zero train-to-test or hindsight data leakage. | Any verified leakage or silent checksum mismatch falsifies `H1` and fails Gate `G02`/`G03`. |
| `H2` | Reproducibility | Historical representative workflows across Phases 9–17 reproduce within declared numerical tolerances under current repository code, with any drift explicitly classified (`EXACT_MATCH`, `STATISTICALLY_CONSISTENT`, `DRIFT_EXPLAINED`, `REPRODUCTION_FAILED`). | Unexplained reproduction failure on core evolutionary/predictive claims falsifies `H2`. |
| `H3` | Target-Adapted Generalization | Under **Track A** (within-target supervised single/position training partition, zero hyperparameter tuning on held-out targets), full EVANTHEA (`F0`) achieves positive multi-objective hypervolume gain over isolated Phase 13 MOEI (`F6`/`W0`) across held-out confirmatory and external targets. | Tested via paired 20-seed Holm-Bonferroni contrasts across `YAP1`, `TEM-1`, `P53`, and `FireProtDB` (`P00648`, `P01053`). |
| `H4` | Zero-Shot Policy Transfer | Under **Track B** (frozen RL strategy policy and uncertainty calibrator trained exclusively on `GFP` + `GB1` development landscapes), strategy control transfers without catastrophic collapse to held-out protein families and endpoints. | Evaluated against target-static MOEI (`F2_NO_RLAE`) and random/heuristic strategy baselines. |
| `H5` | Strict Zero-Label Family Holdout | Under **Track C** (zero assay labels from the held-out protein family used for surrogate fitting OR calibration — relying strictly on zero-shot ESM-2 masked marginals, biophysical priors, and 3D structural intelligence where available), EVANTHEA achieves positive rank correlation and feasible Pareto search above random/uninformed baselines, while degrading measurably relative to Track A supervised adaptation. | Must report both absolute zero-label performance and the exact supervised-vs-zero-shot gap honestly without conflating Track C with Track A/B. |
| `H6` | Subsystem Necessity & Interactions | Controlled full-system ablations (`F0_FULL_EVANTHEA` vs `F1..F8` + 6 pairwise subsystem interactions) demonstrate non-trivial contributions of SEM, RLAE, SI, UCAL, MOEI, exact caching, and `DecisionRouter` within their active regimes, while preserving neutral/negative counterexamples where simpler variants win on 4D sequence projection or compute efficiency. | Tested via 20 paired seeds (`42..365`), paired t-test, Wilcoxon signed-rank, Cohen's `d_z`, and Holm-Bonferroni correction. |
| `H7` | Scientific & Systems Robustness | EVANTHEA degrades gracefully without corrupting state or fabricating scores under 10 scientific stress conditions (label noise, sparse data, calibration shift, missing/corrupt 3D structure, OOD shift, severe budget tightening) and 9 systems fault injections (`FI-12..FI-20`). | Zero unhandled state corruption, zero post-resume duplicate evaluations, and zero fabricated structural/measured scores. |
| `H8` | Clean-Environment Reproducibility & Cost Honesty | An independent clean clone (`git clone` without untracked caches, SQLite DBs, or prior run outputs) reproduces reference execution, interruption/recovery, and candidate dossier hashes deterministically, while full 13-metric resource profiling documents exact compute/memory scaling across `pop={20,40,80}` and `budget={180,360,720}`. | Verified in `18.6` and `18.7` across GPU and CPU-fallback profiles. |

---

## 2. Frozen Target & Role Partition (Strict Anti-Leakage Boundary)

| Target ID | Protein & Family | Endpoint & Units | Phase 18 Role | Allowed Regimes | Local 3D Structure | Prior Exposure |
|---|---|---|---|---|---|---|
| `GFP_AEQVI_Sarkisyan_2016` | *A. victoria* GFP (beta-barrel) | Brightness (`log_fluorescence`) | `development` | Reference / Ablation / Scaling | `1EMA.pdb` + `P42212.pdb` | Phases 1–17 (Dev) |
| `SPG1_STRSG_Olson_2014` | *Streptococcus* Protein G B1 (IgG-binding) | IgG-Fc binding (`ln_enrichment`) | `development` | Reference / Ablation / Scaling | `1PGA.pdb` + `P06654.pdb` | Phases 9–17 (Dev) |
| `YAP1_HUMAN_Araya_2012` | Human YAP1 WW1 domain (triple beta-sheet) | Peptide binding (`enrichment_ratio`) | `confirmatory_frozen` | Tracks A, B, C + Ablation | `1JMQ.pdb` (20-model NMR) + `P46937.pdb` | Phases 10–17 (Frozen Ref) |
| `BLAT_ECOLX_Firnberg_2014` | *E. coli* TEM-1 beta-lactamase | Ampicillin fitness (`relative_fitness`) | `external_evaluation` | Tracks A, B, C (`position_held_out`) | `1BTL.pdb` + `P62593.pdb` | Phases 2, 11, 15–17 (Ext) |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` (**New Target A**) | Human p53 transcription factor (`P04637`, 393 aa) | Nutlin-3 selection (`log2_enrichment`) | `final_validation` | Tracks A, B, C (`position_held_out` & `family_held_out`) | Intentionally `UNAVAILABLE` (natural missing-structure test) | **NONE (Untouched)** |
| `FireProtDB_ddG_v2__P00648` (**New Target B1**) | *B. amyloliquefaciens* Barnase ribonuclease (`P00648`, 157 aa) | Thermodynamic $\Delta\Delta G$ (`kcal/mol`, negative stabilizing) | `final_validation` | Tracks A, B, C (`position_held_out` & `family_held_out`) | `1BNI.pdb` + `P00648.pdb` | Phase 15 static QC only; **zero evolutionary search** |
| `FireProtDB_ddG_v2__P01053` (**New Target B2**) | Barley Chymotrypsin Inhibitor CI-2 (`P01053`, 84 aa) | Thermodynamic $\Delta\Delta G$ (`kcal/mol`, negative stabilizing) | `final_validation` | Tracks A, B, C (`position_held_out` & `family_held_out`) | `UNAVAILABLE` (sequence+biophysical stability transfer) | **NONE (Untouched)** |

---

## 3. Three Distinct Generalization Regimes (Never Conflated)

1. **Regime / Track A (`target_adapted_supervised`)**:
   - Within-target supervised surrogate (`TabularBootstrapSurrogate` + `MultiModelCommitteeUncertainty`) fitted strictly on the allowed training partition (`mutation_order` `order <= 1` singles for multi-mutant DMS; `position_held_out` training positions for single-mutant/stability datasets).
   - Zero architecture or hyperparameter tuning on non-development targets.
2. **Regime / Track B (`zero_shot_policy_and_calibrator_transfer`)**:
   - Strategy controller (`DQNStrategyPolicy`) and conformal uncertainty calibrator (`UncertaintyCalibrationEngine`) trained/fitted **exclusively on `GFP` + `GB1` development folds** and transferred frozen to held-out targets alongside allowed target-partition surrogate features.
3. **Regime / Track C (`strict_zero_label_family_holdout`)**:
   - **Zero experimental assay labels from the held-out target or protein family** are accessed for surrogate training, committee fitting, hyperparameter selection, or uncertainty calibration.
   - Search and prioritization rely strictly on zero-shot ESM-2 masked-marginal log-odds, physicochemical stability/solubility priors, 3D structural intelligence (`1JMQ`, `1BTL`, `1BNI` where available; honest `UNAVAILABLE` on `P53`/`CI-2`), and frozen dev-trained strategy policies.

---

## 4. Pre-Registered Statistical & Reporting Rules

- **Paired Seeds**: `20` paired deterministic seeds (`[42, 59, 76, 93, 110, 127, 144, 161, 178, 195, 212, 229, 246, 263, 280, 297, 314, 331, 348, 365]`) for primary confirmatory generalization (`18.3`) and full-system ablation (`18.4`) contrasts; `5` paired seeds (`[42, 59, 76, 93, 110]`) for resource/scaling matrices (`18.6`) and robustness stress sweeps (`18.5`).
- **Paired Hypothesis Tests**: Two-sided paired `t`-test (`scipy.stats.ttest_rel`), two-sided Wilcoxon signed-rank test (`scipy.stats.wilcoxon`), paired effect size Cohen's $d_z = \bar{\Delta} / s_{\Delta}$, and 95% confidence intervals ($\bar{x} \pm t_{0.975, n-1} s / \sqrt{n}$).
- **Multiple-Testing Control**: Holm-Bonferroni step-down correction (`α = 0.05`) applied within every pre-registered comparison family.
- **Honest Negative-Result Preservation**: Every neutral, negative, under-calibrated, or compute-inefficient result MUST be reported verbatim in CSVs and synthesis tables. Critical integrity/leakage/corruption failures can never be waived via `ACCEPTED_WITH_LIMITATIONS`.
