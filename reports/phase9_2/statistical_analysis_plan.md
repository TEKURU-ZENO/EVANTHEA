# Phase 9.2 Pre-Specified Statistical Analysis Plan (SAP)

Written **prior to executing** the 20-seed verification run.

## 1. Endpoints & Evaluation Design
- **Primary Unconditional Endpoint (Experiment 9.2B — Blind Multi-Mutant Library Screening)**:
  - Archive-mean exact measured experimental fitness across the frozen top-10 candidate archive,
    evaluated post-freeze across all 20 paired seeds (`100%` exact experimental measurement coverage).
- **Secondary Endpoints**:
  - **Experiment 9.2A (Open-Ended De Novo Discovery)**: Coverage-aware reporting of exact measured
    Top-1, exact measured archive mean, Top-5% ($q_{95}$) hit rate, and explicit `UNMEASURED` rate.
    Paired hypothesis tests are computed ONLY when both comparators have real measured archives across
    paired seeds, and marked as `conditional_partial_coverage` whenever measured coverage is `< 100%`.
  - **Beats Best Single Mutant Rate**: Fraction of archived multi-mutants strictly exceeding the maximum
    single-mutant measurement observed in training/validation.
- **Experiment 9.2C (Closed-Loop PLM Ablation)**: Paired 20-seed comparison of `PLMClosedLoopSurrogate`
  (EndToEnd ESM-2 150M LoRA + true masked-marginal/conditional ESM-2 LLR) vs. `TabularBootstrapSurrogate`.

## 2. Sample Size, Paired Hypothesis Testing & Multiple-Comparison Control
- **Matched Evaluation Budget**: $N_{\text{eval}} = 180$ unique evaluations per seed (`population=20, max_generations=9`).
- **Paired Seed Schedule ($N = 20$)**: `[42, 59, 76, 93, 110, 127, 144, 161, 178, 195, 212, 229, 246, 263, 280, 297, 314, 331, 348, 365]`.
- **Statistical Tests**: Two-sided paired Student's t-test (`ttest_rel`), non-parametric Wilcoxon signed-rank test,
  and paired Cohen's $d_z = \bar{{\Delta}} / s_{{\Delta}}$ over matched seeds.
- **Multiple-Comparison Adjustment**: Holm-Bonferroni step-down family-wise error rate (FWER) correction across
  all 5 baseline comparisons within each target and experiment (`alpha = 0.05` two-sided).

## 3. Epistemic Provenance & Structural Screening Scope
- Zero search-time experimental oracle; frozen candidate archives (`UNMEASURED`) exported separately prior
  to `ExactMatchExperimentalEvaluator` lookup.
- Structural screen uses `ExperimentalTemplateStructurePredictor` (`EvidenceType.INFERRED`) explicitly scoped
  to `backbone_N_CA_C_O_plus_CB_only` (no pseudo-pLDDT/pTM and no full side-chain rotamer packing).
