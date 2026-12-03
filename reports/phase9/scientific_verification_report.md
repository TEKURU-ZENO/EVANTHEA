# Phase 9.2: 20-Seed Paired Verification & Prospective Readiness

## Scientific Integrity & Pre-Specified Protocol
- **Matched Seed Schedule**: **20 paired random seeds** (`42..365`), pre-specified in [`statistical_analysis_plan.md`](../phase9_2/statistical_analysis_plan.md), $N_{\text{eval}} = 180$ unique evaluations per run. Twenty seeds substantially improve precision over 5-seed pilots, though statistical power remains bounded by effect size, between-seed variance, and endpoint coverage (this is not a definitive study).
- **True Non-Self-Conditioned ESM-2 Masked Scoring**: WT masked-marginal and multi-mutant masked-conditional log-odds (`<mask>` applied cleanly at each evaluated residue, verified `0.00e+00` diff against Meier et al. reference).
- **Exhaustive Dataset Integrity & Replicate Grouping**: Every CSV row is reference-verified, sequence-hashed via SHA-256, and replicate-grouped prior to train/val splitting. For `GFP_AEQVI_Sarkisyan_2016`, `51,714` rows were scanned and **`687` WT reference-residue mismatches were explicitly excluded**, leaving `51,027` valid records. For `SPG1_STRSG_Olson_2014`, all `536,962` scanned records passed with `0` mismatches.
- **Strict Artifact Separation & Experiment Distinction**: Search archives are frozen to `frozen_archives/` before independent lookup via `ExactMatchExperimentalEvaluator`. **Experiment 9.2A** (coverage-conditioned open-ended de novo discovery) and **Experiment 9.2B** (100%-measured blind-library screening) measure distinct endpoints and are reported separately.
- **Honest Geometric Screen**: `ExperimentalTemplateStructurePredictor` (`1EMA`, `1PGA`) omits pseudo-pLDDT/pTM (`None`), reports `backbone_N_CA_C_O_plus_CB_only` atom scope, and states `EvidenceType.INFERRED` limitations (a template `PASS` is a geometric screen, not a mutant folding or stability proof).

## Key Findings & Negative Results
- **Negative PLM Integration Ablation (Experiment 9.2C)**: Correcting ESM-2 masked scoring makes the PLM component scientifically valid, **but integrating `PLMClosedLoopSurrogate` does not improve closed-loop search over the tabular baseline**. `TabularBootstrapSurrogate` outperforms `PLMClosedLoopSurrogate` on blind-library archive mean and top-5% hit rate for both **GFP** (`3.7420` vs `3.7030`; `40.0%` vs `32.5%`) and **GB1** (`1.4579` vs `1.3377`; `88.5%` vs `72.5%`), as well as blind multi-mutant Spearman $\rho$ (`GFP`: `0.7441` vs `0.7002`; `GB1`: `0.9111` vs `0.9087`).
- **Target-Dependent Performance (Experiment 9.2B)**: On **GFP** blind-library screening, `adaptive_closed_loop` achieves the highest archive mean (`3.7030`) and top-5% hit rate (`32.5%`). On **GB1** blind-library screening, however, `adaptive_closed_loop` (`1.3377` mean; `72.5%` hit rate) trails `greedy` (`1.5253`; `81.0%`), `ga` (`1.5189`; `85.0%`), and `nsga2` (`1.5044`; `82.5%`).
- **Exploratory Coverage-Conditioned 9.2A Comparisons**: In GB1 de novo discovery (`9.2A`), exact-match coverage differs across algorithms (`44.5%`–`74.0%` vs `100.0%`); paired tests on measured subsets are exploratory and conditioned on partial coverage.

## 1. Exhaustive Reference-Residue & Replicate Integrity Audit

| Target | Rows Scanned | Excluded (WT Mismatch) | Valid Rows | OOB Coords | Unique Singles | Unique Multis | SHA-256 Hashed All Rows |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP_AEQVI_Sarkisyan_2016** | 51,714 | **687** | 51,027 | **0** | 1,081 | 49,946 | `True` |
| **SPG1_STRSG_Olson_2014** | 536,962 | **0** | 536,962 | **0** | 1,045 | 535,917 | `True` |

## 2. Out-of-Distribution Generalization (`WT + Single Mutants` -> Blind Multi-Mutants $k \ge 2$)

| Target | Surrogate Backend | Val Single ρ | Blind Multi Tested ($k\ge 2$) | Blind Multi Spearman (ρ) | Blind Multi Pearson (r) | Uncertainty–Error ρ | ECE |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 0.4146 | 1200 | **0.7441** | 0.7025 | 0.5886 | 0.4912 |
| **GFP** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 0.5004 | 1200 | **0.7002** | 0.6720 | 0.5959 | 0.5394 |
| **GB1** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 0.7400 | 1200 | **0.9111** | 0.8661 | 0.3767 | 0.2649 |
| **GB1** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 0.8430 | 1200 | **0.9087** | 0.8532 | 0.4959 | 0.2262 |

## 3. Experiment 9.2A — Open-Ended De Novo Blind Discovery -> Exact-Match Audit (20 Paired Seeds)

| Target | Algorithm | Coverage | Scope | Measured Top-1 (±CI95) | Measured Archive Mean (±CI95) | Top-5% Hit ($q_{95}$) | Beat Single | Paired Holm $p$ ($d_z$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `random` | 0.0% | `unmeasured_no_comparison` | UNMEASURED | UNMEASURED | **0.0%** | 0.0% | N/A (Unmeasured) |
| **GFP** | `greedy` | 2.0% | `unmeasured_no_comparison` | 3.7442 ± 0.1826 | 3.7442 ± 0.1826 | **1.5%** | 0.0% | N/A (Unmeasured) |
| **GFP** | `ga` | 1.0% | `unmeasured_no_comparison` | 3.8618 ± 0.1483 | 3.8618 ± 0.1483 | **1.0%** | 0.0% | N/A (Unmeasured) |
| **GFP** | `nsga2` | 1.0% | `unmeasured_no_comparison` | 3.5041 ± 0.1350 | 3.5041 ± 0.1350 | **0.0%** | 0.0% | N/A (Unmeasured) |
| **GFP** | `ppo` | 0.5% | `unmeasured_no_comparison` | 3.5428 ± 0.0000 | 3.5428 ± 0.0000 | **0.0%** | 0.0% | N/A (Unmeasured) |
| **GFP** | `adaptive_closed_loop` | 0.0% | `unmeasured_no_comparison` | **UNMEASURED** | **UNMEASURED** | **0.0%** | 0.0% | **Reference** |
| **GB1** | `random` | 44.5% | `conditional_partial_coverage (44% vs 100%)` | 1.7115 ± 0.1379 | 1.2612 ± 0.1127 | **30.0%** | 1.0% | $p_{holm}=9.14e-04$ ($d_z=1.01$) |
| **GB1** | `greedy` | 55.5% | `conditional_partial_coverage (55% vs 100%)` | 1.8118 ± 0.1219 | 1.4448 ± 0.1032 | **45.5%** | 0.5% | $p_{holm}=7.88e-02$ ($d_z=0.49$) |
| **GB1** | `ga` | 74.0% | `conditional_partial_coverage (74% vs 100%)` | 1.8798 ± 0.1292 | 1.4699 ± 0.1203 | **62.5%** | 2.5% | $p_{holm}=9.48e-02$ ($d_z=0.39$) |
| **GB1** | `nsga2` | 70.0% | `conditional_partial_coverage (70% vs 100%)` | 1.8582 ± 0.1122 | 1.3327 ± 0.1315 | **53.0%** | 1.5% | $p_{holm}=4.89e-03$ ($d_z=0.82$) |
| **GB1** | `ppo` | 72.0% | `conditional_partial_coverage (72% vs 100%)` | 1.6478 ± 0.1630 | 1.0217 ± 0.1202 | **26.5%** | 0.5% | $p_{holm}=3.52e-07$ ($d_z=1.89$) |
| **GB1** | `adaptive_closed_loop` | 100.0% | `unconditional_100pct_measured` | **2.1225 ± 0.0476** | **1.6158 ± 0.0827** | **72.0%** | 8.0% | **Reference** |

## 4. Experiment 9.2B — Blind Unlabeled Multi-Mutant Library Active Discovery (20 Paired Seeds, Unconditional 100% Measured)

| Target | Algorithm | Coverage | Scope | Measured Top-1 (±CI95) | Measured Archive Mean (±CI95) | Top-5% Hit ($q_{95}$) | Beat Single | Paired Holm $p$ ($d_z$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `random` | 100.0% | `unconditional_100pct_measured` | 3.8382 ± 0.0335 | 3.5703 ± 0.0440 | **16.0%** | 0.0% | $p_{holm}=2.65e-04$ ($d_z=1.16$) |
| **GFP** | `greedy` | 100.0% | `unconditional_100pct_measured` | 3.8379 ± 0.0337 | 3.6129 ± 0.0392 | **17.0%** | 0.0% | $p_{holm}=8.80e-04$ ($d_z=0.88$) |
| **GFP** | `ga` | 100.0% | `unconditional_100pct_measured` | 3.8810 ± 0.0412 | 3.5857 ± 0.0521 | **18.5%** | 0.0% | $p_{holm}=6.20e-04$ ($d_z=1.02$) |
| **GFP** | `nsga2` | 100.0% | `unconditional_100pct_measured` | 3.8447 ± 0.0319 | 3.6458 ± 0.0220 | **21.5%** | 0.0% | $p_{holm}=5.95e-04$ ($d_z=1.06$) |
| **GFP** | `ppo` | 100.0% | `unconditional_100pct_measured` | 3.8484 ± 0.0484 | 3.5428 ± 0.0667 | **16.0%** | 0.0% | $p_{holm}=6.20e-04$ ($d_z=1.02$) |
| **GFP** | `adaptive_closed_loop` | 100.0% | `unconditional_100pct_measured` | **3.8918 ± 0.0284** | **3.7030 ± 0.0118** | **32.5%** | 0.0% | **Reference** |
| **GB1** | `random` | 100.0% | `unconditional_100pct_measured` | 1.8187 ± 0.1021 | 1.0369 ± 0.0727 | **39.5%** | 1.0% | $p_{holm}=1.49e-04$ ($d_z=1.22$) |
| **GB1** | `greedy` | 100.0% | `unconditional_100pct_measured` | 2.0571 ± 0.1192 | 1.5253 ± 0.1793 | **81.0%** | 6.5% | $p_{holm}=1.26e-01$ ($d_z=-0.39$) |
| **GB1** | `ga` | 100.0% | `unconditional_100pct_measured` | 1.9622 ± 0.1108 | 1.5189 ± 0.1148 | **85.0%** | 4.0% | $p_{holm}=8.21e-02$ ($d_z=-0.53$) |
| **GB1** | `nsga2` | 100.0% | `unconditional_100pct_measured` | 2.0680 ± 0.0897 | 1.5044 ± 0.1324 | **82.5%** | 5.5% | $p_{holm}=1.26e-01$ ($d_z=-0.44$) |
| **GB1** | `ppo` | 100.0% | `unconditional_100pct_measured` | 1.9221 ± 0.0888 | 1.1698 ± 0.0889 | **51.5%** | 1.5% | $p_{holm}=4.75e-02$ ($d_z=0.62$) |
| **GB1** | `adaptive_closed_loop` | 100.0% | `unconditional_100pct_measured` | **1.8408 ± 0.1353** | **1.3377 ± 0.0892** | **72.5%** | 3.0% | **Reference** |

## 5. Experiment 9.2C — 20-Seed Closed-Loop Ablation: Substitution-Only vs. Genuine Masked PLM Integration

| Target | Surrogate Variant | Measured Top-1 (±CI95) | Measured Archive Mean (±CI95) | Top-5% Hit Rate ($q_{95}$) | Beat Best Single |
|---|---|:---:|:---:|:---:|:---:|
| **GFP** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 3.9281 ± 0.0324 | 3.7420 ± 0.0206 | **40.0%** | 0.0% |
| **GFP** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 3.8918 ± 0.0284 | 3.7030 ± 0.0118 | **32.5%** | 0.0% |
| **GB1** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 1.9002 ± 0.0939 | 1.4579 ± 0.0399 | **88.5%** | 0.5% |
| **GB1** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 1.8408 ± 0.1353 | 1.3377 ± 0.0892 | **72.5%** | 3.0% |
