# Phase 9.1: Locked Blind Multi-Mutant Experimental Discovery Verification

## Experimental Protocol & Scientific Safeguards
- **Zero Search-Time Pseudo-Oracle**: `evaluate_true_oracle` removed permanently; optimizers observe only surrogate predictions, epistemic uncertainty, and live ESM-2 evolutionary log-odds.
- **Locked Mutation-Order Partitioning**: Trained strictly on WT + single mutants (`order <= 1`); **100% of measured doubles, triples, and higher-order mutants** (`49,946` GFP multi-mutants; `535,917` GB1 double mutants) withheld during training and search.
- **Frozen Archive Exact-Match Evaluation**: Candidate archives are frozen before lookup via `ExactMatchExperimentalEvaluator`; unmeasured sequences stay explicitly ``UNMEASURED``.
- **Paired Statistical Rigor**: Exact Top-5% threshold (`np.quantile(..., 0.95)`), paired two-sided t-test (`ttest_rel`), Wilcoxon signed-rank, paired Cohen's $d_z$, and **Holm-Bonferroni** family-wise error correction across paired seeds (`42, 101, 202, 303, 404`).
- **Honest Geometric Structural Screen**: Crystal templates (`1EMA`, `1PGA`) aligned via `Bio.Align.PairwiseAligner` and explicitly typed `EvidenceType.INFERRED` (steric screen, not de novo mutant fold prediction).

## 1. Out-of-Distribution Generalization: Trained on Single Mutants -> Evaluated on Blind Multi-Mutants

| Target | Surrogate Backend | Val Single ρ | Blind Multi Tested ($k\ge 2$) | Blind Multi Spearman (ρ) | Blind Multi Pearson (r) | Uncertainty–Error ρ | ECE |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 0.4146 | 1200 | **0.7384** | 0.7150 | 0.5595 | 0.5592 |
| **GFP** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 0.5004 | 1200 | **0.7204** | 0.6968 | 0.5780 | 0.5873 |
| **GB1** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 0.7400 | 1200 | **0.9111** | 0.8661 | 0.3767 | 0.2649 |
| **GB1** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 0.8432 | 1200 | **0.9087** | 0.8532 | 0.4954 | 0.2261 |

## 2. Experiment 9.1A — Open-Ended De Novo Blind Discovery -> Exact-Match Audit

| Target | Algorithm | Exact Measured Coverage | Exact Measured Top-1 (Mean ± CI95) | Exact Archive Mean (±CI95) | Top-5% Hit Rate (q95) | Beat Best Single | Screen Pass | Paired Holm $p$ vs EVANTHEA ($d_z$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `random` | 2.0% | 3.7336 ± 0.0000 | 3.7336 ± 0.0000 | **0.0%** | 0.0% | 100.0% | N/A (Unmeasured) |
| **GFP** | `greedy` | 0.0% | UNMEASURED | UNMEASURED | **0.0%** | 0.0% | 100.0% | N/A (Unmeasured) |
| **GFP** | `ga` | 0.0% | UNMEASURED | UNMEASURED | **0.0%** | 0.0% | 100.0% | N/A (Unmeasured) |
| **GFP** | `nsga2` | 0.0% | UNMEASURED | UNMEASURED | **0.0%** | 0.0% | 100.0% | N/A (Unmeasured) |
| **GFP** | `ppo` | 0.0% | UNMEASURED | UNMEASURED | **0.0%** | 0.0% | 100.0% | N/A (Unmeasured) |
| **GFP** | `adaptive_closed_loop` | 0.0% | **UNMEASURED** | **UNMEASURED** | **0.0%** | 0.0% | 100.0% | **Reference** |
| **GB1** | `random` | 36.0% | 1.6092 ± 0.0941 | 1.2861 ± 0.1255 | **28.0%** | 0.0% | 100.0% | $p_{holm}=5.88e-01$ ($d_z=0.45$) |
| **GB1** | `greedy` | 54.0% | 1.8042 ± 0.2218 | 1.5330 ± 0.2314 | **50.0%** | 0.0% | 100.0% | $p_{holm}=5.88e-01$ ($d_z=-0.64$) |
| **GB1** | `ga` | 76.0% | 2.0217 ± 0.1365 | 1.4903 ± 0.1750 | **62.0%** | 4.0% | 100.0% | $p_{holm}=5.88e-01$ ($d_z=-0.80$) |
| **GB1** | `nsga2` | 74.0% | 1.8345 ± 0.2104 | 1.2426 ± 0.1019 | **50.0%** | 0.0% | 100.0% | $p_{holm}=1.76e-01$ ($d_z=1.40$) |
| **GB1** | `ppo` | 70.0% | 1.7207 ± 0.1896 | 1.0155 ± 0.3923 | **32.0%** | 0.0% | 100.0% | $p_{holm}=5.88e-01$ ($d_z=0.72$) |
| **GB1** | `adaptive_closed_loop` | 100.0% | **2.1653 ± 0.0000** | **1.3749 ± 0.0937** | **50.0%** | 10.0% | 100.0% | **Reference** |

## 3. Experiment 9.1B — Blind Unlabeled Multi-Mutant Library Active Discovery -> Exact-Match Audit

| Target | Algorithm | Exact Measured Coverage | Exact Measured Top-1 (Mean ± CI95) | Exact Archive Mean (±CI95) | Top-5% Hit Rate (q95) | Beat Best Single | Screen Pass | Paired Holm $p$ vs EVANTHEA ($d_z$) |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **GFP** | `random` | 100.0% | 3.8420 ± 0.0600 | 3.6535 ± 0.0363 | **14.0%** | 0.0% | 100.0% | $p_{holm}=3.30e-01$ ($d_z=1.10$) |
| **GFP** | `greedy` | 100.0% | 3.8920 ± 0.0768 | 3.5946 ± 0.1314 | **18.0%** | 0.0% | 100.0% | $p_{holm}=3.30e-01$ ($d_z=0.76$) |
| **GFP** | `ga` | 100.0% | 3.8220 ± 0.0866 | 3.5667 ± 0.1130 | **10.0%** | 0.0% | 100.0% | $p_{holm}=3.30e-01$ ($d_z=1.12$) |
| **GFP** | `nsga2` | 100.0% | 3.8386 ± 0.1119 | 3.5795 ± 0.1633 | **24.0%** | 0.0% | 100.0% | $p_{holm}=3.30e-01$ ($d_z=0.81$) |
| **GFP** | `ppo` | 100.0% | 3.8306 ± 0.0892 | 3.5054 ± 0.1862 | **14.0%** | 0.0% | 100.0% | $p_{holm}=3.30e-01$ ($d_z=0.95$) |
| **GFP** | `adaptive_closed_loop` | 100.0% | **3.9618 ± 0.0720** | **3.7104 ± 0.0242** | **38.0%** | 0.0% | 100.0% | **Reference** |
| **GB1** | `random` | 100.0% | 1.5143 ± 0.1675 | 0.8673 ± 0.2207 | **28.0%** | 0.0% | 100.0% | $p_{holm}=2.50e-01$ ($d_z=1.24$) |
| **GB1** | `greedy` | 100.0% | 1.7679 ± 0.1250 | 1.3851 ± 0.1565 | **82.0%** | 0.0% | 100.0% | $p_{holm}=1.00e+00$ ($d_z=-0.03$) |
| **GB1** | `ga` | 100.0% | 1.9367 ± 0.2425 | 1.5074 ± 0.2278 | **82.0%** | 0.0% | 100.0% | $p_{holm}=1.00e+00$ ($d_z=-0.30$) |
| **GB1** | `nsga2` | 100.0% | 1.9657 ± 0.3171 | 1.3268 ± 0.5745 | **70.0%** | 4.0% | 100.0% | $p_{holm}=1.00e+00$ ($d_z=0.08$) |
| **GB1** | `ppo` | 100.0% | 1.7752 ± 0.2741 | 1.1813 ± 0.0537 | **48.0%** | 0.0% | 100.0% | $p_{holm}=1.00e+00$ ($d_z=0.60$) |
| **GB1** | `adaptive_closed_loop` | 100.0% | **1.9637 ± 0.2418** | **1.3768 ± 0.2512** | **76.0%** | 4.0% | 100.0% | **Reference** |

## 4. Experiment 9.1C — Closed-Loop Ablation: Substitution-Only vs. Genuine PLM Integration

| Target | Surrogate Variant | Exact Measured Top-1 | Exact Archive Mean | Top-5% Hit Rate (q95) | Beat Best Single |
|---|---|:---:|:---:|:---:|:---:|
| **GFP** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 3.9302 ± 0.0444 | 3.7753 ± 0.0228 | **56.0%** | 0.0% |
| **GFP** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 3.9618 ± 0.0720 | 3.7104 ± 0.0242 | **38.0%** | 0.0% |
| **GB1** | `TabularBootstrapSurrogate(substitution_pos_ensemble+BLOSUM62)` | 2.0641 ± 0.1056 | 1.5200 ± 0.0450 | **90.0%** | 0.0% |
| **GB1** | `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)` | 1.9637 ± 0.2418 | 1.3768 ± 0.2512 | **76.0%** | 4.0% |
