# Phase 9: Multi-Seed Scientific Verification & Surrogate Exploitation Audit

Rigorous statistical comparison of **6 optimization algorithms** (`random`, `greedy`, `ga`, `nsga2`, `ppo`, and `adaptive_closed_loop`) across **5 independent random seeds** (`42, 101, 202, 303, 404`) under a strictly matched budget of **180 unique evaluations per run**:

## 1. Multi-Seed Optimization Performance (Mean ± 95% CI, 5 Seeds)

| Target | Algorithm | Oracle Top-1 (Mean ± 95% CI) | Oracle Top-10 (Mean ± 95% CI) | Pareto Hypervolume | Surrogate Exploitation Gap | Structural Pass Rate | Retrospective Top-5% Hit Rate | Statistical Comparison vs. EVANTHEA |
|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BLAT** | `random` | 2.0777 ± 0.3312 | 1.8200 ± 0.2688 | 36.485 ± 2.556 | 0.1876 | 100.0% | **100.0%** | $p = 2.61e-04$ ($d = 5.89$) |
| **BLAT** | `greedy` | 3.9306 ± 0.5592 | 3.7220 ± 0.4727 | 81.062 ± 8.534 | 0.4214 | 100.0% | **100.0%** | $p = 9.67e-01$ ($d = -1.57$) |
| **BLAT** | `ga` | 3.3734 ± 0.1544 | 3.3131 ± 0.1213 | 70.525 ± 7.250 | 0.3629 | 100.0% | **100.0%** | $p = 9.84e-01$ ($d = -1.81$) |
| **BLAT** | `nsga2` | 2.8850 ± 0.2168 | 2.7280 ± 0.1790 | 57.973 ± 4.131 | 0.2826 | 100.0% | **100.0%** | $p = 5.26e-03$ ($d = 2.61$) |
| **BLAT** | `ppo` | 1.8780 ± 0.1490 | 1.6468 ± 0.1347 | 33.070 ± 2.162 | 0.1551 | 100.0% | **98.0%** | $p = 2.16e-06$ ($d = 12.66$) |
| **BLAT** | `adaptive_closed_loop` | **3.1530 ± 0.1536** | **3.1207 ± 0.0519** | 53.358 ± 1.303 | 0.3924 | 100.0% | **100.0%** | **Reference** |
| **GFP** | `random` | 3.2005 ± 0.4033 | 3.0207 ± 0.1614 | 15.174 ± 1.038 | 0.9366 | 100.0% | **0.0%** | $p = 1.56e-04$ ($d = 6.89$) |
| **GFP** | `greedy` | 2.6660 ± 0.1623 | 2.6533 ± 0.1945 | 22.909 ± 2.446 | 2.4399 | 100.0% | **0.0%** | $p = 8.97e-05$ ($d = 8.06$) |
| **GFP** | `ga` | 2.4295 ± 0.1529 | 2.3650 ± 0.1780 | 20.810 ± 1.337 | 2.5843 | 100.0% | **0.0%** | $p = 2.63e-05$ ($d = 10.79$) |
| **GFP** | `nsga2` | 2.3198 ± 0.3774 | 2.1810 ± 0.1478 | 18.345 ± 1.512 | 2.3611 | 100.0% | **0.0%** | $p = 6.81e-06$ ($d = 14.45$) |
| **GFP** | `ppo` | 3.3145 ± 0.1039 | 3.2726 ± 0.0501 | 13.538 ± 0.986 | 0.6542 | 100.0% | **0.0%** | $p = 2.78e-07$ ($d = 14.53$) |
| **GFP** | `adaptive_closed_loop` | **3.9462 ± 0.1258** | **3.9290 ± 0.0250** | 17.143 ± 0.173 | 0.1492 | 100.0% | **94.0%** | **Reference** |
| **GB1_FireProtDB** | `random` | 2.6014 ± 0.4875 | 2.2331 ± 0.3853 | 24.542 ± 0.233 | 0.6006 | 100.0% | **96.0%** | $p = 3.77e-05$ ($d = 10.02$) |
| **GB1_FireProtDB** | `greedy` | 2.8514 ± 0.6292 | 2.6306 ± 0.4798 | 37.612 ± 4.007 | 3.1269 | 100.0% | **100.0%** | $p = 1.66e-04$ ($d = 7.05$) |
| **GB1_FireProtDB** | `ga` | 3.1181 ± 0.4353 | 2.8949 ± 0.4968 | 33.072 ± 3.809 | 1.7989 | 100.0% | **98.0%** | $p = 2.86e-04$ ($d = 6.15$) |
| **GB1_FireProtDB** | `nsga2` | 2.8590 ± 1.1932 | 2.6440 ± 0.6225 | 28.934 ± 2.494 | 1.7438 | 100.0% | **100.0%** | $p = 4.85e-04$ ($d = 5.42$) |
| **GB1_FireProtDB** | `ppo` | 1.6236 ± 0.7929 | 0.8024 ± 0.1055 | 18.438 ± 1.387 | 0.4405 | 100.0% | **52.0%** | $p = 5.70e-10$ ($d = 48.91$) |
| **GB1_FireProtDB** | `adaptive_closed_loop` | **5.5692 ± 0.1246** | **5.3716 ± 0.0478** | 35.298 ± 1.357 | 0.7260 | 100.0% | **100.0%** | **Reference** |

## 2. Surrogate Calibration, Epistemic Uncertainty & Exploitation Resistance Audit

| Target | Held-Out Test Variants | Surrogate Spearman (ρ) | Surrogate Pearson (r) | Uncertainty–Error Spearman (ρ) | Expected Calibration Error (ECE) | Unregularized Exploitation Gap | EVANTHEA Regularized Gap | Exploitation Reduction |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **BLAT** | 1196 | **0.8175** | 0.8147 | **0.2017** | 0.4934 | 0.1764 | **0.1204** | **-31.8%** |
| **GFP** | 1500 | **0.6403** | 0.8772 | **0.3127** | 0.4326 | 0.6821 | **0.6690** | **-1.9%** |
| **GB1_FireProtDB** | 236 | **0.6067** | 0.6862 | **0.2363** | 0.6252 | 0.6348 | **0.4400** | **-30.7%** |
