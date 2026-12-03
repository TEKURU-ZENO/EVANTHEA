# Phase 8: Unified Closed-Loop Evolution Engine Reports (Zero Pseudo-Oracle, Masked ESM-2)

Generated strictly using replicate-grouped single-mutant training (`order <= 1`) and `PLMClosedLoopSurrogate` (`EndToEndPLMPredictor` LoRA + True Masked-Marginal/Conditional `ESM-2` LLR).
Candidate archives are exported frozen before independent exact-match evaluation; template screens explicitly exclude pseudo-pLDDT and carry `backbone_N_CA_C_O_plus_CB_only` scope warnings.

<!-- Section: GFP_DeNovo -->
# EVANTHEA Closed-Loop Evolution Report: `GFP`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `unconstrained_de_novo`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `9` | **Stopping Reason**: `pareto_hypervolume_converged (patience=4)`
- **Unique Evaluations Used**: `146` (Memory Cache Hits Saved: `54`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `4.1465` (Raw Predicted: `4.2417`)
- **Final Pareto Hypervolume**: `19.1076`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[39, 231, 163, 73, 175, 178, 203, 105, 221, 144]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `0/10` MEASURED (`10` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `N/A (No Measured Exact Matches)`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 16 | 4 | **3.9637** | 3.8417 | 0.1480 | 1.512 | 1 | 16.2727 | `[39, 231, 163, 73, 158]` |
| 1 | 35 | 5 | **4.1182** | 3.9861 | 0.2137 | 1.869 | 1 | 18.8481 | `[39, 231, 163, 25, 175]` |
| 2 | 55 | 5 | **4.1182** | 4.0093 | 0.2366 | 1.869 | 1 | 18.8481 | `[39, 231, 178, 163, 25]` |
| 3 | 74 | 6 | **4.1182** | 4.0204 | 0.2386 | 1.869 | 1 | 18.8481 | `[39, 231, 163, 178, 25]` |
| 4 | 93 | 7 | **4.1182** | 4.0430 | 0.2366 | 1.869 | 1 | 18.8481 | `[39, 231, 163, 73, 178]` |
| 5 | 110 | 10 | **4.1465** | 4.0698 | 0.2544 | 1.869 | 2 | 19.1076 | `[39, 231, 163, 73, 175]` |
| 6 | 122 | 18 | **4.1465** | 4.0723 | 0.2565 | 1.869 | 2 | 19.1076 | `[39, 231, 163, 73, 175]` |
| 7 | 136 | 24 | **4.1465** | 4.0702 | 0.2529 | 1.869 | 2 | 19.1076 | `[39, 231, 163, 73, 175]` |
| 8 | 143 | 37 | **4.1465** | 4.0725 | 0.2538 | 1.869 | 2 | 19.1076 | `[39, 231, 163, 73, 175]` |
| 9 | 146 | 54 | **4.1465** | 4.0725 | 0.2538 | 1.869 | 2 | 19.1076 | `[39, 231, 163, 73, 175]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `Y39H:H231Y` | 5 | 4.1465 (±0.251) | 0.780 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 2 | `Y39F:H231Y` | 5 | 4.1358 (±0.410) | 0.743 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 3 | `Y39N:H231Y` | 1 | 4.1182 (±0.188) | 1.869 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |
| 4 | `V163I:H231Y` | 3 | 4.1115 (±0.303) | 0.225 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |
| 5 | `R73K:H231Y` | 4 | 4.1041 (±0.261) | 1.376 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 6 | `S175T:H231Y` | 5 | 4.0813 (±0.181) | 0.677 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 7 | `L178I:H231Y` | 2 | 4.0764 (±0.322) | 0.653 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 8 | `N105S:H231Y` | 4 | 4.0711 (±0.265) | 1.309 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |
| 9 | `T203S:H231Y` | 5 | 4.0704 (±0.260) | 0.810 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |
| 10 | `V163I:S175T` | 4 | 4.0643 (±0.219) | -0.425 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |


---

<!-- Section: GFP_BlindLibrary -->
# EVANTHEA Closed-Loop Evolution Report: `GFP`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `blind_library_screening`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `180` (Memory Cache Hits Saved: `3`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `4.0549` (Raw Predicted: `4.2269`)
- **Final Pareto Hypervolume**: `19.0562`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[158, 161, 233, 153, 188, 62, 166, 90, 170, 128]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `10/10` MEASURED (`0` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `3.7588`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 20 | 0 | **3.7017** | 3.3450 | 0.4148 | 0.599 | 3 | 11.5368 | `[175, 73, 158, 144, 105]` |
| 1 | 40 | 0 | **4.0091** | 3.7680 | 0.3543 | 1.452 | 2 | 16.4765 | `[175, 73, 158, 149, 90]` |
| 2 | 60 | 0 | **4.0091** | 3.8853 | 0.3740 | 1.452 | 2 | 16.4765 | `[158, 188, 233, 166, 90]` |
| 3 | 80 | 0 | **4.0399** | 3.9788 | 0.3968 | 1.452 | 3 | 16.7555 | `[158, 161, 188, 90, 166]` |
| 4 | 100 | 0 | **4.0488** | 4.0146 | 0.4508 | 1.850 | 1 | 18.0414 | `[158, 161, 188, 166, 233]` |
| 5 | 119 | 1 | **4.0488** | 4.0233 | 0.4196 | 2.231 | 2 | 18.9959 | `[158, 161, 188, 233, 166]` |
| 6 | 137 | 3 | **4.0488** | 4.0235 | 0.4461 | 2.231 | 2 | 18.9959 | `[158, 161, 188, 233, 166]` |
| 7 | 157 | 3 | **4.0549** | 4.0070 | 0.4216 | 2.231 | 3 | 19.0562 | `[158, 161, 188, 233, 166]` |
| 8 | 177 | 3 | **4.0549** | 3.9950 | 0.3836 | 2.231 | 3 | 19.0562 | `[158, 161, 233, 153, 188]` |
| 9 | 180 | 3 | **4.0549** | 4.0056 | 0.3744 | 2.231 | 3 | 19.0562 | `[158, 161, 233, 153, 188]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `V150I:M153L:N164D` | 7 | 4.0549 (±0.316) | 1.206 | `MEASURED` | **3.6083** | `PASS` | `inferred` | 0.01 | 1.00 |
| 2 | `K166R:F223L:M233L:Y237F` | 4 | 4.0488 (±0.354) | 1.850 | `MEASURED` | **3.6299** | `PASS` | `inferred` | 0.01 | 1.00 |
| 3 | `Y39F:F165Y:K166E:N170D` | 9 | 4.0440 (±0.496) | 0.021 | `MEASURED` | **3.7233** | `PASS` | `inferred` | 0.01 | 1.00 |
| 4 | `I128V:K140R:N149D:M233V` | 3 | 4.0399 (±0.345) | 0.724 | `MEASURED` | **3.7588** | `PASS` | `inferred` | 0.00 | 1.00 |
| 5 | `M153L:N198D:I229V` | 8 | 4.0321 (±0.257) | 1.092 | `MEASURED` | **3.7270** | `PASS` | `inferred` | 0.00 | 1.00 |
| 6 | `T118A:I171V:A206T:D234E` | 6 | 4.0277 (±0.398) | 0.699 | `MEASURED` | **3.5557** | `PASS` | `inferred` | 0.01 | 1.00 |
| 7 | `T62S:N149D:K158E` | 1 | 4.0091 (±0.251) | 1.170 | `MEASURED` | **3.5631** | `PASS` | `inferred` | 0.01 | 1.00 |
| 8 | `K101E:K158E:N170D:I171V` | 3 | 4.0084 (±0.396) | 0.419 | `MEASURED` | **3.6282** | `PASS` | `inferred` | 0.00 | 1.00 |
| 9 | `K158E:I161V` | 3 | 3.9968 (±0.245) | 1.156 | `MEASURED` | **3.5800** | `PASS` | `inferred` | 0.01 | 1.00 |
| 10 | `K107E:H139R:N149D:N164D:Y182H:K214R:M233L` | 2 | 3.9869 (±0.755) | 0.478 | `MEASURED` | **3.6420** | `PASS` | `inferred` | 0.01 | 1.00 |


---

<!-- Section: GB1_DeNovo -->
# EVANTHEA Closed-Loop Evolution Report: `GB1`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `unconstrained_de_novo`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `178` (Memory Cache Hits Saved: `16`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `2.2172` (Raw Predicted: `1.9832`)
- **Final Pareto Hypervolume**: `36.0040`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[245, 255, 250, 228, 273, 268, 266, 236, 262, 248]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `10/10` MEASURED (`0` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `1.7689`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 17 | 3 | **0.9067** | 1.0532 | 0.4585 | 0.000 | 3 | 11.3904 | `[273, 250, 228, 266, 255]` |
| 1 | 36 | 4 | **1.3347** | 1.3110 | 0.4237 | 0.000 | 2 | 12.6256 | `[250, 273, 228, 266, 255]` |
| 2 | 53 | 7 | **1.3347** | 1.4000 | 0.4427 | 0.000 | 2 | 12.6256 | `[250, 273, 228, 245, 266]` |
| 3 | 71 | 9 | **1.5053** | 1.4873 | 0.4337 | 1.133 | 1 | 16.7955 | `[273, 250, 268, 255, 228]` |
| 4 | 90 | 10 | **1.5053** | 1.5227 | 0.4536 | 1.439 | 2 | 17.6273 | `[250, 273, 268, 255, 228]` |
| 5 | 110 | 10 | **1.6289** | 1.3765 | 0.4253 | 4.395 | 2 | 26.2843 | `[273, 250, 245, 255, 228]` |
| 6 | 128 | 12 | **1.6289** | 1.2769 | 0.3680 | 4.395 | 2 | 26.2843 | `[273, 250, 245, 255, 228]` |
| 7 | 147 | 13 | **2.2172** | 1.2667 | 0.3602 | 6.537 | 1 | 36.0040 | `[245, 255, 228, 273, 250]` |
| 8 | 166 | 14 | **2.2172** | 1.3409 | 0.3673 | 6.537 | 1 | 36.0040 | `[245, 255, 250, 228, 273]` |
| 9 | 178 | 16 | **2.2172** | 1.3391 | 0.3694 | 6.537 | 1 | 36.0040 | `[245, 255, 250, 228, 273]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `E245K:V255A` | 7 | 2.2172 (±0.341) | 6.537 | `MEASURED` | **0.8791** | `PASS` | `inferred` | 0.02 | 1.00 |
| 2 | `E245K:A250G` | 8 | 1.8132 (±0.442) | 1.107 | `MEASURED` | **1.7689** | `PASS` | `inferred` | 0.01 | 1.00 |
| 3 | `Q228K:V255A` | 7 | 1.8070 (±0.301) | 4.605 | `MEASURED` | **0.9029** | `PASS` | `inferred` | 0.02 | 1.00 |
| 4 | `A250T:V255A` | 8 | 1.6396 (±0.363) | 1.895 | `MEASURED` | **1.5468** | `PASS` | `inferred` | 0.02 | 1.00 |
| 5 | `E245Q:V255A` | 5 | 1.6289 (±0.273) | 2.674 | `MEASURED` | **1.0370** | `PASS` | `inferred` | 0.02 | 1.00 |
| 6 | `V255A:E268K` | 9 | 1.5568 (±0.326) | 2.022 | `MEASURED` | **1.1604** | `PASS` | `inferred` | 0.02 | 1.00 |
| 7 | `Q228E:V255A` | 5 | 1.5557 (±0.346) | 4.395 | `MEASURED` | **0.9664** | `PASS` | `inferred` | 0.02 | 1.00 |
| 8 | `A250G:V255A` | 9 | 1.5175 (±0.378) | 1.810 | `MEASURED` | **1.4665** | `PASS` | `inferred` | 0.02 | 1.00 |
| 9 | `V255A:E268Q` | 3 | 1.5053 (±0.284) | 1.133 | `MEASURED` | **1.4820** | `PASS` | `inferred` | 0.02 | 1.00 |
| 10 | `Q228R:V255A` | 6 | 1.5012 (±0.327) | 2.214 | `MEASURED` | **1.0644** | `PASS` | `inferred` | 0.02 | 1.00 |


---

<!-- Section: GB1_BlindLibrary -->
# EVANTHEA Closed-Loop Evolution Report: `GB1`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `blind_library_screening`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `177` (Memory Cache Hits Saved: `17`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `1.4591` (Raw Predicted: `1.8905`)
- **Final Pareto Hypervolume**: `20.7873`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[245, 250, 233, 228, 232, 266, 273, 255, 268, 277]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `10/10` MEASURED (`0` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `1.5013`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 20 | 0 | **0.0982** | -1.6079 | 0.7717 | 0.000 | 1 | 9.9125 | `[250, 266, 273, 255, 268]` |
| 1 | 40 | 0 | **0.8531** | 0.6335 | 0.5990 | 0.397 | 2 | 11.2564 | `[250, 266, 273, 255, 268]` |
| 2 | 59 | 1 | **0.8531** | 1.1163 | 0.5608 | 0.397 | 3 | 11.9429 | `[250, 266, 273, 255, 268]` |
| 3 | 76 | 4 | **0.8929** | 1.1500 | 0.5619 | 0.397 | 3 | 12.0011 | `[250, 266, 273, 255, 268]` |
| 4 | 92 | 8 | **0.8929** | 1.1615 | 0.5930 | 0.397 | 4 | 12.2543 | `[250, 266, 273, 255, 268]` |
| 5 | 111 | 9 | **1.3357** | 1.1233 | 0.5956 | 1.915 | 1 | 18.3062 | `[250, 232, 233, 266, 273]` |
| 6 | 129 | 11 | **1.3357** | 1.0570 | 0.5640 | 1.915 | 1 | 18.3062 | `[250, 232, 233, 266, 273]` |
| 7 | 147 | 13 | **1.4591** | 1.1605 | 0.5801 | 2.669 | 2 | 20.7873 | `[245, 250, 233, 232, 266]` |
| 8 | 166 | 14 | **1.4591** | 1.1786 | 0.5789 | 2.669 | 2 | 20.7873 | `[245, 250, 233, 228, 232]` |
| 9 | 177 | 17 | **1.4591** | 1.1830 | 0.5667 | 2.669 | 2 | 20.7873 | `[245, 250, 233, 228, 232]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `L233I:E245Q` | 7 | 1.4591 (±0.621) | 2.493 | `MEASURED` | **1.2385** | `PASS` | `inferred` | 0.00 | 1.00 |
| 2 | `I232L:L233I` | 5 | 1.3357 (±0.607) | 1.915 | `MEASURED` | **1.3089** | `PASS` | `inferred` | 0.00 | 1.00 |
| 3 | `Q228S:E245Q` | 8 | 1.3268 (±0.379) | 1.033 | `MEASURED` | **0.9818** | `PASS` | `inferred` | 0.01 | 1.00 |
| 4 | `Q228Y:L233I` | 7 | 1.2158 (±0.758) | 2.669 | `MEASURED` | **1.2685** | `PASS` | `inferred` | 0.01 | 1.00 |
| 5 | `Q228Y:A250S` | 9 | 1.0663 (±0.433) | -3.376 | `MEASURED` | **1.5013** | `PASS` | `inferred` | 0.01 | 1.00 |
| 6 | `Q228Y:E268K` | 8 | 0.9536 (±0.586) | -2.246 | `MEASURED` | **1.1099** | `PASS` | `inferred` | 0.01 | 1.00 |
| 7 | `Q228E:E268L` | 5 | 0.9434 (±0.626) | 0.171 | `MEASURED` | **1.3147** | `PASS` | `inferred` | 0.01 | 1.00 |
| 8 | `Q228H:E268Q` | 3 | 0.8929 (±0.557) | -3.459 | `MEASURED` | **1.1618** | `PASS` | `inferred` | 0.00 | 1.00 |
| 9 | `L233I:A250M` | 6 | 0.8856 (±0.645) | -1.820 | `MEASURED` | **1.4839** | `PASS` | `inferred` | 0.01 | 1.00 |
| 10 | `Q228E:V247I` | 6 | 0.8850 (±0.449) | -1.794 | `MEASURED` | **0.8293** | `PASS` | `inferred` | 0.01 | 1.00 |


---
