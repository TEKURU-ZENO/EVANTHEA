# Phase 8: Unified Closed-Loop Evolution Engine Reports (Zero Pseudo-Oracle)

Generated strictly using real single-mutant training (`order <= 1`) and `PLMClosedLoopSurrogate` (`EndToEndPLMPredictor` LoRA + Live `ESM-2` Conditional LLR).
All archives are frozen prior to post-hoc independent exact-match evaluation against real withheld multi-mutant DMS assays (`UNMEASURED` candidates explicitly preserved).

<!-- Section: GFP_DeNovo -->
# EVANTHEA Closed-Loop Evolution Report: `GFP`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `unconstrained_de_novo`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `163` (Memory Cache Hits Saved: `37`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `4.1453` (Raw Predicted: `4.2417`)
- **Final Pareto Hypervolume**: `18.9330`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[231, 39, 163, 73, 237, 175, 178, 105, 203, 184]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `0/10` MEASURED (`10` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `N/A (No Measured Exact Matches)`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 16 | 4 | **3.7895** | 3.8457 | 0.1507 | 0.000 | 2 | 10.6392 | `[39, 175, 73, 158, 231]` |
| 1 | 35 | 5 | **3.9764** | 3.8986 | 0.2265 | 1.792 | 2 | 17.0107 | `[73, 231, 178, 163, 32]` |
| 2 | 54 | 6 | **3.9764** | 3.9373 | 0.2496 | 1.792 | 3 | 17.0550 | `[73, 231, 178, 163, 111]` |
| 3 | 74 | 6 | **3.9764** | 3.9529 | 0.2584 | 1.792 | 3 | 17.0550 | `[73, 231, 178, 163, 111]` |
| 4 | 91 | 9 | **4.1453** | 4.0095 | 0.2567 | 1.792 | 5 | 18.6856 | `[39, 231, 184, 144, 163]` |
| 5 | 111 | 9 | **4.1453** | 4.0399 | 0.2479 | 1.792 | 5 | 18.6856 | `[39, 231, 163, 203, 237]` |
| 6 | 128 | 12 | **4.1453** | 4.0643 | 0.2583 | 1.792 | 5 | 18.7422 | `[231, 39, 163, 73, 178]` |
| 7 | 140 | 20 | **4.1453** | 4.0645 | 0.2534 | 1.792 | 6 | 18.7643 | `[231, 39, 163, 73, 237]` |
| 8 | 152 | 28 | **4.1453** | 4.0739 | 0.2517 | 1.813 | 5 | 18.8568 | `[231, 39, 163, 73, 237]` |
| 9 | 163 | 37 | **4.1453** | 4.0671 | 0.2492 | 1.813 | 3 | 18.9330 | `[231, 39, 163, 73, 237]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `Y39H:H231Y` | 4 | 4.1453 (±0.252) | 0.760 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 2 | `Y39F:H231Y` | 4 | 4.1306 (±0.409) | 0.632 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 3 | `Y39N:H231Y` | 9 | 4.1151 (±0.187) | 1.798 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |
| 4 | `V163I:H231Y` | 5 | 4.1144 (±0.301) | 0.270 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |
| 5 | `R73K:H231Y` | 6 | 4.1051 (±0.259) | 1.381 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 6 | `H231Y:Y237F` | 7 | 4.0976 (±0.320) | 1.318 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 7 | `S175T:H231Y` | 7 | 4.0867 (±0.182) | 0.794 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 8 | `L178I:H231Y` | 6 | 4.0744 (±0.322) | 0.609 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.00 | 1.00 |
| 9 | `V163I:S175T` | 8 | 4.0702 (±0.223) | -0.280 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |
| 10 | `N105S:H231Y` | 6 | 4.0699 (±0.265) | 1.285 | `UNMEASURED` | UNMEASURED | `PASS` | `inferred` | 0.01 | 1.00 |


---

<!-- Section: GFP_BlindLibrary -->
# EVANTHEA Closed-Loop Evolution Report: `GFP`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `blind_library_screening`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `8` | **Stopping Reason**: `pareto_hypervolume_converged (patience=4)`
- **Unique Evaluations Used**: `178` (Memory Cache Hits Saved: `2`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `4.0767` (Raw Predicted: `4.1686`)
- **Final Pareto Hypervolume**: `19.4007`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[158, 171, 233, 166, 90, 161, 184, 212, 188, 225]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `10/10` MEASURED (`0` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `4.0193`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 20 | 0 | **3.7093** | 3.3450 | 0.4145 | 0.596 | 4 | 11.5809 | `[175, 73, 158, 144, 105]` |
| 1 | 40 | 0 | **4.0109** | 3.7680 | 0.3542 | 1.545 | 2 | 16.7183 | `[175, 158, 73, 149, 90]` |
| 2 | 60 | 0 | **4.0451** | 3.9653 | 0.2965 | 1.778 | 1 | 17.8136 | `[158, 171, 166, 233, 90]` |
| 3 | 78 | 2 | **4.0451** | 3.9859 | 0.3382 | 1.778 | 1 | 17.8136 | `[158, 171, 166, 233, 90]` |
| 4 | 98 | 2 | **4.0767** | 3.9971 | 0.3556 | 2.286 | 3 | 19.4007 | `[158, 171, 166, 233, 90]` |
| 5 | 118 | 2 | **4.0767** | 3.9887 | 0.3834 | 2.286 | 3 | 19.4007 | `[158, 171, 233, 166, 90]` |
| 6 | 138 | 2 | **4.0767** | 3.9946 | 0.3566 | 2.286 | 3 | 19.4007 | `[158, 171, 233, 166, 90]` |
| 7 | 158 | 2 | **4.0767** | 4.0205 | 0.3620 | 2.286 | 3 | 19.4007 | `[158, 171, 233, 166, 90]` |
| 8 | 178 | 2 | **4.0767** | 4.0202 | 0.3883 | 2.286 | 3 | 19.4007 | `[158, 171, 233, 166, 90]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `N105D:I171V:Q204R:M233V` | 4 | 4.0767 (±0.389) | 1.282 | `MEASURED` | **3.5095** | `PASS` | `inferred` | 0.01 | 1.00 |
| 2 | `K166R:F223L:M233L:Y237F` | 2 | 4.0451 (±0.354) | 1.778 | `MEASURED` | **3.6299** | `PASS` | `inferred` | 0.01 | 1.00 |
| 3 | `I128V:K140R:N149D:M233V` | 7 | 4.0327 (±0.345) | 0.581 | `MEASURED` | **3.7588** | `PASS` | `inferred` | 0.00 | 1.00 |
| 4 | `I171V:Q184R:I188V` | 3 | 4.0259 (±0.250) | 0.501 | `MEASURED` | **3.8425** | `PASS` | `inferred` | 0.01 | 1.00 |
| 5 | `T62S:N149D:K158E` | 1 | 4.0109 (±0.254) | 1.220 | `MEASURED` | **3.5631** | `PASS` | `inferred` | 0.01 | 1.00 |
| 6 | `K101E:K158E:N170D:I171V` | 4 | 4.0036 (±0.397) | 0.332 | `MEASURED` | **3.6282** | `PASS` | `inferred` | 0.00 | 1.00 |
| 7 | `Y39F:I167V:I188V` | 7 | 4.0020 (±0.290) | 0.217 | `MEASURED` | **3.8127** | `PASS` | `inferred` | 0.01 | 1.00 |
| 8 | `V163A:F223Y:I229V` | 4 | 4.0001 (±0.242) | 0.131 | `MEASURED` | **4.0193** | `PASS` | `inferred` | 0.01 | 1.00 |
| 9 | `N149D:N164D:F165Y:I171V` | 7 | 3.9990 (±0.414) | 0.762 | `MEASURED` | **3.7265** | `PASS` | `inferred` | 0.00 | 1.00 |
| 10 | `K158E:I171V` | 2 | 3.9822 (±0.247) | 0.882 | `MEASURED` | **3.7728** | `PASS` | `inferred` | 0.00 | 1.00 |


---

<!-- Section: GB1_DeNovo -->
# EVANTHEA Closed-Loop Evolution Report: `GB1`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `unconstrained_de_novo`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `179` (Memory Cache Hits Saved: `13`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `2.4908` (Raw Predicted: `1.9809`)
- **Final Pareto Hypervolume**: `38.1086`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[250, 245, 255, 228, 268, 273, 266, 272, 262, 234]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `10/10` MEASURED (`0` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `2.1653`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 17 | 3 | **0.3581** | 1.0531 | 0.4613 | 0.000 | 3 | 9.9371 | `[250, 266, 273, 255, 268]` |
| 1 | 37 | 3 | **1.0563** | 1.2710 | 0.4397 | 0.000 | 2 | 11.4636 | `[250, 266, 273, 255, 268]` |
| 2 | 56 | 4 | **1.2977** | 1.3731 | 0.4589 | 0.000 | 2 | 12.5700 | `[250, 228, 255, 266, 268]` |
| 3 | 76 | 4 | **1.7191** | 1.4479 | 0.4392 | 1.544 | 1 | 18.6714 | `[245, 268, 250, 228, 255]` |
| 4 | 94 | 6 | **1.9325** | 1.5028 | 0.4337 | 3.702 | 1 | 25.8266 | `[245, 228, 268, 250, 255]` |
| 5 | 114 | 6 | **1.9325** | 1.4440 | 0.4174 | 4.272 | 2 | 27.4671 | `[245, 228, 268, 255, 250]` |
| 6 | 132 | 8 | **1.9325** | 1.4222 | 0.4397 | 4.272 | 2 | 27.4671 | `[245, 228, 268, 250, 255]` |
| 7 | 148 | 12 | **2.4908** | 1.5810 | 0.4753 | 6.681 | 2 | 38.1086 | `[250, 245, 255, 228, 268]` |
| 8 | 168 | 12 | **2.4908** | 1.5027 | 0.4490 | 6.681 | 2 | 38.1086 | `[250, 245, 255, 228, 268]` |
| 9 | 179 | 13 | **2.4908** | 1.5089 | 0.4495 | 6.681 | 2 | 38.1086 | `[250, 245, 255, 228, 268]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `E245K:A250E` | 7 | 2.4908 (±0.612) | 6.195 | `MEASURED` | **2.1653** | `PASS` | `inferred` | 0.01 | 1.00 |
| 2 | `E245K:V255A` | 7 | 2.2480 (±0.313) | 6.681 | `MEASURED` | **0.8791** | `PASS` | `inferred` | 0.02 | 1.00 |
| 3 | `Q228E:E245K` | 7 | 1.9729 (±0.466) | 4.184 | `MEASURED` | **0.9774** | `PASS` | `inferred` | 0.01 | 1.00 |
| 4 | `Q228K:A250E` | 7 | 1.9581 (±0.521) | 3.605 | `MEASURED` | **2.0377** | `PASS` | `inferred` | 0.01 | 1.00 |
| 5 | `Q228K:E245K` | 4 | 1.9325 (±0.508) | 3.702 | `MEASURED` | **0.9080** | `PASS` | `inferred` | 0.01 | 1.00 |
| 6 | `E245K:A250T` | 7 | 1.9043 (±0.506) | 1.572 | `MEASURED` | **1.8626** | `PASS` | `inferred` | 0.01 | 1.00 |
| 7 | `E245K:E268D` | 5 | 1.8282 (±0.318) | 2.399 | `MEASURED` | **1.1151** | `PASS` | `inferred` | 0.01 | 1.00 |
| 8 | `E245K:A250S` | 7 | 1.8088 (±0.408) | 0.726 | `MEASURED` | **1.3536** | `PASS` | `inferred` | 0.01 | 1.00 |
| 9 | `Q228K:V255A` | 5 | 1.7660 (±0.277) | 4.272 | `MEASURED` | **0.9029** | `PASS` | `inferred` | 0.02 | 1.00 |
| 10 | `E245K:D273E` | 9 | 1.7548 (±0.587) | 0.880 | `MEASURED` | **0.7503** | `PASS` | `inferred` | 0.01 | 1.00 |


---

<!-- Section: GB1_BlindLibrary -->
# EVANTHEA Closed-Loop Evolution Report: `GB1`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42` | **Search Mode**: `blind_library_screening`
- **Surrogate Backend**: `PLMClosedLoopSurrogate(E2E_LoRA[facebook/esm2_t30_150M_UR50D]+ESM2_Conditional_LLR+Bootstrap)`
- **Generations Executed**: `9` | **Stopping Reason**: `pareto_hypervolume_converged (patience=4)`
- **Unique Evaluations Used**: `179` (Memory Cache Hits Saved: `18`)
- **Best Uncertainty-Adjusted Fitness (Predicted)**: `1.2424` (Raw Predicted: `1.8892`)
- **Final Pareto Hypervolume**: `14.7198`
- **Template-Based Geometric Screen Pass Rate (`EvidenceType.INFERRED`)**: `100.0%`
- **Top Learned UCB Hotspot Positions (1-indexed)**: `[250, 266, 268, 228, 255, 273, 277, 251, 243, 239]`
- **Post-Hoc Independent Exact-Match Experimental Verification**: `10/10` MEASURED (`0` explicitly UNMEASURED) | **Best Exact Measured Experimental Fitness**: `2.0544`

## 1. Search-Time Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Pred | Mean Pred | Mean Epistemic σ | Best PLM LLR | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 20 | 0 | **0.0982** | -1.6082 | 0.7673 | 0.000 | 1 | 9.9125 | `[250, 266, 273, 255, 268]` |
| 1 | 38 | 2 | **0.8513** | 0.8442 | 0.5641 | 0.890 | 2 | 12.8473 | `[250, 266, 273, 255, 268]` |
| 2 | 56 | 4 | **0.8513** | 1.0161 | 0.6222 | 0.890 | 3 | 13.2630 | `[250, 266, 273, 255, 268]` |
| 3 | 74 | 6 | **0.8513** | 0.9796 | 0.6591 | 0.890 | 3 | 13.2630 | `[250, 266, 273, 255, 268]` |
| 4 | 91 | 9 | **0.9054** | 0.9815 | 0.6393 | 0.890 | 4 | 13.7773 | `[250, 266, 273, 255, 268]` |
| 5 | 110 | 10 | **1.2424** | 1.1429 | 0.5847 | 0.890 | 3 | 14.7198 | `[250, 266, 268, 228, 273]` |
| 6 | 127 | 13 | **1.2424** | 1.1054 | 0.6048 | 0.890 | 3 | 14.7198 | `[250, 266, 268, 228, 273]` |
| 7 | 146 | 14 | **1.2424** | 1.1780 | 0.5539 | 0.890 | 3 | 14.7198 | `[250, 266, 268, 228, 273]` |
| 8 | 163 | 17 | **1.2424** | 1.1584 | 0.5691 | 0.890 | 3 | 14.7198 | `[250, 266, 268, 228, 273]` |
| 9 | 179 | 18 | **1.2424** | 1.1773 | 0.5676 | 0.890 | 3 | 14.7198 | `[250, 266, 268, 228, 255]` |

## 2. Frozen Candidate Archive & Independent Exact-Match Experimental Audit

| Rank | Mutations | Gen | Adj Pred (±σ) | PLM LLR | Exp Status | Exact Measured Fitness | Screen Verdict | Screen Provenance | RMSD (Å) | Contact Pres. |
|:---:|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `Q228T:E268R` | 5 | 1.2424 (±0.365) | -0.436 | `MEASURED` | **1.3554** | `PASS` | `inferred` | 0.01 | 1.00 |
| 2 | `A250G:V255I` | 9 | 1.1778 (±0.373) | -3.517 | `MEASURED` | **1.6212** | `PASS` | `inferred` | 0.01 | 1.00 |
| 3 | `Q228T:A250H` | 4 | 0.9054 (±0.574) | -3.355 | `MEASURED` | **2.0544** | `PASS` | `inferred` | 0.01 | 1.00 |
| 4 | `Q228H:E268Q` | 1 | 0.8513 (±0.558) | -3.737 | `MEASURED` | **1.1618** | `PASS` | `inferred` | 0.00 | 1.00 |
| 5 | `A250V:E268L` | 2 | 0.8352 (±0.661) | -2.097 | `MEASURED` | **1.4383** | `PASS` | `inferred` | 0.01 | 1.00 |
| 6 | `L233I:K276R` | 4 | 0.8284 (±0.718) | -0.243 | `MEASURED` | **1.2271** | `PASS` | `inferred` | 0.00 | 1.00 |
| 7 | `E268Q:D273N` | 1 | 0.8032 (±0.302) | -6.009 | `MEASURED` | **1.5536** | `PASS` | `inferred` | 0.00 | 1.00 |
| 8 | `A250I:E268Q` | 1 | 0.7481 (±0.551) | -6.366 | `MEASURED` | **1.1827** | `PASS` | `inferred` | 0.01 | 1.00 |
| 9 | `V255I:E268R` | 7 | 0.7469 (±0.443) | -5.878 | `MEASURED` | **1.2253** | `PASS` | `inferred` | 0.01 | 1.00 |
| 10 | `Q228T:T251I` | 6 | 0.7214 (±0.481) | -0.893 | `MEASURED` | **1.1771** | `PASS` | `inferred` | 0.01 | 1.00 |


---
