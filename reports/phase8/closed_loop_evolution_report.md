# Phase 8: Unified Closed-Loop Protein Evolution Engine Report

Demonstrates end-to-end closed-loop execution of `EvolutionOrchestrator` connecting Phases 1–8 across **TEM-1 BLAT (`1BTL`)**, **avGFP (`1EMA`)**, and **Protein G / GB1 (`1PGA`, FireProtDB $\Delta\Delta G$)** with:
- **Adaptive Memory-Informed UCB Hotspot Proposal Updates** after every generation
- **Epistemic Uncertainty Regularization** preventing surrogate exploitation
- **Hardened Structural Quality Gates** grounded in experimental RCSB PDB crystal structures (`reject_mock_structures=True`, `require_reference_comparison=True`)
- **Bit-for-Bit Deterministic Replay & Fault-Tolerant Checkpointing**

---

# EVANTHEA Closed-Loop Evolution Experiment Report: `BLAT`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `111` (Memory Cache Hits Saved: `89`)
- **Best Uncertainty-Adjusted Fitness**: `2.6624` (Raw Surrogate: `2.8715`)
- **True Experimental Oracle Fitness (Top-1 / Top-10 Mean)**: `2.8553` / `3.0804` (Surrogate Exploitation Gap: `-0.1673`)
- **Final Pareto Hypervolume**: `51.9329`
- **Structural Quality Gate Pass Rate**: `100.0%`
- **Top Learned Hotspot Positions (1-indexed)**: `[186, 58, 199, 148, 190, 97, 98, 196, 51, 112]`

## 1. Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Fitness | Mean Fitness | Oracle Top-1 | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 5 | 15 | **1.3187** | 1.3424 | 2.8751 | 1 | 21.7742 | `[186, 58, 148, 281, 196]` |
| 1 | 14 | 26 | **2.3932** | 1.9036 | 4.3378 | 3 | 36.5600 | `[186, 58, 148, 281, 51]` |
| 2 | 25 | 35 | **2.5809** | 2.3718 | 4.3408 | 2 | 41.8733 | `[186, 58, 148, 51, 281]` |
| 3 | 39 | 41 | **2.5809** | 2.5543 | 4.3408 | 3 | 46.3605 | `[186, 58, 148, 51, 190]` |
| 4 | 54 | 46 | **2.5809** | 2.6017 | 4.3408 | 4 | 46.4269 | `[186, 58, 148, 190, 51]` |
| 5 | 68 | 52 | **2.5809** | 2.5790 | 4.2020 | 6 | 47.7793 | `[186, 58, 148, 190, 51]` |
| 6 | 82 | 58 | **2.6225** | 2.5640 | 3.3701 | 6 | 48.5310 | `[186, 58, 148, 199, 190]` |
| 7 | 89 | 71 | **2.6414** | 2.5839 | 3.3701 | 7 | 48.8181 | `[186, 58, 148, 190, 199]` |
| 8 | 102 | 78 | **2.6624** | 2.6016 | 3.3701 | 2 | 51.9329 | `[186, 58, 148, 199, 190]` |
| 9 | 111 | 89 | **2.6624** | 2.6111 | 3.3701 | 2 | 51.9329 | `[186, 58, 199, 148, 190]` |

## 2. Structurally Validated Candidate Archive (Evidence-Backed)

| Rank | Variant | Mutations | Gen | Adj Fitness (±Unc) | PLM Naturalness | Oracle Fitness | Structural Verdict | Evidence Type | pLDDT | RMSD (Å) | Contacts |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `BLAT_Q97E:T186C:L199V` | `Q97E:T186C:L199V` | 8 | **2.6624** (±0.321) | 2.410 | 2.8553 | `PASS` | `inferred` | 95.9 | 0.00 | 1.00 |
| 2 | `BLAT_N98Q:T186C:L199V` | `N98Q:T186C:L199V` | 9 | **2.6613** (±0.493) | 1.823 | 3.1581 | `PASS` | `inferred` | 95.9 | 0.00 | 1.00 |
| 3 | `BLAT_T186C:K190D:L199V` | `T186C:K190D:L199V` | 7 | **2.6414** (±0.367) | 1.461 | 3.0586 | `PASS` | `inferred` | 95.9 | 0.01 | 1.00 |
| 4 | `BLAT_T186C:L196I:L199V` | `T186C:L196I:L199V` | 8 | **2.6286** (±0.285) | 2.479 | 2.8542 | `PASS` | `inferred` | 95.9 | 0.00 | 1.00 |
| 5 | `BLAT_A148M:T186C:L199V` | `A148M:T186C:L199V` | 6 | **2.6225** (±0.509) | 1.581 | 3.1454 | `PASS` | `inferred` | 95.9 | 0.01 | 1.00 |
| 6 | `BLAT_F58Y:T186C:L199V` | `F58Y:T186C:L199V` | 8 | **2.6089** (±0.320) | 2.344 | 2.8384 | `PASS` | `inferred` | 95.9 | 0.00 | 1.00 |
| 7 | `BLAT_N98Q:T186C:K190D` | `N98Q:T186C:K190D` | 8 | **2.6035** (±0.377) | 1.121 | 3.3212 | `PASS` | `inferred` | 95.9 | 0.01 | 1.00 |
| 8 | `BLAT_S51D:A148M:T186C` | `S51D:A148M:T186C` | 2 | **2.5809** (±0.417) | 0.856 | 3.3701 | `PASS` | `inferred` | 95.9 | 0.01 | 1.00 |
| 9 | `BLAT_T186C:K190D:L199I` | `T186C:K190D:L199I` | 8 | **2.5664** (±0.457) | 1.727 | 3.1845 | `PASS` | `inferred` | 95.9 | 0.01 | 1.00 |
| 10 | `BLAT_Q97E:T186C:K190D` | `Q97E:T186C:K190D` | 6 | **2.5604** (±0.331) | 1.708 | 3.0184 | `PASS` | `inferred` | 95.9 | 0.01 | 1.00 |


---

# EVANTHEA Closed-Loop Evolution Experiment Report: `GFP`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `180` (Memory Cache Hits Saved: `7`)
- **Best Uncertainty-Adjusted Fitness**: `3.8547` (Raw Surrogate: `3.8549`)
- **True Experimental Oracle Fitness (Top-1 / Top-10 Mean)**: `4.0608` / `3.9118` (Surrogate Exploitation Gap: `-0.2362`)
- **Final Pareto Hypervolume**: `17.2503`
- **Structural Quality Gate Pass Rate**: `100.0%`
- **Top Learned Hotspot Positions (1-indexed)**: `[68, 180, 81, 76, 128, 223, 21, 232, 200, 80]`

## 1. Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Fitness | Mean Fitness | Oracle Top-1 | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 17 | 3 | **3.7559** | 3.5489 | 4.0296 | 2 | 13.5526 | `[68, 180, 76, 128, 223]` |
| 1 | 36 | 4 | **3.8122** | 3.6141 | 4.0501 | 1 | 16.4382 | `[68, 180, 128, 76, 81]` |
| 2 | 56 | 4 | **3.8122** | 3.6830 | 4.0863 | 1 | 16.4382 | `[68, 180, 128, 81, 76]` |
| 3 | 75 | 5 | **3.8187** | 3.7398 | 3.9888 | 3 | 16.9135 | `[68, 180, 128, 81, 76]` |
| 4 | 94 | 6 | **3.8187** | 3.7525 | 4.0334 | 4 | 16.9166 | `[68, 180, 81, 128, 76]` |
| 5 | 113 | 7 | **3.8296** | 3.7825 | 4.0334 | 5 | 17.0134 | `[68, 180, 81, 128, 76]` |
| 6 | 133 | 7 | **3.8296** | 3.7801 | 4.1569 | 5 | 17.0134 | `[68, 180, 81, 128, 76]` |
| 7 | 153 | 7 | **3.8418** | 3.7715 | 4.0869 | 5 | 17.1217 | `[68, 180, 81, 76, 128]` |
| 8 | 173 | 7 | **3.8547** | 3.7735 | 4.0869 | 4 | 17.2503 | `[68, 180, 81, 76, 128]` |
| 9 | 180 | 7 | **3.8547** | 3.7810 | 4.0869 | 4 | 17.2503 | `[68, 180, 81, 76, 128]` |

## 2. Structurally Validated Candidate Archive (Evidence-Backed)

| Rank | Variant | Mutations | Gen | Adj Fitness (±Unc) | PLM Naturalness | Oracle Fitness | Structural Verdict | Evidence Type | pLDDT | RMSD (Å) | Contacts |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `GFP_D21E:V68I:I128V` | `D21E:V68I:I128V` | 8 | **3.8547** (±0.274) | 2.045 | 4.0608 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 2 | `GFP_D21E:V68I:D76E` | `D21E:V68I:D76E` | 7 | **3.8418** (±0.271) | 1.788 | 3.9485 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 3 | `GFP_K3Q:D21E:V68I` | `K3Q:D21E:V68I` | 9 | **3.8404** (±0.276) | 1.478 | 4.0706 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 4 | `GFP_D21E:V68I:E111D` | `D21E:V68I:E111D` | 5 | **3.8296** (±0.270) | 1.708 | 3.8893 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 5 | `GFP_V68I:Q80E:R168K` | `V68I:Q80E:R168K` | 5 | **3.8261** (±0.360) | 1.883 | 3.8833 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 6 | `GFP_V68I:D76E:I128V` | `V68I:D76E:I128V` | 8 | **3.8203** (±0.266) | 2.125 | 3.8226 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 7 | `GFP_V68I:Q80E:E124D` | `V68I:Q80E:E124D` | 3 | **3.8187** (±0.360) | 1.836 | 3.8367 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 8 | `GFP_D21E:S28T:V68I` | `D21E:S28T:V68I` | 5 | **3.8135** (±0.270) | 1.505 | 4.0031 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 9 | `GFP_V68I:D76E:R168K` | `V68I:D76E:R168K` | 7 | **3.8130** (±0.359) | 1.862 | 3.7643 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |
| 10 | `GFP_V68I:I128V:D155E` | `V68I:I128V:D155E` | 1 | **3.8122** (±0.359) | 2.102 | 3.8389 | `PASS` | `inferred` | 94.0 | 0.01 | 1.00 |


---

# EVANTHEA Closed-Loop Evolution Experiment Report: `GB1_FireProtDB`

- **Algorithm**: `adaptive_closed_loop` | **Seed**: `42`
- **Generations Executed**: `9` | **Stopping Reason**: `max_generations_reached`
- **Unique Evaluations Used**: `143` (Memory Cache Hits Saved: `57`)
- **Best Uncertainty-Adjusted Fitness**: `4.4679` (Raw Surrogate: `4.8318`)
- **True Experimental Oracle Fitness (Top-1 / Top-10 Mean)**: `5.7810` / `5.3767` (Surrogate Exploitation Gap: `-0.9491`)
- **Final Pareto Hypervolume**: `36.8163`
- **Structural Quality Gate Pass Rate**: `100.0%`
- **Top Learned Hotspot Positions (1-indexed)**: `[349, 242, 238, 228, 276, 261, 1, 230, 239, 232]`

## 1. Generational Trajectory & Adaptive Learning Telemetry

| Gen | Unique Evals | Cache Hits | Best Adj Fitness | Mean Fitness | Oracle Top-1 | Pareto Size | Hypervolume | Top Hotspots |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| 0 | 8 | 12 | **3.1013** | 2.1777 | 4.2604 | 2 | 25.4413 | `[349, 242, 253, 238, 1]` |
| 1 | 27 | 13 | **3.5404** | 2.9955 | 5.0466 | 5 | 29.0623 | `[349, 242, 238, 1, 261]` |
| 2 | 46 | 14 | **3.5404** | 3.2024 | 5.6581 | 5 | 32.6399 | `[349, 242, 238, 228, 261]` |
| 3 | 63 | 17 | **3.8202** | 3.5046 | 5.6581 | 5 | 33.9089 | `[349, 242, 238, 228, 1]` |
| 4 | 81 | 19 | **4.0563** | 3.6866 | 5.6649 | 6 | 34.7805 | `[349, 242, 238, 228, 1]` |
| 5 | 96 | 24 | **4.0808** | 3.7727 | 5.6649 | 6 | 34.9453 | `[349, 242, 238, 228, 1]` |
| 6 | 104 | 36 | **4.4679** | 3.8467 | 5.7810 | 6 | 36.3963 | `[349, 242, 238, 228, 1]` |
| 7 | 117 | 43 | **4.4679** | 3.8313 | 5.7810 | 4 | 36.8043 | `[349, 242, 238, 228, 276]` |
| 8 | 133 | 47 | **4.4679** | 3.8626 | 5.9397 | 5 | 36.8163 | `[349, 242, 238, 228, 276]` |
| 9 | 143 | 57 | **4.4679** | 3.8785 | 5.9397 | 5 | 36.8163 | `[349, 242, 238, 228, 276]` |

## 2. Structurally Validated Candidate Archive (Evidence-Backed)

| Rank | Variant | Mutations | Gen | Adj Fitness (±Unc) | PLM Naturalness | Oracle Fitness | Structural Verdict | Evidence Type | pLDDT | RMSD (Å) | Contacts |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 1 | `GB1_FireProtDB_I232V:T242F:T349Y` | `I232V:T242F:T349Y` | 6 | **4.4679** (±1.260) | 0.634 | 5.7810 | `PASS` | `inferred` | 95.8 | 0.04 | 1.00 |
| 2 | `GB1_FireProtDB_K230R:I232V:T349Y` | `K230R:I232V:T349Y` | 7 | **4.2813** (±0.954) | 1.637 | 5.0166 | `PASS` | `inferred` | 95.9 | 0.02 | 1.00 |
| 3 | `GB1_FireProtDB_L238Y:T242F:T349Y` | `L238Y:T242F:T349Y` | 8 | **4.1067** (±1.315) | -0.158 | 5.9397 | `PASS` | `inferred` | 95.7 | 0.04 | 0.98 |
| 4 | `GB1_FireProtDB_T242F:D262E:T349Y` | `T242F:D262E:T349Y` | 5 | **4.0808** (±1.261) | 0.556 | 5.3660 | `PASS` | `inferred` | 95.8 | 0.04 | 0.98 |
| 5 | `GB1_FireProtDB_T242F:N261G:T349Y` | `T242F:N261G:T349Y` | 4 | **4.0563** (±1.096) | 0.102 | 5.6649 | `PASS` | `inferred` | 95.7 | 0.04 | 0.99 |
| 6 | `GB1_FireProtDB_T242F:G267C:T349Y` | `T242F:G267C:T349Y` | 7 | **4.0379** (±1.319) | -1.301 | 5.5367 | `PASS` | `inferred` | 95.8 | 0.04 | 0.99 |
| 7 | `GB1_FireProtDB_K230R:T242I:T349Y` | `K230R:T242I:T349Y` | 8 | **4.0087** (±0.905) | 0.898 | 4.8521 | `PASS` | `inferred` | 95.8 | 0.03 | 1.00 |
| 8 | `GB1_FireProtDB_L238F:T242F:T349Y` | `L238F:T242F:T349Y` | 4 | **3.9855** (±1.258) | 0.108 | 5.5359 | `PASS` | `inferred` | 95.8 | 0.04 | 0.98 |
| 9 | `GB1_FireProtDB_K230R:N261G:T349Y` | `K230R:N261G:T349Y` | 8 | **3.9414** (±0.846) | 1.105 | 4.9005 | `PASS` | `inferred` | 95.8 | 0.02 | 0.99 |
| 10 | `GB1_FireProtDB_K230R:T242F:T349Y` | `K230R:T242F:T349Y` | 6 | **3.9364** (±1.254) | 0.632 | 5.1734 | `PASS` | `inferred` | 95.8 | 0.04 | 1.00 |


---
