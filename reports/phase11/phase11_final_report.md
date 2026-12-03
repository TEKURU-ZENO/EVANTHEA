# Phase 11 Final Report: Unified Multi-Protein Benchmark & Cross-Target Synthesis

> [!IMPORTANT]
> Every dataset preserves its biological units and sign convention (`ddG` in `kcal/mol` `lower_is_better`; `dTm` in `°C` `higher_is_better`; ProteinGym DMS scores unpooled).
> `YAP1_HUMAN_Araya_2012` is evaluated as a **Frozen Phase 10 Benchmark Reference**, not an untouched external target.
> `YAP1` `external_frozen_reference` (`seed=42`, `val=0.15`, `max_test_eval=1500`) resolves to the exact same train/val/test split SHA-256 as `YAP1` `mutation_order` (`seed=42`); correlated tasks and duplicate splits are explicitly collapsed in `unique_split_tasks` and `cluster_weighted_*` columns below.
> `blind_library_screening` and `unconstrained_de_novo` remain strictly separated.

## 1. Cross-Target Model Summary (Raw & Cluster/Split-Deduplicated Ranks)

| Model | Raw Tasks | Unique Splits | Protein Clusters | Unsupported | Raw Mean Rank | Cluster-Weighted Rank | Raw Mean ρ | Cluster-Weighted ρ | Heterogeneity (SD ρ) | Mean NDCG@100 | Mean Coverage | Mean Unc-Err ρ |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **PLMClosedLoopSurrogate** | 18 | 17 | 6 | 6 | 1.44 | **1.58** | 0.7016 | **0.6923** | 0.1813 | 0.8736 | 100.0% | 0.2515 |
| **AdditiveSingleMutant** | 6 | 5 | 3 | 13 | 3.00 | **3.17** | 0.6155 | **0.6523** | 0.2211 | 0.7094 | 100.0% | N/A |
| **HistGradientBoosting** | 20 | 19 | 8 | 4 | 3.80 | **3.18** | 0.3866 | **0.3944** | 0.1640 | 0.7470 | 100.0% | N/A |
| **Ridge** | 20 | 19 | 8 | 4 | 4.05 | **3.73** | 0.3932 | **0.3952** | 0.1315 | 0.7468 | 100.0% | N/A |
| **TabularBootstrapSurrogate** | 18 | 17 | 6 | 6 | 3.67 | **3.82** | 0.4656 | **0.4262** | 0.3330 | 0.8096 | 100.0% | 0.1546 |
| **RandomForest** | 20 | 19 | 8 | 4 | 4.00 | **3.83** | 0.3887 | **0.3872** | 0.1540 | 0.7613 | 100.0% | N/A |
| **ESM2ZeroShot** | 20 | 19 | 8 | 4 | 4.65 | **4.18** | 0.3471 | **0.3552** | 0.1986 | 0.7067 | 100.0% | N/A |
| **RandomBaseline** | 20 | 19 | 8 | 4 | 7.10 | **6.69** | -0.0229 | **-0.0220** | 0.0776 | 0.6066 | 100.0% | N/A |

## 1B. Correlated Benchmark Task & Split-Overlap Audit

Multiple split protocols over the same protein (or single-protein FireProtDB subsets alongside `SPG1_STRSG_Olson_2014`) are **not** independent targets. Specifically, `YAP1_HUMAN_Araya_2012` `external_frozen_reference` and `mutation_order` share identical `train/val/test` SHA-256 hashes under `seed=42`, so deduplicated unique splits count them once and protein clusters group views by biological family:

| Dataset | Protocol | Biological Cluster | Split Uniqueness |
|---|---|---|---|
| `BLAT_ECOLX_Firnberg_2014` | `position_held_out` | `cluster_tem1_p62593` | `UNIQUE` |
| `BLAT_ECOLX_Firnberg_2014` | `replicate_grouped` | `cluster_tem1_p62593` | `UNIQUE` |
| `FireProtDB_dTm_v2` | `family_held_out` | `cluster_fireprot_multi_dtm` | `UNIQUE` |
| `FireProtDB_dTm_v2__P00720` | `position_held_out` | `cluster_t4lysozyme_p00720` | `UNIQUE` |
| `FireProtDB_dTm_v2__P00720` | `replicate_grouped` | `cluster_t4lysozyme_p00720` | `UNIQUE` |
| `FireProtDB_ddG_v2` | `family_held_out` | `cluster_fireprot_multi_ddg` | `UNIQUE` |
| `FireProtDB_ddG_v2__P00644` | `position_held_out` | `cluster_barnase_p00644` | `UNIQUE` |
| `FireProtDB_ddG_v2__P00644` | `replicate_grouped` | `cluster_barnase_p00644` | `UNIQUE` |
| `FireProtDB_ddG_v2__P06654` | `position_held_out` | `cluster_gb1_p06654` | `UNIQUE` |
| `FireProtDB_ddG_v2__P06654` | `replicate_grouped` | `cluster_gb1_p06654` | `UNIQUE` |
| `GFP_AEQVI_Sarkisyan_2016` | `mutation_order` | `cluster_gfp_p42212` | `UNIQUE` |
| `GFP_AEQVI_Sarkisyan_2016` | `position_held_out` | `cluster_gfp_p42212` | `UNIQUE` |
| `GFP_AEQVI_Sarkisyan_2016` | `replicate_grouped` | `cluster_gfp_p42212` | `UNIQUE` |
| `SPG1_STRSG_Olson_2014` | `mutation_order` | `cluster_gb1_p06654` | `UNIQUE` |
| `SPG1_STRSG_Olson_2014` | `position_held_out` | `cluster_gb1_p06654` | `UNIQUE` |
| `SPG1_STRSG_Olson_2014` | `replicate_grouped` | `cluster_gb1_p06654` | `UNIQUE` |
| `YAP1_HUMAN_Araya_2012` | `external_frozen_reference` | `cluster_yap1_p46937` | `UNIQUE` |
| `YAP1_HUMAN_Araya_2012` | `mutation_order` | `cluster_yap1_p46937` | `YAP1_HUMAN_Araya_2012::external_frozen_reference` |
| `YAP1_HUMAN_Araya_2012` | `position_held_out` | `cluster_yap1_p46937` | `UNIQUE` |
| `YAP1_HUMAN_Araya_2012` | `replicate_grouped` | `cluster_yap1_p46937` | `UNIQUE` |

## 2. Generalization Test: `PLMClosedLoopSurrogate` vs. `TabularBootstrapSurrogate`

| Dataset | Protocol | Tabular ρ | PLM ρ | Δρ (PLM - Tab) | Tabular NDCG@100 | PLM NDCG@100 | Winner |
|---|---|---:|---:|---:|---:|---:|---|
| `BLAT_ECOLX_Firnberg_2014` | `position_held_out` | 0.2463 | 0.7820 | **+0.5357** | 0.5760 | 0.7441 | `PLMClosedLoopSurrogate` |
| `BLAT_ECOLX_Firnberg_2014` | `replicate_grouped` | 0.8096 | 0.8889 | **+0.0793** | 0.8199 | 0.8794 | `PLMClosedLoopSurrogate` |
| `FireProtDB_dTm_v2__P00720` | `position_held_out` | 0.0769 | 0.1628 | **+0.0859** | 0.9695 | 0.9704 | `PLMClosedLoopSurrogate` |
| `FireProtDB_dTm_v2__P00720` | `replicate_grouped` | 0.4738 | 0.7431 | **+0.2693** | 0.9655 | 0.9767 | `PLMClosedLoopSurrogate` |
| `FireProtDB_ddG_v2__P00644` | `position_held_out` | -0.2122 | 0.6536 | **+0.8658** | 0.8231 | 0.9616 | `PLMClosedLoopSurrogate` |
| `FireProtDB_ddG_v2__P00644` | `replicate_grouped` | 0.5422 | 0.8177 | **+0.2755** | 0.9719 | 0.9865 | `PLMClosedLoopSurrogate` |
| `FireProtDB_ddG_v2__P06654` | `position_held_out` | 0.0767 | 0.6139 | **+0.5373** | 0.8226 | 0.9570 | `PLMClosedLoopSurrogate` |
| `FireProtDB_ddG_v2__P06654` | `replicate_grouped` | 0.6565 | 0.8207 | **+0.1642** | 0.9368 | 0.9711 | `PLMClosedLoopSurrogate` |
| `GFP_AEQVI_Sarkisyan_2016` | `mutation_order` | 0.7474 | 0.7246 | **-0.0228** | 0.9148 | 0.9138 | `TabularBootstrapSurrogate` |
| `GFP_AEQVI_Sarkisyan_2016` | `position_held_out` | 0.2633 | 0.4549 | **+0.1916** | 0.8503 | 0.9174 | `PLMClosedLoopSurrogate` |
| `GFP_AEQVI_Sarkisyan_2016` | `replicate_grouped` | 0.7958 | 0.8690 | **+0.0732** | 0.9434 | 0.9526 | `PLMClosedLoopSurrogate` |
| `SPG1_STRSG_Olson_2014` | `mutation_order` | 0.9165 | 0.9186 | **+0.0020** | 0.9661 | 0.9639 | `PLMClosedLoopSurrogate` |
| `SPG1_STRSG_Olson_2014` | `position_held_out` | 0.1693 | 0.6248 | **+0.4556** | 0.6962 | 0.8717 | `PLMClosedLoopSurrogate` |
| `SPG1_STRSG_Olson_2014` | `replicate_grouped` | 0.7326 | 0.8310 | **+0.0984** | 0.9420 | 0.9625 | `PLMClosedLoopSurrogate` |
| `YAP1_HUMAN_Araya_2012` | `external_frozen_reference` | 0.6562 | 0.6676 | **+0.0115** | 0.6485 | 0.6696 | `PLMClosedLoopSurrogate` |
| `YAP1_HUMAN_Araya_2012` | `mutation_order` | 0.6562 | 0.6676 | **+0.0115** | 0.6485 | 0.6696 | `PLMClosedLoopSurrogate` |
| `YAP1_HUMAN_Araya_2012` | `position_held_out` | 0.0421 | 0.5804 | **+0.5383** | 0.4010 | 0.6255 | `PLMClosedLoopSurrogate` |
| `YAP1_HUMAN_Araya_2012` | `replicate_grouped` | 0.7318 | 0.8078 | **+0.0760** | 0.6770 | 0.7313 | `PLMClosedLoopSurrogate` |

## 3. Per-Target & Per-Assay Predictor Benchmark Matrix

| Dataset | Assay Property | Protocol | Model | Status | Coverage | Spearman ρ | RMSE | NDCG@100 | Unc-Err ρ | PI95 Cov |
|---|---|---|---|---|---:|---:|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0376** | 1.3080 | 0.6071 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **0.7359** | 0.9535 | 0.9196 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `Ridge` | `COMPLETED` | 100.0% | **0.3379** | 1.2663 | 0.5294 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `RandomForest` | `COMPLETED` | 100.0% | **0.3333** | 1.2122 | 0.8577 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.2344** | 1.2314 | 0.5935 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.7474** | 0.8341 | 0.9148 | 0.5700 | 0.7760 |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.1052** | 1.2897 | 0.4628 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `mutation_order` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.7246** | 0.9512 | 0.9138 | 0.5862 | 0.7967 |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0329** | 1.2437 | 0.8227 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.3727** | 0.6864 | 0.9310 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.3115** | 0.7098 | 0.9259 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.3347** | 0.7026 | 0.9310 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.2633** | 0.7518 | 0.8503 | 0.1172 | 0.7348 |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.0446** | 1.2671 | 0.6997 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `position_held_out` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.4549** | 0.6516 | 0.9174 | 0.3200 | 0.9014 |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0285** | 1.3603 | 0.5226 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **0.2285** | 1.6784 | 0.3206 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `Ridge` | `COMPLETED` | 100.0% | **0.6091** | 0.8297 | 0.9216 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `RandomForest` | `COMPLETED` | 100.0% | **0.6047** | 0.8093 | 0.8986 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.6110** | 0.8030 | 0.9161 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.7958** | 0.7901 | 0.9434 | 0.0076 | 0.3980 |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.0477** | 1.4831 | 0.3834 | N/A | N/A |
| `GFP_AEQVI_Sarkisyan_2016` | `fluorescence` | `replicate_grouped` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.8690** | 0.3988 | 0.9526 | 0.0668 | 0.9760 |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0174** | 2.9381 | 0.4460 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **0.8792** | 1.3816 | 0.9756 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `Ridge` | `COMPLETED` | 100.0% | **0.3518** | 2.4372 | 0.6251 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `RandomForest` | `COMPLETED` | 100.0% | **0.2831** | 2.2477 | 0.6702 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.2725** | 2.2765 | 0.6525 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.9165** | 1.1141 | 0.9661 | 0.4028 | 0.7640 |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.2705** | 5.1908 | 0.7190 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `mutation_order` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.9186** | 1.2849 | 0.9639 | 0.4900 | 0.8413 |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0434** | 2.8502 | 0.6235 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.5308** | 2.4469 | 0.8313 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.5638** | 2.0718 | 0.8526 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.5405** | 2.1879 | 0.8399 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.1693** | 2.5206 | 0.6962 | 0.1168 | 0.1866 |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.5190** | 2.5764 | 0.8293 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `position_held_out` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.6248** | 1.9565 | 0.8717 | 0.2422 | 0.5789 |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0978** | 2.5373 | 0.7409 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **N/A** | 1.7924 | 0.7009 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `Ridge` | `COMPLETED` | 100.0% | **0.3524** | 1.7788 | 0.8293 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `RandomForest` | `COMPLETED` | 100.0% | **0.3664** | 1.7316 | 0.8491 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.3620** | 1.7137 | 0.8311 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.7326** | 1.1139 | 0.9420 | 0.0666 | 0.4331 |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.1237** | 5.0298 | 0.8310 | N/A | N/A |
| `SPG1_STRSG_Olson_2014` | `binding_enrichment` | `replicate_grouped` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.8310** | 0.7937 | 0.9625 | 0.0868 | 0.8981 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0159** | 1.5706 | 0.1969 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **0.6583** | 0.7126 | 0.7116 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `Ridge` | `COMPLETED` | 100.0% | **0.2169** | 0.7948 | 0.4411 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `RandomForest` | `COMPLETED` | 100.0% | **0.2133** | 0.8184 | 0.4190 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.1872** | 0.8411 | 0.4359 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.6562** | 0.6744 | 0.6485 | 0.1516 | 0.5900 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.4788** | 1.1503 | 0.3803 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `mutation_order` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.6676** | 0.6728 | 0.6696 | 0.1697 | 0.7080 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0551** | 4.8677 | 0.3611 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.3394** | 0.7040 | 0.5571 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.1891** | 0.7764 | 0.4415 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.1578** | 0.8247 | 0.4091 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.0421** | 0.8090 | 0.4010 | 0.0333 | 0.5601 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.6551** | 1.0727 | 0.6901 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `position_held_out` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.5804** | 0.7045 | 0.6255 | 0.1152 | 0.7801 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0183** | 4.6291 | 0.2634 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **0.5327** | 0.7769 | 0.6173 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `Ridge` | `COMPLETED` | 100.0% | **0.1318** | 0.7887 | 0.3834 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `RandomForest` | `COMPLETED` | 100.0% | **0.2011** | 0.7771 | 0.3929 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.2428** | 0.7738 | 0.3801 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.7318** | 0.6625 | 0.6770 | 0.2506 | 0.3700 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.4664** | 1.3119 | 0.3680 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `replicate_grouped` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.8078** | 0.5431 | 0.7313 | 0.2620 | 0.8353 |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `RandomBaseline` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `Ridge` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `RandomForest` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `HistGradientBoosting` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `TabularBootstrapSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `ESM2ZeroShot` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `mutation_order` | `PLMClosedLoopSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0127** | 1.3316 | 0.4225 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.3995** | 0.4490 | 0.6163 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.4273** | 0.4229 | 0.6298 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.4194** | 0.4248 | 0.6275 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.2463** | 0.4888 | 0.5760 | 0.0095 | 0.2326 |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.6211** | 0.7140 | 0.5859 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `position_held_out` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.7820** | 0.3280 | 0.7441 | 0.1639 | 0.8079 |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0823** | 0.7719 | 0.2946 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **N/A** | 0.4539 | 0.4251 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `Ridge` | `COMPLETED` | 100.0% | **0.4109** | 0.4149 | 0.6405 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `RandomForest` | `COMPLETED` | 100.0% | **0.4134** | 0.4143 | 0.6179 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.4297** | 0.4097 | 0.6430 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.8096** | 0.3319 | 0.8199 | 0.2649 | 0.4519 |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.6955** | 0.6806 | 0.7251 | N/A | N/A |
| `BLAT_ECOLX_Firnberg_2014` | `antibiotic_resistance` | `replicate_grouped` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.8889** | 0.2279 | 0.8794 | 0.2865 | 0.8801 |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `RandomBaseline` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `Ridge` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `RandomForest` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `HistGradientBoosting` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `TabularBootstrapSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `ESM2ZeroShot` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `mutation_order` | `PLMClosedLoopSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0222** | 2.3642 | 0.8101 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.5168** | 1.1821 | 0.9358 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.5273** | 0.9931 | 0.9327 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.5333** | 1.0311 | 0.9262 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.0767** | 1.3740 | 0.8226 | -0.2425 | 0.5561 |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.2410** | 3.1510 | 0.9042 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `position_held_out` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.6139** | 0.8313 | 0.9570 | 0.2952 | 0.8663 |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.1080** | 2.4664 | 0.7432 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **N/A** | 1.4176 | 0.8024 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `Ridge` | `COMPLETED` | 100.0% | **0.4947** | 1.2283 | 0.9125 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `RandomForest` | `COMPLETED` | 100.0% | **0.4493** | 1.2025 | 0.9163 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.4576** | 1.1907 | 0.9129 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.6565** | 1.1950 | 0.9368 | 0.2863 | 0.5500 |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.2300** | 4.4171 | 0.8864 | N/A | N/A |
| `FireProtDB_ddG_v2__P06654` | `thermodynamic_stability_ddg` | `replicate_grouped` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.8207** | 0.8060 | 0.9711 | 0.5246 | 0.9071 |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `RandomBaseline` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `Ridge` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `RandomForest` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `HistGradientBoosting` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `TabularBootstrapSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `ESM2ZeroShot` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `mutation_order` | `PLMClosedLoopSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.2324** | 3.8911 | 0.8276 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.5193** | 1.4145 | 0.9414 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.6350** | 1.3643 | 0.9467 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.6634** | 1.3462 | 0.9482 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **-0.2122** | 2.0113 | 0.8231 | 0.0526 | 0.4786 |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.3763** | 3.1145 | 0.9176 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `position_held_out` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.6536** | 1.2827 | 0.9616 | 0.3056 | 0.8803 |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0935** | 3.6054 | 0.9318 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **N/A** | 1.9892 | 0.9338 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `Ridge` | `COMPLETED` | 100.0% | **0.4934** | 1.6255 | 0.9571 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `RandomForest` | `COMPLETED` | 100.0% | **0.5768** | 1.5905 | 0.9708 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.5626** | 1.5840 | 0.9695 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.5422** | 1.8830 | 0.9719 | 0.4367 | 0.5301 |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.4046** | 2.6491 | 0.9603 | N/A | N/A |
| `FireProtDB_ddG_v2__P00644` | `thermodynamic_stability_ddg` | `replicate_grouped` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.8177** | 1.1163 | 0.9865 | 0.4494 | 0.9036 |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `RandomBaseline` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `Ridge` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `RandomForest` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `HistGradientBoosting` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `TabularBootstrapSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `ESM2ZeroShot` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `mutation_order` | `PLMClosedLoopSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.1306** | 17.8401 | 0.9588 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.6143** | 4.8019 | 0.9810 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.6267** | 4.5188 | 0.9878 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.6579** | 4.4815 | 0.9792 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.0769** | 5.2188 | 0.9695 | -0.0805 | 0.3387 |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.4108** | 8.0648 | 0.9692 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `position_held_out` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.1628** | 5.3197 | 0.9704 | -0.0159 | 0.5806 |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0498** | 10.5234 | 0.9290 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **N/A** | 4.1489 | 0.9330 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `Ridge` | `COMPLETED` | 100.0% | **0.2615** | 4.1261 | 0.9196 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `RandomForest` | `COMPLETED` | 100.0% | **0.2742** | 4.6352 | 0.9432 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.2216** | 4.1802 | 0.9506 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.4738** | 3.4969 | 0.9655 | 0.1880 | 0.5000 |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.1238** | 8.4944 | 0.8654 | N/A | N/A |
| `FireProtDB_dTm_v2__P00720` | `thermal_stability_dtm` | `replicate_grouped` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.7431** | 2.6617 | 0.9767 | 0.0098 | 0.8478 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `RandomBaseline` | `COMPLETED` | 100.0% | **-0.0159** | 1.5706 | 0.1969 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `AdditiveSingleMutant` | `COMPLETED` | 100.0% | **0.6583** | 0.7126 | 0.7116 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `Ridge` | `COMPLETED` | 100.0% | **0.2169** | 0.7948 | 0.4411 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `RandomForest` | `COMPLETED` | 100.0% | **0.2133** | 0.8184 | 0.4190 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.1872** | 0.8411 | 0.4359 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `TabularBootstrapSurrogate` | `COMPLETED` | 100.0% | **0.6562** | 0.6744 | 0.6485 | 0.1516 | 0.5900 |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.4788** | 1.1503 | 0.3803 | N/A | N/A |
| `YAP1_HUMAN_Araya_2012` | `binding_activity` | `external_frozen_reference` | `PLMClosedLoopSurrogate` | `COMPLETED` | 100.0% | **0.6676** | 0.6728 | 0.6696 | 0.1697 | 0.7080 |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0178** | 8.7243 | 0.6142 | N/A | N/A |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.3339** | 2.1607 | 0.7069 | N/A | N/A |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.3206** | 2.1628 | 0.6926 | N/A | N/A |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.3422** | 2.1471 | 0.6912 | N/A | N/A |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `TabularBootstrapSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `ESM2ZeroShot` | `COMPLETED` | 100.0% | **0.3388** | 3.6526 | 0.7025 | N/A | N/A |
| `FireProtDB_ddG_v2` | `thermodynamic_stability_ddg` | `family_held_out` | `PLMClosedLoopSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `RandomBaseline` | `COMPLETED` | 100.0% | **0.0646** | 27.7123 | 0.8182 | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `AdditiveSingleMutant` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `Ridge` | `COMPLETED` | 100.0% | **0.3597** | 5.9578 | 0.8349 | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `RandomForest` | `COMPLETED` | 100.0% | **0.2445** | 6.2657 | 0.8612 | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `HistGradientBoosting` | `COMPLETED` | 100.0% | **0.3134** | 6.0815 | 0.8665 | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `TabularBootstrapSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `ESM2ZeroShot` | `COMPLETED` | 99.4% | **0.3102** | 9.8198 | 0.8723 | N/A | N/A |
| `FireProtDB_dTm_v2` | `thermal_stability_dtm` | `family_held_out` | `PLMClosedLoopSurrogate` | `UNSUPPORTED` | 0.0% | N/A | N/A | N/A | N/A | N/A |

## 4. Leave-One-Target-Out Sensitivity

| Dropped Dataset | Top-1 Model | Top-1 Mean Rank | Top-5 Model Ordering |
|---|---|---:|---|
| `BLAT_ECOLX_Firnberg_2014` | `PLMClosedLoopSurrogate` | 1.50 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > TabularBootstrapSurrogate > HistGradientBoosting > Ridge` |
| `FireProtDB_dTm_v2` | `PLMClosedLoopSurrogate` | 1.44 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > TabularBootstrapSurrogate > HistGradientBoosting > RandomForest` |
| `FireProtDB_dTm_v2__P00720` | `PLMClosedLoopSurrogate` | 1.25 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > TabularBootstrapSurrogate > HistGradientBoosting > Ridge` |
| `FireProtDB_ddG_v2` | `PLMClosedLoopSurrogate` | 1.44 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > TabularBootstrapSurrogate > HistGradientBoosting > RandomForest` |
| `FireProtDB_ddG_v2__P00644` | `PLMClosedLoopSurrogate` | 1.44 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > TabularBootstrapSurrogate > Ridge > HistGradientBoosting` |
| `FireProtDB_ddG_v2__P06654` | `PLMClosedLoopSurrogate` | 1.50 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > TabularBootstrapSurrogate > HistGradientBoosting > RandomForest` |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | 1.40 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > HistGradientBoosting > TabularBootstrapSurrogate > RandomForest` |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | 1.53 | `PLMClosedLoopSurrogate > AdditiveSingleMutant > HistGradientBoosting > TabularBootstrapSurrogate > Ridge` |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | 1.50 | `PLMClosedLoopSurrogate > HistGradientBoosting > RandomForest > AdditiveSingleMutant > TabularBootstrapSurrogate` |

## 5A. Multi-Target Search Benchmark — Blind Library Screening (Separated)

| Dataset | Surrogate | Algorithm | Memory | Status | Coverage | Measured Archive Mean (±CI95) | Top-5% Hit | Beat Single | Holm $p$ ($d_z$) |
|---|---|---|:---:|---|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `random` | `True` | `COMPLETED` | 100.0% | 3.6529 ± 0.0451 | 25.0% | 0.0% | $p=1.62e-02$ ($d_z=1.21$) |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `greedy` | `True` | `COMPLETED` | 100.0% | 3.6217 ± 0.0417 | 16.0% | 0.0% | $p=8.71e-03$ ($d_z=1.46$) |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `ga` | `True` | `COMPLETED` | 100.0% | 3.6740 ± 0.0250 | 25.0% | 0.0% | $p=1.21e-02$ ($d_z=1.36$) |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 100.0% | 3.6225 ± 0.0560 | 18.0% | 1.0% | $p=2.18e-02$ ($d_z=1.09$) |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 100.0% | 3.6486 ± 0.0321 | 19.0% | 1.0% | $p=1.34e-02$ ($d_z=1.30$) |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `ppo` | `True` | `COMPLETED` | 100.0% | 3.6089 ± 0.0616 | 17.0% | 0.0% | $p=2.18e-02$ ($d_z=1.08$) |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 100.0% | 3.6869 ± 0.0290 | 21.0% | 0.0% | $p=6.37e-02$ ($d_z=0.67$) |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 100.0% | 3.7488 ± 0.0318 | 39.0% | 0.0% | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `random` | `True` | `COMPLETED` | 100.0% | 3.6132 ± 0.0374 | 17.0% | 0.0% | $p=9.97e-02$ ($d_z=0.86$) |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `greedy` | `True` | `COMPLETED` | 100.0% | 3.6318 ± 0.0377 | 18.0% | 0.0% | $p=9.97e-02$ ($d_z=0.83$) |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `ga` | `True` | `COMPLETED` | 100.0% | 3.5534 ± 0.0897 | 16.0% | 0.0% | $p=5.55e-02$ ($d_z=1.04$) |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 100.0% | 3.5980 ± 0.0562 | 24.0% | 0.0% | $p=9.97e-02$ ($d_z=0.89$) |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 100.0% | 3.6521 ± 0.0435 | 20.0% | 0.0% | $p=2.70e-01$ ($d_z=0.52$) |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `ppo` | `True` | `COMPLETED` | 100.0% | 3.5968 ± 0.0506 | 16.0% | 0.0% | $p=3.25e-02$ ($d_z=1.18$) |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 100.0% | 3.6675 ± 0.0264 | 19.0% | 0.0% | $p=2.70e-01$ ($d_z=0.46$) |
| `GFP_AEQVI_Sarkisyan_2016` | `PLMClosedLoopSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 100.0% | 3.6908 ± 0.0232 | 31.0% | 0.0% | **Reference** |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `random` | `True` | `COMPLETED` | 100.0% | 1.1234 ± 0.1354 | 41.0% | 3.0% | $p=1.23e-03$ ($d_z=1.90$) |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `greedy` | `True` | `COMPLETED` | 100.0% | 1.9118 ± 0.1200 | 99.0% | 17.0% | $p=3.97e-03$ ($d_z=-1.51$) |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `ga` | `True` | `COMPLETED` | 100.0% | 1.6471 ± 0.2172 | 87.0% | 9.0% | $p=1.00e+00$ ($d_z=-0.19$) |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 100.0% | 1.6284 ± 0.1760 | 87.0% | 11.0% | $p=1.00e+00$ ($d_z=-0.15$) |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 100.0% | 1.4046 ± 0.1628 | 65.0% | 6.0% | $p=4.34e-01$ ($d_z=0.50$) |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `ppo` | `True` | `COMPLETED` | 100.0% | 1.0943 ± 0.1139 | 38.0% | 2.0% | $p=1.08e-03$ ($d_z=1.97$) |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 100.0% | 1.1670 ± 0.1428 | 37.0% | 1.0% | $p=3.50e-03$ ($d_z=1.59$) |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 100.0% | 1.5743 ± 0.0811 | 79.0% | 2.0% | **Reference** |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `random` | `True` | `COMPLETED` | 100.0% | 1.1195 ± 0.1358 | 46.0% | 3.0% | $p=1.00e+00$ ($d_z=0.08$) |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `greedy` | `True` | `COMPLETED` | 100.0% | 1.7313 ± 0.2258 | 81.0% | 15.0% | $p=2.67e-03$ ($d_z=-1.74$) |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `ga` | `True` | `COMPLETED` | 100.0% | 1.6241 ± 0.1800 | 84.0% | 11.0% | $p=6.62e-03$ ($d_z=-1.49$) |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 100.0% | 1.3852 ± 0.3525 | 78.0% | 6.0% | $p=8.31e-01$ ($d_z=-0.43$) |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 100.0% | 1.1843 ± 0.1177 | 46.0% | 3.0% | $p=1.00e+00$ ($d_z=-0.21$) |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `ppo` | `True` | `COMPLETED` | 100.0% | 1.0725 ± 0.1137 | 48.0% | 1.0% | $p=1.00e+00$ ($d_z=0.26$) |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 100.0% | 0.9146 ± 0.1584 | 29.0% | 0.0% | $p=1.41e-01$ ($d_z=0.83$) |
| `SPG1_STRSG_Olson_2014` | `PLMClosedLoopSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 100.0% | 1.1432 ± 0.1119 | 37.0% | 1.0% | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `random` | `True` | `COMPLETED` | 100.0% | 2.2031 ± 0.2323 | 35.0% | 13.0% | $p=1.60e-04$ ($d_z=2.47$) |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `greedy` | `True` | `COMPLETED` | 100.0% | 3.0175 ± 0.2171 | 68.0% | 36.0% | $p=4.14e-02$ ($d_z=0.75$) |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `ga` | `True` | `COMPLETED` | 100.0% | 2.8724 ± 0.1649 | 59.0% | 33.0% | $p=3.60e-03$ ($d_z=1.55$) |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 100.0% | 2.7517 ± 0.1935 | 60.0% | 24.0% | $p=3.60e-03$ ($d_z=1.59$) |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 100.0% | 2.8078 ± 0.2368 | 55.0% | 27.0% | $p=6.99e-03$ ($d_z=1.24$) |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `ppo` | `True` | `COMPLETED` | 100.0% | 2.4538 ± 0.1650 | 45.0% | 14.0% | $p=5.25e-05$ ($d_z=2.89$) |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 100.0% | 2.5840 ± 0.2560 | 46.0% | 16.0% | $p=3.61e-03$ ($d_z=1.47$) |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 100.0% | 3.2798 ± 0.1164 | 75.0% | 49.0% | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `random` | `True` | `COMPLETED` | 100.0% | 2.2308 ± 0.1560 | 36.0% | 13.0% | $p=9.42e-06$ ($d_z=3.55$) |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `greedy` | `True` | `COMPLETED` | 100.0% | 3.1931 ± 0.2249 | 66.0% | 36.0% | $p=6.66e-01$ ($d_z=0.30$) |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `ga` | `True` | `COMPLETED` | 100.0% | 3.1331 ± 0.4063 | 69.0% | 31.0% | $p=6.66e-01$ ($d_z=0.32$) |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 100.0% | 2.8879 ± 0.2252 | 60.0% | 23.0% | $p=1.01e-02$ ($d_z=1.31$) |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 100.0% | 2.4011 ± 0.2850 | 40.0% | 13.0% | $p=1.42e-03$ ($d_z=1.86$) |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `ppo` | `True` | `COMPLETED` | 100.0% | 2.2351 ± 0.3292 | 31.0% | 14.0% | $p=1.87e-03$ ($d_z=1.74$) |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 100.0% | 2.7047 ± 0.2948 | 45.0% | 19.0% | $p=2.68e-02$ ($d_z=1.05$) |
| `YAP1_HUMAN_Araya_2012` | `PLMClosedLoopSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 100.0% | 3.3410 ± 0.1029 | 71.0% | 53.0% | **Reference** |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `random` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `greedy` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `ga` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `ppo` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |

## 5B. Multi-Target Search Benchmark — Unconstrained De Novo Discovery (Separated)

| Dataset | Surrogate | Algorithm | Memory | Status | Coverage | Measured Archive Mean (±CI95) | Top-5% Hit | Beat Single | Scope |
|---|---|---|:---:|---|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `random` | `True` | `COMPLETED` | 0.0% | UNMEASURED | 0.0% | 0.0% | `conditional_partial_coverage (0.0%)` |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `greedy` | `True` | `COMPLETED` | 3.0% | 3.6609 ± 0.1694 | 10.0% | 0.0% | `conditional_partial_coverage (3.0%)` |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `ga` | `True` | `COMPLETED` | 2.0% | 3.6751 ± 0.2175 | 10.0% | 0.0% | `conditional_partial_coverage (2.0%)` |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 1.0% | 3.5905 ± 0.0000 | 0.0% | 0.0% | `conditional_partial_coverage (1.0%)` |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 1.0% | 3.5905 ± 0.0000 | 0.0% | 0.0% | `conditional_partial_coverage (1.0%)` |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `ppo` | `True` | `COMPLETED` | 0.0% | UNMEASURED | 0.0% | 0.0% | `conditional_partial_coverage (0.0%)` |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 0.0% | UNMEASURED | 0.0% | 0.0% | `conditional_partial_coverage (0.0%)` |
| `GFP_AEQVI_Sarkisyan_2016` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 0.0% | UNMEASURED | 0.0% | 0.0% | `conditional_partial_coverage (0.0%)` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `random` | `True` | `COMPLETED` | 66.0% | 1.2829 ± 0.0917 | 66.4% | 1.7% | `conditional_partial_coverage (66.0%)` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `greedy` | `True` | `COMPLETED` | 64.0% | 1.4094 ± 0.1380 | 71.6% | 1.4% | `conditional_partial_coverage (64.0%)` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `ga` | `True` | `COMPLETED` | 70.0% | 1.3961 ± 0.1486 | 70.7% | 2.8% | `conditional_partial_coverage (70.0%)` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 81.0% | 1.4041 ± 0.1457 | 70.7% | 2.8% | `conditional_partial_coverage (81.0%)` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 79.0% | 1.3412 ± 0.1548 | 64.2% | 2.7% | `conditional_partial_coverage (79.0%)` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `ppo` | `True` | `COMPLETED` | 87.0% | 1.1442 ± 0.0926 | 50.4% | 1.2% | `conditional_partial_coverage (87.0%)` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 100.0% | 1.3908 ± 0.0688 | 90.0% | 0.0% | `unconditional_100pct_measured` |
| `SPG1_STRSG_Olson_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 100.0% | 1.4985 ± 0.0437 | 88.0% | 0.0% | `unconditional_100pct_measured` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `random` | `True` | `COMPLETED` | 12.0% | 2.0171 ± 0.4725 | 23.3% | 3.3% | `conditional_partial_coverage (12.0%)` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `greedy` | `True` | `COMPLETED` | 2.0% | 2.0031 ± 0.2913 | 0.0% | 0.0% | `conditional_partial_coverage (2.0%)` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `ga` | `True` | `COMPLETED` | 2.0% | 2.1722 ± 0.4732 | 10.0% | 0.0% | `conditional_partial_coverage (2.0%)` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `COMPLETED` | 7.0% | 1.9126 ± 0.4194 | 5.0% | 5.0% | `conditional_partial_coverage (7.0%)` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `COMPLETED` | 8.0% | 1.8583 ± 0.3389 | 3.3% | 3.3% | `conditional_partial_coverage (8.0%)` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `ppo` | `True` | `COMPLETED` | 10.0% | 2.3009 ± 0.5462 | 33.3% | 0.0% | `conditional_partial_coverage (10.0%)` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `COMPLETED` | 71.0% | 1.4485 ± 0.1273 | 1.4% | 0.0% | `conditional_partial_coverage (71.0%)` |
| `YAP1_HUMAN_Araya_2012` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `COMPLETED` | 5.0% | 4.4545 ± 0.0000 | 50.0% | 50.0% | `conditional_partial_coverage (5.0%)` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `random` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `greedy` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `ga` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `nsga2_memory_free` | `False` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `memory_nsga2` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `ppo` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop_memory_free` | `False` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |
| `BLAT_ECOLX_Firnberg_2014` | `TabularBootstrapSurrogate` | `adaptive_closed_loop` | `True` | `UNSUPPORTED` | N/A | N/A | N/A | N/A | `Dataset 'BLAT_ECOLX_Firnberg_2014' does not support multi-mutant combinatorial search.` |

## 6. Frozen Artifact Hygiene & Deterministic Regeneration

- **Compact Split Manifests (`reports/phase11/manifests/`)**: Git tracks compact split manifests containing `dataset_sha256`, `train_ids_sha256`, `validation_ids_sha256`, `test_ids_sha256`, split sizes, protocol versions, and leakage checks. Full per-variant ID lists are stored under ignored `reports/phase11/split_assignments/`.
- **FireProtDB Exclusions (`reports/phase11/fireprotdb/excluded_records.csv`)**: Git tracks the aggregated summary by `(endpoint, reason, uniprot_id)`. Full row-level exclusions are written to ignored `excluded_records_full.csv` with its SHA-256 recorded in `source_audit.json`.
- **Search Run Archives (`reports/phase11/run_archives/`)**: Ignored by Git and deterministically regenerable via:
  - `python scripts/run_phase11_qualification.py`
  - `python scripts/run_phase11_benchmarks.py`
  - `python scripts/run_phase11_search.py`
  - `python scripts/analyze_phase11_results.py`
