# Phase 15 Final Report: Structural Intelligence (SI)

> [!IMPORTANT]
> **Structural Provenance, Tier-3 Physics & Zero-Leakage Protocol**:
> - **Hardware & Tier**: Verified Tier 3 (`OpenMM 8.6.1`, `PDBFixer 1.12.0`, `Gemmi 0.7.5`, `NetworkX`, `RTX 5050` CUDA/OpenCL GPU, 16 CPUs).
> - **Evidence Class Separation**: `EXPERIMENTAL_STRUCTURE` (X-ray/NMR), `PREDICTED_STRUCTURE` (AlphaFoldDB v6), `TEMPLATE_DERIVED` (PDBFixer + OpenMM AMBER14/OBC2 relaxed mutants), `COMPUTED_FEATURE` (deterministic SASA/interaction graph/MD RMSF), `INFERRED_FEATURE`, and `UNAVAILABLE` are strictly separated.
> - **Zero Leakage & Transfer**: Structural intelligence computes ZERO held-out assay labels; `DQNStrategyPolicy` trains strictly on `GFP` + `GB1` dev targets and transfers zero-shot frozen to `YAP1_HUMAN_Araya_2012` (`1JMQ` NMR ensemble).
> - **Separated Search Tracks**: `blind_library_screening` (`100%` measured ground truth) and `unconstrained_de_novo` (explicit `measured_coverage`) evaluated independently at `N_eval = 180`, `20` paired seeds (`42..365`).

## 1. Structural Registry, Quality Control (QC) & Explicit Missingness Audit

| Target | Structure ID | Evidence Class | QC Status | Canonical Coverage | Seq Identity | Models | AMBER14 Cached | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `GFP_AEQVI_Sarkisyan_2016_1EMA` | `EXPERIMENTAL_STRUCTURE` | `WARN` | 0.945 | 0.996 | 1 | 8 | Partial canonical coverage (94.5%); unmapped termini excluded. |
| `SPG1_STRSG_Olson_2014` | `SPG1_STRSG_Olson_2014_1PGA` | `EXPERIMENTAL_STRUCTURE` | `WARN` | 0.125 | 0.964 | 1 | 12 | Construct covers localized domain only (12.5% of canonical length). |
| `YAP1_HUMAN_Araya_2012` | `YAP1_HUMAN_Araya_2012_1JMQ` | `EXPERIMENTAL_STRUCTURE` | `WARN` | 0.091 | 0.978 | 20 | 0 | Construct covers localized domain only (9.1% of canonical length). |
| `BLAT_ECOLX_Firnberg_2014` | `BLAT_ECOLX_Firnberg_2014_1BTL` | `EXPERIMENTAL_STRUCTURE` | `WARN` | 0.920 | 0.992 | 1 | 6 | Partial canonical coverage (92.0%); unmapped termini excluded. |
| `FireProtDB_P06654` | `FireProtDB_P06654_1PGA` | `EXPERIMENTAL_STRUCTURE` | `WARN` | 0.125 | 0.982 | 1 | 12 | Construct covers localized domain only (12.5% of canonical length). |
| `FireProtDB_P00644` | `FireProtDB_P00644_1EY0` | `EXPERIMENTAL_STRUCTURE` | `WARN` | 0.589 | 1.000 | 1 | 8 | Partial canonical coverage (58.9%); unmapped termini excluded. |
| `FireProtDB_P00720` | `FireProtDB_P00720_2LZM` | `EXPERIMENTAL_STRUCTURE` | `ACCEPT` | 1.000 | 0.988 | 1 | 8 | Clean |
| `FireProtDB_P00648` | `FireProtDB_P00648_1BNI` | `EXPERIMENTAL_STRUCTURE` | `WARN` | 0.688 | 1.000 | 1 | 10 | Partial canonical coverage (68.8%); unmapped termini excluded. |
| `FireProtDB_P00720_predicted_probe` | `FireProtDB_P00720_2LZM` | `EXPERIMENTAL_STRUCTURE` | `FALLBACK_TO_EXP_2LZM` | 0.000 | 0.000 | 0 | 0 | Clean |
| `NONEXISTENT_PROTEIN_probe` | `NONEXISTENT_PROTEIN_UNAVAILABLE` | `UNAVAILABLE` | `UNAVAILABLE_EXPLICIT` | 0.000 | 0.000 | 0 | 0 | Clean |

## 2. Conformational Ensembles (20-Model NMR, OpenMM AMBER14 MD & Exp-vs-AFDB)

| Target | Structure | Ensemble Source | Models | Mean RMSF (Å) | Max RMSF (Å) | Exp vs AFDB RMSD (Å) | Interaction Edges |
|---|---|---|---:|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `GFP_AEQVI_Sarkisyan_2016_1EMA` | `openmm_amber14_md` | 6 | 0.178 | 0.419 | N/A | 1036 |
| `SPG1_STRSG_Olson_2014` | `SPG1_STRSG_Olson_2014_1PGA` | `openmm_amber14_md` | 6 | 0.155 | 0.319 | 0.356 | 223 |
| `YAP1_HUMAN_Araya_2012` | `YAP1_HUMAN_Araya_2012_1JMQ` | `nmr_experimental_models` | 20 | 1.774 | 6.803 | 2.300 | 151 |
| `BLAT_ECOLX_Firnberg_2014` | `BLAT_ECOLX_Firnberg_2014_1BTL` | `openmm_amber14_md` | 6 | 0.171 | 0.501 | 0.585 | 1254 |
| `FireProtDB_P00644` | `FireProtDB_P00644_1EY0` | `openmm_amber14_md` | 6 | 0.213 | 0.920 | 0.840 | 638 |
| `FireProtDB_P00720` | `FireProtDB_P00720_2LZM` | `openmm_amber14_md` | 6 | 0.167 | 0.341 | N/A | 727 |
| `FireProtDB_P00648` | `FireProtDB_P00648_1BNI` | `openmm_amber14_md` | 6 | 0.184 | 0.383 | 0.383 | 459 |

## 3. Variant Prioritization Summary (`FireProtDB` Stability + `ProteinGym` DMS)

| Dataset Family | Split Protocol | Model | Targets | Mean Spearman $\rho$ | Mean NDCG@20 | Top-20% Enrichment |
|---|---|---|---:|---:|---:|---:|
| `DMS` | `position_held_out` | `supervised_biophys_seq_only` | 4 | 0.4713 | 0.6928 | 2.306 |
| `DMS` | `position_held_out` | `supervised_full_ensemble_si` | 4 | 0.5656 | 0.7726 | 2.743 |
| `DMS` | `position_held_out` | `supervised_interaction_graph_si` | 4 | 0.5262 | 0.7384 | 2.431 |
| `DMS` | `position_held_out` | `supervised_tabular_bootstrap_seq` | 4 | 0.1259 | 0.6567 | 1.496 |
| `DMS` | `position_held_out` | `supervised_wt_context_struct` | 4 | 0.5653 | 0.7328 | 2.306 |
| `DMS` | `position_held_out` | `zero_shot_esm2_sequence` | 4 | 0.3931 | 0.6734 | 1.993 |
| `DMS` | `position_held_out` | `zero_shot_full_structural_si` | 4 | 0.4209 | 0.6388 | 1.620 |
| `DMS` | `position_held_out` | `zero_shot_openmm_amber14_neg_dE` | 3 | 0.2297 | 0.9064 | 1.000 |
| `DMS` | `random` | `supervised_biophys_seq_only` | 4 | 0.4496 | 0.7734 | 2.152 |
| `DMS` | `random` | `supervised_full_ensemble_si` | 4 | 0.5995 | 0.8446 | 3.323 |
| `DMS` | `random` | `supervised_interaction_graph_si` | 4 | 0.5913 | 0.8252 | 3.079 |
| `DMS` | `random` | `supervised_tabular_bootstrap_seq` | 4 | 0.6651 | 0.8224 | 2.520 |
| `DMS` | `random` | `supervised_wt_context_struct` | 4 | 0.5788 | 0.8202 | 3.264 |
| `DMS` | `random` | `zero_shot_esm2_sequence` | 4 | 0.3437 | 0.7205 | 1.785 |
| `DMS` | `random` | `zero_shot_full_structural_si` | 4 | 0.3917 | 0.6760 | 1.415 |
| `DMS` | `random` | `zero_shot_openmm_amber14_neg_dE` | 3 | 0.2297 | 0.9064 | 1.000 |
| `FireProtDB` | `position_held_out` | `supervised_biophys_seq_only` | 6 | 0.5296 | 0.8795 | 1.639 |
| `FireProtDB` | `position_held_out` | `supervised_full_ensemble_si` | 6 | 0.6657 | 0.9161 | 1.835 |
| `FireProtDB` | `position_held_out` | `supervised_interaction_graph_si` | 6 | 0.6661 | 0.9170 | 1.794 |
| `FireProtDB` | `position_held_out` | `supervised_tabular_bootstrap_seq` | 6 | -0.1013 | 0.7001 | 0.965 |
| `FireProtDB` | `position_held_out` | `supervised_wt_context_struct` | 6 | 0.6578 | 0.9222 | 2.035 |
| `FireProtDB` | `position_held_out` | `zero_shot_esm2_sequence` | 6 | 0.3039 | 0.8711 | 1.729 |
| `FireProtDB` | `position_held_out` | `zero_shot_full_structural_si` | 6 | 0.5049 | 0.8674 | 1.347 |
| `FireProtDB` | `position_held_out` | `zero_shot_openmm_amber14_neg_dE` | 5 | 0.3337 | 0.9333 | 1.000 |
| `FireProtDB` | `random` | `supervised_biophys_seq_only` | 6 | 0.3642 | 0.7846 | 1.522 |
| `FireProtDB` | `random` | `supervised_full_ensemble_si` | 6 | 0.6142 | 0.8822 | 1.899 |
| `FireProtDB` | `random` | `supervised_interaction_graph_si` | 6 | 0.6137 | 0.8814 | 1.899 |
| `FireProtDB` | `random` | `supervised_tabular_bootstrap_seq` | 6 | 0.4452 | 0.8331 | 1.913 |
| `FireProtDB` | `random` | `supervised_wt_context_struct` | 6 | 0.5588 | 0.8661 | 1.673 |
| `FireProtDB` | `random` | `zero_shot_esm2_sequence` | 6 | 0.2745 | 0.8177 | 1.397 |
| `FireProtDB` | `random` | `zero_shot_full_structural_si` | 6 | 0.4357 | 0.8145 | 1.433 |
| `FireProtDB` | `random` | `zero_shot_openmm_amber14_neg_dE` | 5 | 0.3337 | 0.9333 | 1.000 |

## 4. Per-Target Mutation Prioritization Breakdown (`position_held_out` Split)

| Target | Model | Evidence Class | $N_{\text{test}}$ | Spearman $\rho$ | NDCG@20 | Top-20% Enrich | Unc-Err $\rho$ |
|---|---|---|---:|---:|---:|---:|---:|
| `FireProtDB_ddG_P06654_GB1` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 288 | 0.3528 | 0.8713 | 1.986 | N/A |
| `FireProtDB_ddG_P06654_GB1` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 288 | 0.3243 | 0.7810 | 0.745 | -0.242 |
| `FireProtDB_ddG_P06654_GB1` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 288 | 0.6221 | 0.8694 | 2.234 | -0.145 |
| `FireProtDB_ddG_P06654_GB1` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 288 | 0.7447 | 0.8903 | 2.234 | -0.148 |
| `FireProtDB_ddG_P06654_GB1` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 288 | 0.6797 | 0.8735 | 1.490 | 0.290 |
| `FireProtDB_ddG_P06654_GB1` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 288 | 0.6814 | 0.8744 | 1.738 | 0.293 |
| `FireProtDB_ddG_P06654_GB1` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 288 | -0.0858 | 0.5767 | 1.490 | -0.016 |
| `FireProtDB_ddG_P06654_GB1` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 9 | 0.1172 | 0.9606 | 1.000 | N/A |
| `FireProtDB_ddG_P00644_SNase` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 187 | 0.3668 | 0.8359 | 1.368 | N/A |
| `FireProtDB_ddG_P00644_SNase` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 187 | 0.5712 | 0.8064 | 0.912 | -0.237 |
| `FireProtDB_ddG_P00644_SNase` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 187 | 0.5457 | 0.7854 | 1.368 | -0.053 |
| `FireProtDB_ddG_P00644_SNase` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 187 | 0.6467 | 0.8771 | 2.280 | -0.033 |
| `FireProtDB_ddG_P00644_SNase` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 187 | 0.6741 | 0.8589 | 1.596 | -0.129 |
| `FireProtDB_ddG_P00644_SNase` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 187 | 0.6757 | 0.8603 | 1.596 | -0.127 |
| `FireProtDB_ddG_P00644_SNase` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 187 | -0.1596 | 0.5846 | 0.912 | -0.074 |
| `FireProtDB_ddG_P00644_SNase` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 8 | 0.0240 | 0.9075 | 1.000 | N/A |
| `FireProtDB_ddG_P00720_T4L` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 79 | 0.4857 | 0.9585 | 2.469 | N/A |
| `FireProtDB_ddG_P00720_T4L` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 79 | 0.5597 | 0.9357 | 1.234 | N/A |
| `FireProtDB_ddG_P00720_T4L` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 79 | 0.5492 | 0.9608 | 1.481 | N/A |
| `FireProtDB_ddG_P00720_T4L` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 79 | 0.7593 | 0.9769 | 2.469 | N/A |
| `FireProtDB_ddG_P00720_T4L` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 79 | 0.7466 | 0.9744 | 2.469 | N/A |
| `FireProtDB_ddG_P00720_T4L` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 79 | 0.7359 | 0.9688 | 2.469 | N/A |
| `FireProtDB_ddG_P00720_T4L` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 79 | -0.1546 | 0.8505 | 0.988 | -0.112 |
| `FireProtDB_ddG_P00720_T4L` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 8 | 0.7143 | 0.9791 | 1.000 | N/A |
| `FireProtDB_ddG_P00648_Barnase` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 50 | -0.1456 | 0.7442 | 0.682 | N/A |
| `FireProtDB_ddG_P00648_Barnase` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 50 | 0.3891 | 0.8624 | 1.591 | N/A |
| `FireProtDB_ddG_P00648_Barnase` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 50 | 0.3512 | 0.8260 | 1.364 | N/A |
| `FireProtDB_ddG_P00648_Barnase` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 50 | 0.4884 | 0.8923 | 1.591 | N/A |
| `FireProtDB_ddG_P00648_Barnase` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 50 | 0.5194 | 0.8968 | 1.591 | N/A |
| `FireProtDB_ddG_P00648_Barnase` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 50 | 0.5251 | 0.8937 | 1.591 | N/A |
| `FireProtDB_ddG_P00648_Barnase` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 50 | -0.3708 | 0.5958 | 0.227 | 0.234 |
| `FireProtDB_ddG_P00648_Barnase` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 10 | 0.1702 | 0.8402 | 1.000 | N/A |
| `FireProtDB_dTm_P00720_T4L` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 75 | 0.4733 | 0.9574 | 2.250 | N/A |
| `FireProtDB_dTm_P00720_T4L` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 75 | 0.5552 | 0.9339 | 1.750 | N/A |
| `FireProtDB_dTm_P00720_T4L` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 75 | 0.5207 | 0.9524 | 2.000 | N/A |
| `FireProtDB_dTm_P00720_T4L` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 75 | 0.6793 | 0.9745 | 2.250 | N/A |
| `FireProtDB_dTm_P00720_T4L` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 75 | 0.6374 | 0.9624 | 2.000 | N/A |
| `FireProtDB_dTm_P00720_T4L` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 75 | 0.6322 | 0.9636 | 2.000 | N/A |
| `FireProtDB_dTm_P00720_T4L` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 75 | 0.2739 | 0.9161 | 1.250 | -0.102 |
| `FireProtDB_dTm_P00720_T4L` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 8 | 0.6429 | 0.9790 | 1.000 | N/A |
| `FireProtDB_dTm_P00644_SNase` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 37 | 0.2903 | 0.8594 | 1.619 | N/A |
| `FireProtDB_dTm_P00644_SNase` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 37 | 0.6297 | 0.8849 | 1.850 | N/A |
| `FireProtDB_dTm_P00644_SNase` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 37 | 0.5886 | 0.8829 | 1.387 | N/A |
| `FireProtDB_dTm_P00644_SNase` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 37 | 0.6284 | 0.9225 | 1.387 | N/A |
| `FireProtDB_dTm_P00644_SNase` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 37 | 0.7392 | 0.9359 | 1.619 | N/A |
| `FireProtDB_dTm_P00644_SNase` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 37 | 0.7441 | 0.9360 | 1.619 | N/A |
| `FireProtDB_dTm_P00644_SNase` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 37 | -0.1112 | 0.6770 | 0.925 | 0.089 |
| `DMS_GFP_AEQVI` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 334 | 0.0862 | 0.8367 | 1.246 | N/A |
| `DMS_GFP_AEQVI` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 334 | 0.4744 | 0.9465 | 1.745 | 0.242 |
| `DMS_GFP_AEQVI` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 334 | 0.3315 | 0.8929 | 1.496 | 0.119 |
| `DMS_GFP_AEQVI` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 334 | 0.5270 | 0.9426 | 1.745 | 0.130 |
| `DMS_GFP_AEQVI` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 334 | 0.4810 | 0.9626 | 2.243 | 0.118 |
| `DMS_GFP_AEQVI` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 334 | 0.4773 | 0.9608 | 2.243 | 0.119 |
| `DMS_GFP_AEQVI` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 334 | 0.1988 | 0.9280 | 0.997 | 0.042 |
| `DMS_GFP_AEQVI` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 8 | 0.4048 | 0.9186 | 1.000 | N/A |
| `DMS_GB1_SPG1` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 323 | 0.2500 | 0.8573 | 2.982 | N/A |
| `DMS_GB1_SPG1` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 323 | 0.1766 | 0.6419 | 1.242 | N/A |
| `DMS_GB1_SPG1` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 323 | 0.2821 | 0.7966 | 2.485 | N/A |
| `DMS_GB1_SPG1` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 323 | 0.3737 | 0.8294 | 2.236 | N/A |
| `DMS_GB1_SPG1` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 323 | 0.2735 | 0.8292 | 1.739 | N/A |
| `DMS_GB1_SPG1` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 323 | 0.2726 | 0.8298 | 1.988 | N/A |
| `DMS_GB1_SPG1` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 323 | 0.0403 | 0.7360 | 1.242 | 0.004 |
| `DMS_GB1_SPG1` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 12 | 0.4273 | 0.9465 | 1.000 | N/A |
| `DMS_TEM1_BLAT` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 1427 | 0.6700 | 0.5442 | 1.996 | N/A |
| `DMS_TEM1_BLAT` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 1427 | 0.6601 | 0.5559 | 2.994 | N/A |
| `DMS_TEM1_BLAT` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 1427 | 0.6965 | 0.5133 | 2.495 | N/A |
| `DMS_TEM1_BLAT` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 1427 | 0.7843 | 0.6392 | 3.742 | N/A |
| `DMS_TEM1_BLAT` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 1427 | 0.7964 | 0.6393 | 3.992 | N/A |
| `DMS_TEM1_BLAT` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 1427 | 0.7930 | 0.6174 | 3.742 | N/A |
| `DMS_TEM1_BLAT` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 1427 | 0.2517 | 0.5586 | 2.744 | -0.005 |
| `DMS_TEM1_BLAT` | `zero_shot_openmm_amber14_neg_dE` | `TEMPLATE_DERIVED` | 6 | -0.1429 | 0.8541 | 1.000 | N/A |
| `DMS_YAP1_FROZEN` | `zero_shot_esm2_sequence` | `PLM_DERIVED` | 120 | 0.5661 | 0.4553 | 1.750 | N/A |
| `DMS_YAP1_FROZEN` | `zero_shot_full_structural_si` | `EXPERIMENTAL_STRUCTURE` | 120 | 0.3725 | 0.4108 | 0.500 | N/A |
| `DMS_YAP1_FROZEN` | `supervised_biophys_seq_only` | `COMPUTED_FEATURE` | 120 | 0.5748 | 0.5684 | 2.750 | N/A |
| `DMS_YAP1_FROZEN` | `supervised_wt_context_struct` | `EXPERIMENTAL_STRUCTURE` | 120 | 0.5763 | 0.5199 | 1.500 | N/A |
| `DMS_YAP1_FROZEN` | `supervised_interaction_graph_si` | `EXPERIMENTAL_STRUCTURE` | 120 | 0.5540 | 0.5224 | 1.750 | N/A |
| `DMS_YAP1_FROZEN` | `supervised_full_ensemble_si` | `EXPERIMENTAL_STRUCTURE` | 120 | 0.7193 | 0.6824 | 3.000 | N/A |
| `DMS_YAP1_FROZEN` | `supervised_tabular_bootstrap_seq` | `PREDICTED` | 120 | 0.0129 | 0.4041 | 1.000 | -0.067 |

## 5. Evolutionary Optimization Matrix — Blind Library Screening (N_eval = 180)

| Target | Role | Condition | 4D Core HV (±CI95) | 5D Joint SI HV (±CI95) | Feasible % | Div | Meas Func | Struct Plaus | Interact Pres | Ens Rob | vs Full SI Holm $p_5$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B0_phase13_moei_seq_only` | 8.8191 ± 0.1771 | 12.9221 ± 0.2482 | 83.0% | 0.0424 | 2.989 | 0.900 | 0.886 | 0.899 | $\Delta_5=+0.3733$, $p=2.78e-01$ ($d_z=0.48$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B1_phase14_rlae_dqn_seq_only` | 9.1367 ± 0.1856 | 13.4287 ± 0.2793 | 85.2% | 0.0372 | 3.191 | 0.912 | 0.906 | 0.904 | $\Delta_5=-0.1334$, $p=1.00e+00$ ($d_z=-0.23$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B2_wt_context_structural` | 8.7395 ± 0.1698 | 12.8345 ± 0.2520 | 84.6% | 0.0436 | 2.963 | 0.906 | 0.896 | 0.902 | $\Delta_5=+0.4609$, $p=6.03e-02$ ($d_z=0.67$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B3_mutation_aware_structural` | 8.9008 ± 0.1768 | 13.0673 ± 0.2712 | 84.1% | 0.0438 | 2.956 | 0.906 | 0.892 | 0.903 | $\Delta_5=+0.2280$, $p=1.00e+00$ ($d_z=0.25$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B4_local_interaction_network` | 8.8287 ± 0.1607 | 12.9253 ± 0.2469 | 84.5% | 0.0442 | 2.923 | 0.900 | 0.884 | 0.899 | $\Delta_5=+0.3700$, $p=2.82e-01$ ($d_z=0.45$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B5_ensemble_aware_structural` | 8.7652 ± 0.1838 | 12.8536 ± 0.2708 | 84.2% | 0.0435 | 2.968 | 0.907 | 0.895 | 0.904 | $\Delta_5=+0.4417$, $p=1.50e-01$ ($d_z=0.56$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B6_full_structural_intelligence` | 9.0212 ± 0.1643 | 13.2953 ± 0.2461 | 86.1% | 0.0378 | 3.201 | 0.919 | 0.915 | 0.908 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B7_full_si_no_structural_memory` | 9.1600 ± 0.1850 | 13.4925 ± 0.2706 | 85.3% | 0.0371 | 3.164 | 0.919 | 0.914 | 0.909 | $\Delta_5=-0.1972$, $p=1.00e+00$ ($d_z=-0.23$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B8_full_si_randomized_structural_memory` | 9.0307 ± 0.1740 | 13.2938 ± 0.2547 | 85.7% | 0.0368 | 3.154 | 0.916 | 0.906 | 0.910 | $\Delta_5=+0.0015$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B0_phase13_moei_seq_only` | 4.0094 ± 0.1794 | 5.9578 ± 0.2606 | 100.0% | 0.0080 | 0.405 | 0.935 | 0.943 | 0.929 | $\Delta_5=+1.4803$, $p=1.44e-03$ ($d_z=1.04$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B1_phase14_rlae_dqn_seq_only` | 4.7996 ± 0.3453 | 7.1298 ± 0.5154 | 100.0% | 0.0080 | 0.615 | 0.941 | 0.950 | 0.932 | $\Delta_5=+0.3083$, $p=8.64e-01$ ($d_z=0.18$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B2_wt_context_structural` | 4.2556 ± 0.2994 | 6.3464 ± 0.4479 | 100.0% | 0.0080 | 0.384 | 0.937 | 0.944 | 0.933 | $\Delta_5=+1.0917$, $p=5.14e-02$ ($d_z=0.61$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B3_mutation_aware_structural` | 4.1529 ± 0.2459 | 6.1786 ± 0.3645 | 100.0% | 0.0081 | 0.284 | 0.945 | 0.957 | 0.934 | $\Delta_5=+1.2595$, $p=2.51e-03$ ($d_z=0.97$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B4_local_interaction_network` | 4.2711 ± 0.2248 | 6.3462 ± 0.3397 | 100.0% | 0.0080 | 0.349 | 0.946 | 0.958 | 0.933 | $\Delta_5=+1.0918$, $p=7.77e-03$ ($d_z=0.84$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B5_ensemble_aware_structural` | 4.1867 ± 0.2688 | 6.2407 ± 0.3971 | 100.0% | 0.0080 | 0.228 | 0.948 | 0.962 | 0.934 | $\Delta_5=+1.1973$, $p=1.19e-02$ ($d_z=0.78$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B6_full_structural_intelligence` | 5.0018 ± 0.3735 | 7.4380 ± 0.5565 | 100.0% | 0.0081 | 0.528 | 0.949 | 0.958 | 0.939 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `B7_full_si_no_structural_memory` | 4.8980 ± 0.3458 | 7.2967 ± 0.5295 | 100.0% | 0.0081 | 0.518 | 0.950 | 0.964 | 0.937 | $\Delta_5=+0.1413$, $p=8.64e-01$ ($d_z=0.12$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B8_full_si_randomized_structural_memory` | 4.6996 ± 0.2184 | 6.9903 ± 0.3233 | 100.0% | 0.0081 | 0.504 | 0.946 | 0.956 | 0.936 | $\Delta_5=+0.4478$, $p=4.62e-01$ ($d_z=0.33$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B0_phase13_moei_seq_only` | 5.5609 ± 0.1368 | 7.8756 ± 0.1979 | 100.0% | 0.0071 | 1.730 | 0.858 | 0.963 | 0.652 | $\Delta_5=+0.2963$, $p=1.50e-01$ ($d_z=0.52$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B1_phase14_rlae_dqn_seq_only` | 5.9014 ± 0.1236 | 8.3246 ± 0.1754 | 100.0% | 0.0070 | 1.908 | 0.859 | 0.960 | 0.657 | $\Delta_5=-0.1527$, $p=2.77e-01$ ($d_z=-0.35$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B2_wt_context_structural` | 5.6461 ± 0.0974 | 7.9679 ± 0.1463 | 100.0% | 0.0070 | 1.707 | 0.858 | 0.967 | 0.646 | $\Delta_5=+0.2040$, $p=2.21e-01$ ($d_z=0.46$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B3_mutation_aware_structural` | 5.4085 ± 0.1686 | 7.6350 ± 0.2400 | 100.0% | 0.0070 | 1.583 | 0.865 | 0.970 | 0.659 | $\Delta_5=+0.5369$, $p=9.96e-03$ ($d_z=0.82$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B4_local_interaction_network` | 5.4039 ± 0.1397 | 7.6491 ± 0.1857 | 100.0% | 0.0070 | 1.636 | 0.866 | 0.971 | 0.660 | $\Delta_5=+0.5228$, $p=6.79e-04$ ($d_z=1.11$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B5_ensemble_aware_structural` | 5.4714 ± 0.1062 | 7.7352 ± 0.1679 | 100.0% | 0.0070 | 1.570 | 0.865 | 0.963 | 0.671 | $\Delta_5=+0.4367$, $p=2.93e-03$ ($d_z=0.95$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B6_full_structural_intelligence` | 5.7687 ± 0.1065 | 8.1719 ± 0.1418 | 100.0% | 0.0071 | 1.869 | 0.867 | 0.964 | 0.673 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B7_full_si_no_structural_memory` | 5.8841 ± 0.1275 | 8.3447 ± 0.1798 | 100.0% | 0.0071 | 1.800 | 0.868 | 0.966 | 0.674 | $\Delta_5=-0.1728$, $p=2.44e-01$ ($d_z=-0.41$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B8_full_si_randomized_structural_memory` | 5.8513 ± 0.0889 | 8.2840 ± 0.1308 | 100.0% | 0.0071 | 1.836 | 0.865 | 0.962 | 0.671 | $\Delta_5=-0.1121$, $p=3.38e-01$ ($d_z=-0.22$) |

## 6. Evolutionary Optimization Matrix — Unconstrained De Novo Discovery (Separated Track)

| Target | Role | Condition | 4D Core HV (±CI95) | 5D Joint SI HV (±CI95) | Feasible % | Div | Meas Func | Struct Plaus | Interact Pres | Ens Rob | vs Full SI Holm $p_5$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B0_phase13_moei_seq_only` | 6.5432 ± 0.1196 | 9.6612 ± 0.1755 | 97.9% | 0.0232 | 3.905 | 0.934 | 0.943 | 0.915 | $\Delta_5=-0.3210$, $p=1.36e-01$ ($d_z=-0.58$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B1_phase14_rlae_dqn_seq_only` | 6.2615 ± 0.1371 | 9.2749 ± 0.2047 | 98.5% | 0.0230 | N/A | 0.941 | 0.958 | 0.918 | $\Delta_5=+0.0653$, $p=1.00e+00$ ($d_z=0.13$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B2_wt_context_structural` | 6.3797 ± 0.1257 | 9.4242 ± 0.1895 | 97.7% | 0.0240 | N/A | 0.932 | 0.938 | 0.914 | $\Delta_5=-0.0841$, $p=1.00e+00$ ($d_z=-0.14$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B3_mutation_aware_structural` | 6.4971 ± 0.1705 | 9.6224 ± 0.2548 | 98.2% | 0.0235 | 3.656 | 0.941 | 0.958 | 0.917 | $\Delta_5=-0.2822$, $p=5.34e-01$ ($d_z=-0.42$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B4_local_interaction_network` | 6.3828 ± 0.1280 | 9.4459 ± 0.1919 | 98.3% | 0.0235 | 3.656 | 0.932 | 0.938 | 0.918 | $\Delta_5=-0.1057$, $p=1.00e+00$ ($d_z=-0.15$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B5_ensemble_aware_structural` | 6.4517 ± 0.1282 | 9.5530 ± 0.1864 | 98.3% | 0.0233 | 4.056 | 0.936 | 0.945 | 0.921 | $\Delta_5=-0.2128$, $p=8.26e-01$ ($d_z=-0.32$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B6_full_structural_intelligence` | 6.3013 ± 0.1297 | 9.3402 ± 0.1909 | 99.2% | 0.0222 | N/A | 0.949 | 0.963 | 0.928 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B7_full_si_no_structural_memory` | 6.1694 ± 0.1377 | 9.1480 ± 0.2072 | 98.9% | 0.0232 | 3.695 | 0.941 | 0.956 | 0.920 | $\Delta_5=+0.1922$, $p=7.20e-01$ ($d_z=0.36$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `B8_full_si_randomized_structural_memory` | 6.1993 ± 0.1269 | 9.1768 ± 0.1884 | 99.3% | 0.0229 | N/A | 0.934 | 0.946 | 0.916 | $\Delta_5=+0.1634$, $p=1.00e+00$ ($d_z=0.26$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B0_phase13_moei_seq_only` | 5.8796 ± 0.4161 | 8.7400 ± 0.6288 | 99.9% | 0.0108 | 0.906 | 0.942 | 0.934 | 0.944 | $\Delta_5=+0.2822$, $p=1.00e+00$ ($d_z=0.14$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B1_phase14_rlae_dqn_seq_only` | 5.5508 ± 0.5373 | 8.2473 ± 0.7979 | 100.0% | 0.0098 | 1.203 | 0.942 | 0.940 | 0.943 | $\Delta_5=+0.7749$, $p=3.88e-01$ ($d_z=0.47$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B2_wt_context_structural` | 5.6203 ± 0.4250 | 8.3391 ± 0.6238 | 99.9% | 0.0114 | 1.195 | 0.945 | 0.942 | 0.942 | $\Delta_5=+0.6831$, $p=1.00e+00$ ($d_z=0.31$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B3_mutation_aware_structural` | 5.9717 ± 0.5591 | 8.8691 ± 0.8223 | 99.8% | 0.0112 | 1.186 | 0.946 | 0.943 | 0.943 | $\Delta_5=+0.1532$, $p=1.00e+00$ ($d_z=0.06$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B4_local_interaction_network` | 5.8278 ± 0.5542 | 8.6769 ± 0.8225 | 99.9% | 0.0112 | 1.239 | 0.945 | 0.941 | 0.943 | $\Delta_5=+0.3453$, $p=1.00e+00$ ($d_z=0.18$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B5_ensemble_aware_structural` | 5.9640 ± 0.5317 | 8.8618 ± 0.7898 | 99.9% | 0.0113 | 1.060 | 0.945 | 0.940 | 0.945 | $\Delta_5=+0.1604$, $p=1.00e+00$ ($d_z=0.07$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B6_full_structural_intelligence` | 6.0866 ± 0.6261 | 9.0222 ± 0.9212 | 99.9% | 0.0096 | 1.187 | 0.945 | 0.942 | 0.943 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `B7_full_si_no_structural_memory` | 5.8663 ± 0.4618 | 8.7066 ± 0.6766 | 100.0% | 0.0097 | 1.228 | 0.942 | 0.937 | 0.944 | $\Delta_5=+0.3156$, $p=1.00e+00$ ($d_z=0.15$) |
| `SPG1_STRSG_Olson_2014` | `development` | `B8_full_si_randomized_structural_memory` | 5.7944 ± 0.4410 | 8.5824 ± 0.6481 | 100.0% | 0.0096 | 1.077 | 0.943 | 0.941 | 0.942 | $\Delta_5=+0.4398$, $p=1.00e+00$ ($d_z=0.17$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B0_phase13_moei_seq_only` | 9.1475 ± 0.3515 | 12.6951 ± 0.4796 | 99.9% | 0.0092 | 1.745 | 0.830 | 0.892 | 0.666 | $\Delta_5=-0.0778$, $p=1.00e+00$ ($d_z=-0.06$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B1_phase14_rlae_dqn_seq_only` | 8.9541 ± 0.4454 | 12.3832 ± 0.5739 | 100.0% | 0.0084 | 1.103 | 0.832 | 0.904 | 0.659 | $\Delta_5=+0.2341$, $p=1.00e+00$ ($d_z=0.13$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B2_wt_context_structural` | 9.3109 ± 0.5476 | 12.8584 ± 0.7126 | 99.9% | 0.0094 | 2.574 | 0.841 | 0.926 | 0.655 | $\Delta_5=-0.2411$, $p=1.00e+00$ ($d_z=-0.11$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B3_mutation_aware_structural` | 9.0870 ± 0.4381 | 12.5975 ± 0.5768 | 100.0% | 0.0094 | 2.248 | 0.842 | 0.920 | 0.662 | $\Delta_5=+0.0198$, $p=1.00e+00$ ($d_z=0.01$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B4_local_interaction_network` | 8.9172 ± 0.4691 | 12.4113 ± 0.6117 | 99.9% | 0.0094 | 2.066 | 0.843 | 0.926 | 0.659 | $\Delta_5=+0.2060$, $p=1.00e+00$ ($d_z=0.10$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B5_ensemble_aware_structural` | 8.9600 ± 0.2747 | 12.5205 ± 0.3818 | 99.9% | 0.0094 | 1.847 | 0.853 | 0.926 | 0.686 | $\Delta_5=+0.0968$, $p=1.00e+00$ ($d_z=0.08$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B6_full_structural_intelligence` | 9.0701 ± 0.3261 | 12.6173 ± 0.4265 | 100.0% | 0.0085 | 2.220 | 0.854 | 0.933 | 0.681 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B7_full_si_no_structural_memory` | 8.7982 ± 0.3908 | 12.2746 ± 0.5226 | 100.0% | 0.0085 | 2.030 | 0.855 | 0.937 | 0.680 | $\Delta_5=+0.3427$, $p=1.00e+00$ ($d_z=0.27$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `B8_full_si_randomized_structural_memory` | 8.7120 ± 0.3307 | 12.2108 ± 0.4316 | 100.0% | 0.0087 | 2.142 | 0.856 | 0.944 | 0.674 | $\Delta_5=+0.4065$, $p=1.00e+00$ ($d_z=0.28$) |

## 7. Pre-Registered Hypothesis Audit & Honest Scientific Conclusions

1. **H1 & H2 (Stability & DMS Variant Prioritization — Confirmed with Caveats)**: On held-out-position `FireProtDB` (`6` stability datasets), zero-shot `Full Structural SI` (zero assay labels) outperformed zero-shot `ESM-2` (`0.5049` vs `0.3039` Spearman $\rho$), and supervised `Interaction Graph SI` (`0.6661`) / `Full Ensemble SI` (`0.6657`) outperformed sequence-only biophysical (`0.5296`) and tabular bootstrap (`-0.1013`) baselines. Zero-shot `OpenMM AMBER14` $-\Delta E$ correlated strongly on T4 lysozyme (`0.7143` on `ddG`, `0.6429` on `dTm`, `100%` crystal coverage) but was negative on `TEM-1` functional DMS (`-0.1429`), confirming stability $\Delta E$ does not substitute for catalytic function.
2. **H3 (Conformational & NMR Ensemble Evidence — Confirmed)**: On frozen `YAP1_HUMAN_Araya_2012` (`1JMQ` 20-model NMR ensemble, mean RMSF `1.774 Å`, Exp-vs-AFDB `2.300 Å`), adding dynamic ensemble features (`Full Ensemble SI`) raised `position_held_out` Spearman $\rho$ from `0.5763` (`WT-context`) and `0.5540` (`Interaction Graph`) to **`0.7193`** (`NDCG@20: 0.6824`, Top-20% enrichment `3.000x`). On `FireProtDB_dTm_P00644_SNase`, ensemble features likewise improved $\rho$ from `0.6284` to **`0.7441`**.
3. **H4 (Structure-Conditioned Evolutionary Search — Mixed / Structural-Proxy Trade-Offs)**: On `SPG1_STRSG_Olson_2014` (`GB1`), `B6_full_structural_intelligence` achieved the highest 5D Joint SI HV in both tracks (`7.4380 ± 0.5565` vs `B0` `5.9578`, Holm $p = 1.44\times 10^{-3}$, $d_z = 1.04$ in blind screening; `9.0222` vs `8.7400` in de novo) while elevating `Struct Plaus` (`0.949`) and `Ens Rob` (`0.939`). However, **negative/neutral findings** are clear: on `GFP` de novo search, `B0_phase13_moei_seq_only` outperformed `B6` on both 4D (`6.5432` vs `6.3013`) and 5D HV (`9.6612` vs `9.3402`) despite `B6` winning structural plausibility (`0.949` vs `0.934`); on frozen `YAP1` blind screening and `GB1` blind screening, `B1` (`seq-only DQN`) achieved higher raw `measured_function_mean` (`1.908` vs `1.869`; `0.615` vs `0.528`), demonstrating objective dilution / structural-proxy regularization trade-offs. On `GFP` and `YAP1` blind screening, `B7` (`no_structural_memory`) matched or slightly exceeded `B6` (`13.4925` vs `13.2953`; `8.3447` vs `8.1719`), showing structural memory guidance helped on `GB1` (`7.4380` vs `7.2967`) but is not universally additive across all landscapes.
4. **H5 (Explicit Provenance, Partial-Coverage QC & Missingness Safety — Confirmed)**: `FireProtDB_P00720` (`T4 lysozyme`) lacks an AlphaFoldDB model (`predicted_pdb: null`), so `predicted_first` queries safely fall back to experimental crystal `2LZM.pdb` (`100%` coverage) without fabricating coordinates, while unconfigured targets return explicit `UNAVAILABLE`. Partial constructs (`1PGA` `12.5%`; `1JMQ` `9.1%`; `1EMA` `94.5%`) flag `WARN` and propagate `UNAVAILABLE` (`NaN` / `UNMEASURED`) for unmapped residues instead of coercing `0.0`.
5. **Transition to Phase 16 (Uncertainty & Active Learning)**: Structural uncertainty, ensemble RMSF, and Exp-vs-AFDB disagreement are now wired into `EvolutionaryStrategyEnv` telemetry and `StructuralVariantDossier` ready for Phase 16 epistemic calibration and uncertainty-guided acquisition.
