# Phase 12 Final Report: SEM — Semantic Evolutionary Memory

> [!IMPORTANT]
> **Experimental Fairness & Leakage Controls**:
> - Development targets (`GFP_AEQVI_Sarkisyan_2016` and `SPG1_STRSG_Olson_2014`) are reported strictly separately.
> - `YAP1_HUMAN_Araya_2012` is evaluated strictly as a **frozen confirmatory benchmark** without hyperparameter tuning against held-out labels.
> - `blind_library_screening` and `unconstrained_de_novo` remain strictly separated with explicit measured coverage.
> - Matched `N_eval = 180` unique-evaluation budgets across 20 paired seeds (`42 + 17*k`, `k = 0..19`).

## 1. Controlled 10-Arm SEM Ablations (`M0–M9`) — Blind Library Screening (`TabularBootstrapSurrogate`)

| Target | Role | Group | Uniq Evals | Cache Hits | Coverage | Archive Mean (±CI95) | Top-1 Mean | Top-5% Hit | Hamming Div | Entropy | Regions | vs M2 Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M0_no_memory` | 166.0 | 0.0 | 100.0% | 3.6746 ± 0.0216 | 3.8804 | 19.0% | 0.0266 | 0.955 | 0.0 | $\Delta=+0.0311$, $p=5.58e-01$ ($d_z=0.42$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M1_exact_cache_only` | 171.9 | 0.3 | 100.0% | 3.6877 ± 0.0134 | 3.9009 | 22.5% | 0.0268 | 0.952 | 0.0 | $\Delta=+0.0180$, $p=8.94e-01$ ($d_z=0.28$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M2_full_semantic_memory` | 176.2 | 1.8 | 100.0% | 3.7057 ± 0.0215 | 3.9246 | 37.5% | 0.0320 | 0.951 | 176.2 | **Reference (M2)** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M3_randomized_retrieval` | 168.9 | 0.1 | 100.0% | 3.6811 ± 0.0154 | 3.8913 | 21.0% | 0.0276 | 0.952 | 168.8 | $\Delta=+0.0246$, $p=5.58e-01$ ($d_z=0.43$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M4_shuffled_evidence` | 168.1 | 1.9 | 100.0% | 3.6686 ± 0.0202 | 3.8763 | 19.5% | 0.0293 | 0.957 | 168.1 | $\Delta=+0.0371$, $p=3.24e-01$ ($d_z=0.50$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M5_no_mutation_memory` | 160.8 | 1.6 | 100.0% | 3.6836 ± 0.0168 | 3.8759 | 23.0% | 0.0277 | 0.956 | 160.6 | $\Delta=+0.0221$, $p=6.05e-01$ ($d_z=0.39$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M6_no_interaction_memory` | 174.6 | 1.6 | 100.0% | 3.7225 ± 0.0232 | 3.9253 | 39.0% | 0.0318 | 0.949 | 174.6 | $\Delta=-0.0168$, $p=6.05e-01$ ($d_z=-0.37$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M7_no_lineage_memory` | 177.0 | 1.1 | 100.0% | 3.6978 ± 0.0205 | 3.9104 | 31.5% | 0.0330 | 0.956 | 177.0 | $\Delta=+0.0079$, $p=9.53e-01$ ($d_z=0.12$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M8_no_population_landscape` | 173.7 | 2.4 | 100.0% | 3.7238 ± 0.0230 | 3.9514 | 39.0% | 0.0310 | 0.947 | 0.0 | $\Delta=-0.0181$, $p=8.94e-01$ ($d_z=-0.28$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M9_static_semantic_memory` | 179.9 | 1.6 | 100.0% | 3.7160 ± 0.0166 | 3.9040 | 36.5% | 0.0315 | 0.942 | 0.0 | $\Delta=-0.0104$, $p=9.53e-01$ ($d_z=-0.16$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M0_no_memory` | 179.0 | 0.0 | 100.0% | 1.3676 ± 0.1365 | 1.9592 | 59.0% | 0.0078 | 0.899 | 0.0 | $\Delta=+0.1324$, $p=3.46e-01$ ($d_z=0.45$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M1_exact_cache_only` | 173.9 | 4.1 | 100.0% | 1.4500 ± 0.1390 | 2.0491 | 67.0% | 0.0076 | 0.891 | 0.0 | $\Delta=+0.0500$, $p=1.00e+00$ ($d_z=0.17$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M2_full_semantic_memory` | 173.4 | 2.6 | 100.0% | 1.5000 ± 0.0596 | 2.0959 | 79.0% | 0.0082 | 0.917 | 162.6 | **Reference (M2)** |
| `SPG1_STRSG_Olson_2014` | `development` | `M3_randomized_retrieval` | 177.8 | 3.0 | 100.0% | 1.4189 ± 0.1233 | 2.0932 | 68.0% | 0.0077 | 0.895 | 153.3 | $\Delta=+0.0811$, $p=8.06e-01$ ($d_z=0.33$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M4_shuffled_evidence` | 165.2 | 1.9 | 100.0% | 1.0674 ± 0.0796 | 1.8106 | 37.5% | 0.0084 | 0.930 | 157.8 | $\Delta=+0.4326$, $p=7.04e-07$ ($d_z=1.88$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M5_no_mutation_memory` | 169.0 | 24.4 | 100.0% | 1.4556 ± 0.1061 | 2.0441 | 68.0% | 0.0078 | 0.906 | 154.2 | $\Delta=+0.0444$, $p=1.00e+00$ ($d_z=0.18$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M6_no_interaction_memory` | 173.4 | 2.6 | 100.0% | 1.5000 ± 0.0596 | 2.0959 | 79.0% | 0.0082 | 0.917 | 162.6 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M7_no_lineage_memory` | 170.3 | 1.7 | 100.0% | 1.4843 ± 0.0522 | 2.0404 | 75.5% | 0.0082 | 0.918 | 163.1 | $\Delta=+0.0157$, $p=1.00e+00$ ($d_z=0.07$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M8_no_population_landscape` | 172.4 | 2.5 | 100.0% | 1.6213 ± 0.0608 | 2.1447 | 86.0% | 0.0080 | 0.894 | 0.0 | $\Delta=-0.1213$, $p=3.36e-02$ ($d_z=-0.71$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M9_static_semantic_memory` | 175.6 | 2.5 | 100.0% | 1.6459 ± 0.0371 | 2.1730 | 84.5% | 0.0079 | 0.899 | 0.0 | $\Delta=-0.1459$, $p=1.58e-02$ ($d_z=-0.80$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M0_no_memory` | 180.0 | 0.0 | 100.0% | 2.4573 ± 0.0934 | 4.3430 | 38.5% | 0.0060 | 0.824 | 0.0 | $\Delta=+0.6625$, $p=1.67e-07$ ($d_z=2.07$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M1_exact_cache_only` | 178.9 | 1.2 | 100.0% | 2.5469 ± 0.1671 | 4.7264 | 43.5% | 0.0060 | 0.815 | 0.0 | $\Delta=+0.5729$, $p=1.53e-04$ ($d_z=1.25$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M2_full_semantic_memory` | 165.7 | 3.5 | 100.0% | 3.1198 ± 0.1285 | 5.6688 | 69.5% | 0.0066 | 0.864 | 127.0 | **Reference (M2)** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M3_randomized_retrieval` | 180.0 | 1.4 | 100.0% | 2.6833 ± 0.1704 | 5.1539 | 49.5% | 0.0059 | 0.820 | 114.8 | $\Delta=+0.4365$, $p=4.96e-03$ ($d_z=0.87$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M4_shuffled_evidence` | 174.2 | 3.2 | 100.0% | 2.1926 ± 0.1995 | 4.3309 | 31.0% | 0.0067 | 0.873 | 154.2 | $\Delta=+0.9272$, $p=5.86e-06$ ($d_z=1.62$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M5_no_mutation_memory` | 167.6 | 12.0 | 100.0% | 2.5662 ± 0.2215 | 4.4903 | 46.5% | 0.0062 | 0.838 | 125.0 | $\Delta=+0.5536$, $p=2.24e-04$ ($d_z=1.19$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M6_no_interaction_memory` | 165.7 | 3.5 | 100.0% | 3.1198 ± 0.1285 | 5.6688 | 69.5% | 0.0066 | 0.864 | 127.0 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M7_no_lineage_memory` | 175.5 | 3.5 | 100.0% | 3.1837 ± 0.1340 | 5.7607 | 70.0% | 0.0066 | 0.872 | 145.0 | $\Delta=-0.0638$, $p=1.00e+00$ ($d_z=-0.12$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M8_no_population_landscape` | 174.7 | 3.8 | 100.0% | 3.0807 ± 0.1674 | 5.3978 | 65.5% | 0.0059 | 0.828 | 0.0 | $\Delta=+0.0391$, $p=1.00e+00$ ($d_z=0.08$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M9_static_semantic_memory` | 178.6 | 4.1 | 100.0% | 3.1428 ± 0.1231 | 5.6165 | 69.5% | 0.0058 | 0.827 | 0.0 | $\Delta=-0.0230$, $p=1.00e+00$ ($d_z=-0.07$) |

## 2. Controlled 10-Arm SEM Ablations (`M0–M9`) — Unconstrained De Novo Discovery (`TabularBootstrapSurrogate`, Separated)

| Target | Role | Group | Uniq Evals | Cache Hits | Coverage | Archive Mean (±CI95) | Top-1 Mean | Top-5% Hit | Hamming Div | Entropy | Regions | vs M2 Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M0_no_memory` | 171.0 | 0.0 | 1.0% | 3.6515 ± 0.1196 | 3.6515 | 0.0% | 0.0120 | 0.933 | 0.0 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M1_exact_cache_only` | 170.7 | 0.8 | 1.0% | 3.6515 ± 0.1196 | 3.6515 | 0.0% | 0.0120 | 0.932 | 0.0 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M2_full_semantic_memory` | 133.3 | 48.7 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0122 | 0.889 | 81.6 | **Reference (M2)** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M3_randomized_retrieval` | 108.9 | 41.1 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0113 | 0.794 | 60.2 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M4_shuffled_evidence` | 88.5 | 48.5 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0114 | 0.807 | 60.2 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M5_no_mutation_memory` | 115.3 | 54.7 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0109 | 0.781 | 64.2 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M6_no_interaction_memory` | 133.0 | 49.0 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0122 | 0.889 | 81.5 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M7_no_lineage_memory` | 136.3 | 51.6 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0123 | 0.889 | 81.5 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M8_no_population_landscape` | 118.5 | 46.5 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0121 | 0.894 | 0.0 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M9_static_semantic_memory` | 74.4 | 96.6 | 0.0% | UNMEASURED | UNMEASURED | 0.0% | 0.0126 | 0.897 | 0.0 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M0_no_memory` | 172.0 | 0.0 | 81.5% | 1.2986 ± 0.1094 | 1.8079 | 62.7% | 0.0063 | 0.882 | 0.0 | $\Delta=+0.1604$, $p=4.42e-02$ ($d_z=0.65$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M1_exact_cache_only` | 170.4 | 5.4 | 82.0% | 1.3090 ± 0.1089 | 1.8079 | 64.1% | 0.0063 | 0.880 | 0.0 | $\Delta=+0.1500$, $p=4.42e-02$ ($d_z=0.60$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M2_full_semantic_memory` | 136.1 | 48.0 | 100.0% | 1.4590 ± 0.0354 | 1.8477 | 88.5% | 0.0066 | 0.922 | 71.1 | **Reference (M2)** |
| `SPG1_STRSG_Olson_2014` | `development` | `M3_randomized_retrieval` | 145.1 | 47.9 | 100.0% | 1.3065 ± 0.0347 | 1.6628 | 75.5% | 0.0066 | 0.904 | 74.0 | $\Delta=+0.1525$, $p=2.24e-05$ ($d_z=1.48$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M4_shuffled_evidence` | 123.1 | 70.9 | 100.0% | 1.3034 ± 0.0527 | 1.6080 | 73.0% | 0.0067 | 0.913 | 75.2 | $\Delta=+0.1556$, $p=1.08e-03$ ($d_z=1.05$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M5_no_mutation_memory` | 146.2 | 47.8 | 100.0% | 1.3330 ± 0.0364 | 1.6130 | 83.0% | 0.0066 | 0.917 | 76.3 | $\Delta=+0.1260$, $p=5.60e-04$ ($d_z=1.13$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M6_no_interaction_memory` | 136.0 | 48.0 | 100.0% | 1.4590 ± 0.0354 | 1.8477 | 88.5% | 0.0066 | 0.922 | 71.1 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M7_no_lineage_memory` | 134.5 | 46.5 | 100.0% | 1.4577 ± 0.0310 | 1.8468 | 88.0% | 0.0066 | 0.909 | 71.0 | $\Delta=+0.0013$, $p=1.00e+00$ ($d_z=0.02$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M8_no_population_landscape` | 128.8 | 49.1 | 100.0% | 1.5017 ± 0.0293 | 1.9413 | 89.0% | 0.0063 | 0.936 | 0.0 | $\Delta=-0.0427$, $p=4.42e-02$ ($d_z=-0.65$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M9_static_semantic_memory` | 84.9 | 95.1 | 100.0% | 1.5351 ± 0.0192 | 1.8970 | 93.0% | 0.0064 | 0.850 | 0.0 | $\Delta=-0.0761$, $p=2.66e-03$ ($d_z=-0.95$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M0_no_memory` | 179.0 | 0.0 | 12.0% | 2.2593 ± 0.4901 | 2.8389 | 24.2% | 0.0053 | 0.845 | 0.0 | $\Delta=+2.1645$, $p=9.20e-06$ ($d_z=2.63$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M1_exact_cache_only` | 175.8 | 12.4 | 14.0% | 2.1140 ± 0.4517 | 2.6518 | 21.7% | 0.0054 | 0.844 | 0.0 | $\Delta=+2.1678$, $p=9.00e-06$ ($d_z=2.69$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M2_full_semantic_memory` | 29.9 | 137.2 | 9.0% | 4.4340 ± 0.0402 | 4.4340 | 90.0% | 0.0049 | 0.835 | 19.8 | **Reference (M2)** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M3_randomized_retrieval` | 157.0 | 34.0 | 36.0% | 1.2828 ± 0.0776 | 1.6125 | 0.0% | 0.0059 | 0.852 | 86.7 | $\Delta=+3.1589$, $p=3.53e-20$ ($d_z=13.75$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M4_shuffled_evidence` | 151.2 | 41.9 | 39.5% | 1.3125 ± 0.0553 | 1.6061 | 0.0% | 0.0059 | 0.858 | 96.5 | $\Delta=+3.1303$, $p=9.92e-22$ ($d_z=17.23$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M5_no_mutation_memory` | 155.6 | 28.1 | 41.5% | 1.2479 ± 0.0802 | 1.5975 | 0.0% | 0.0058 | 0.846 | 91.5 | $\Delta=+3.1953$, $p=9.92e-22$ ($d_z=17.21$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M6_no_interaction_memory` | 24.3 | 142.7 | 6.6% | 4.2444 ± 0.2390 | 4.3222 | 60.0% | 0.0049 | 0.869 | 16.5 | $\Delta=+0.0849$, $p=1.00e+00$ ($d_z=0.30$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M7_no_lineage_memory` | 38.8 | 129.2 | 8.0% | 4.4545 ± 0.0000 | 4.4545 | 80.0% | 0.0051 | 0.824 | 25.4 | $\Delta=-0.0231$, $p=1.00e+00$ ($d_z=-0.25$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M8_no_population_landscape` | 25.9 | 141.1 | 7.0% | 4.3411 ± 0.1743 | 4.3411 | 70.0% | 0.0048 | 0.886 | 0.0 | $\Delta=+0.1015$, $p=1.00e+00$ ($d_z=0.29$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M9_static_semantic_memory` | 21.2 | 116.8 | 9.0% | 4.4545 ± 0.0000 | 4.4545 | 90.0% | 0.0046 | 0.871 | 0.0 | $\Delta=-0.0231$, $p=1.00e+00$ ($d_z=-0.25$) |

## 3. PLM Closed-Loop Surrogate (`ESM-2 150M LoRA`) Confirmatory Comparison — Blind Library Screening

| Target | Role | Group | Uniq Evals | Cache Hits | Coverage | Archive Mean (±CI95) | Top-1 Mean | Top-5% Hit | vs M2 Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M0_no_memory` | 180.0 | 0.0 | 100.0% | 3.6608 ± 0.0306 | 3.8980 | 20.0% | $\Delta=+0.0348$, $p=8.30e-02$ ($d_z=0.41$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M1_exact_cache_only` | 174.0 | 0.1 | 100.0% | 3.6403 ± 0.0328 | 3.8679 | 17.5% | $\Delta=+0.0552$, $p=5.83e-02$ ($d_z=0.53$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M2_full_semantic_memory` | 179.9 | 1.5 | 100.0% | 3.6955 ± 0.0222 | 3.8981 | 26.0% | **Reference (M2)** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `M4_shuffled_evidence` | 180.0 | 2.0 | 100.0% | 3.6304 ± 0.0250 | 3.8451 | 15.0% | $\Delta=+0.0652$, $p=4.45e-03$ ($d_z=0.83$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M0_no_memory` | 167.0 | 0.0 | 100.0% | 1.1074 ± 0.1043 | 1.8621 | 44.5% | $\Delta=+0.2007$, $p=8.90e-03$ ($d_z=0.65$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M1_exact_cache_only` | 168.4 | 2.7 | 100.0% | 1.1308 ± 0.1038 | 1.8702 | 46.5% | $\Delta=+0.1773$, $p=7.00e-03$ ($d_z=0.75$) |
| `SPG1_STRSG_Olson_2014` | `development` | `M2_full_semantic_memory` | 161.4 | 1.9 | 100.0% | 1.3081 ± 0.0531 | 1.9558 | 63.0% | **Reference (M2)** |
| `SPG1_STRSG_Olson_2014` | `development` | `M4_shuffled_evidence` | 152.4 | 1.2 | 100.0% | 0.8712 ± 0.0776 | 1.6688 | 28.0% | $\Delta=+0.4368$, $p=1.14e-08$ ($d_z=2.28$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M0_no_memory` | 170.0 | 0.0 | 100.0% | 2.6262 ± 0.1900 | 5.0689 | 47.0% | $\Delta=+0.4825$, $p=5.42e-03$ ($d_z=0.70$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M1_exact_cache_only` | 176.8 | 1.4 | 100.0% | 2.5152 ± 0.1724 | 4.6182 | 40.5% | $\Delta=+0.5935$, $p=6.79e-05$ ($d_z=1.20$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M2_full_semantic_memory` | 167.8 | 3.2 | 100.0% | 3.1087 ± 0.1742 | 5.9402 | 62.0% | **Reference (M2)** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `M4_shuffled_evidence` | 165.3 | 3.0 | 100.0% | 1.8657 ± 0.0984 | 3.4790 | 19.5% | $\Delta=+1.2429$, $p=1.12e-09$ ($d_z=2.63$) |

## 4. Retrieval Telemetry & Separate Compute Accounting

| Target | Experiment Type | Surrogate | Group | Retrieval Evidence Rate | Mean Latency (ms) | Retrieval Time (s) | Model Eval Time (s) | Total Runtime (s) |
|---|---|---|---|---:|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 0.0180 | 0.3035 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 0.0168 | 0.3174 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.335 | 4.9589 | 0.0225 | 5.9139 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M3_randomized_retrieval` | 100.0% | 0.001 | 0.0136 | 0.0126 | 0.3386 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.203 | 2.8303 | 0.0139 | 3.3928 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 0.0137 | 0.1715 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 0.0121 | 0.1685 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.162 | 0.1574 | 0.0118 | 1.4120 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M3_randomized_retrieval` | 100.0% | 0.003 | 0.0019 | 0.0092 | 0.3455 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.119 | 0.0846 | 0.0072 | 0.3771 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 0.0154 | 0.5274 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 0.0154 | 0.5476 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.169 | 2.4909 | 0.0158 | 3.5207 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M3_randomized_retrieval` | 100.0% | 0.002 | 0.0203 | 0.0142 | 0.6641 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.157 | 2.1674 | 0.0148 | 3.0897 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 0.0115 | 0.1538 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 0.0110 | 0.2244 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.101 | 0.0995 | 0.0079 | 0.7367 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M3_randomized_retrieval` | 100.0% | 0.002 | 0.0016 | 0.0074 | 0.3181 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.070 | 0.0733 | 0.0066 | 0.3268 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 0.0141 | 0.5810 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 0.0146 | 0.6435 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.156 | 2.2146 | 0.0130 | 3.1200 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M3_randomized_retrieval` | 100.0% | 0.002 | 0.0237 | 0.0148 | 0.8162 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `TabularBootstrapSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.166 | 2.4637 | 0.0147 | 3.4051 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 0.0131 | 0.1893 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 0.0133 | 0.2494 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.123 | 0.1076 | 0.0037 | 2.4130 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M3_randomized_retrieval` | 100.0% | 0.003 | 0.0027 | 0.0131 | 0.5342 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `TabularBootstrapSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.153 | 0.1598 | 0.0134 | 0.6897 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 8.5316 | 8.8998 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 4.9913 | 5.4019 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.379 | 5.7667 | 4.5660 | 11.4562 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.372 | 5.6227 | 5.5573 | 12.1298 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 8.0808 | 8.5325 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 5.6458 | 6.1686 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.159 | 2.1174 | 2.6302 | 5.6372 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.148 | 1.7633 | 4.1422 | 6.6451 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M0_no_memory` | 0.0% | 0.000 | 0.0000 | 7.8650 | 8.6336 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M1_exact_cache_only` | 0.0% | 0.000 | 0.0000 | 3.5034 | 4.2426 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M2_full_semantic_memory` | 100.0% | 0.188 | 2.6619 | 2.1758 | 5.9122 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `PLMClosedLoopSurrogate` | `M4_shuffled_evidence` | 100.0% | 0.222 | 3.0621 | 3.9455 | 8.1785 |
