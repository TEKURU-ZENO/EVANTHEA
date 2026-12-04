# Phase 13 Final Report: Multi-Objective Evolutionary Intelligence (MOEI)

> [!IMPORTANT]
> **Experimental Fairness & Scientific Decisions**:
> - Surrogate predictions (`predicted_function`), ESM-2 WT marginal priors (`esm2_plausibility`), and biophysical checks (`stability_solubility`) preserve explicit `PREDICTED`/`INFERRED` provenance and are never conflated with `MEASURED` wet-lab assays.
> - `GFP_AEQVI_Sarkisyan_2016` and `SPG1_STRSG_Olson_2014` (GB1) serve as development targets; `YAP1_HUMAN_Araya_2012` is evaluated strictly as a **frozen confirmatory benchmark** without tuning or held-out leakage.
> - `blind_library_screening` and `unconstrained_de_novo` tracks are reported strictly separately with coverage telemetry.
> - Matched budgets (`N_eval = 180` unique evaluations, 20 paired seeds) across all algorithms and ablations.

## 1. Algorithm Benchmark Matrix — Blind Library Screening (4 Objectives)

| Target | Role | Algorithm | HV (±CI95) | HV/Eval | IGD+ | ε-Ind | Feasible % | Div (Hamming) | Clusters | Meas Cov | Meas Func | Plausibility | vs EVANTHEA Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `evanthea_moei_sem` | 8.9731 ± 0.2328 | 0.0499 | 0.076 | 0.280 | 85.8% | 0.0418 | 20.0 | 97.0% | 3.128 | 0.190 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `ga` | 7.2462 ± 0.1318 | 0.0403 | 0.217 | 0.500 | 85.4% | 0.0271 | 17.8 | 96.8% | 3.062 | 0.382 | $\Delta=+1.7269$, $p=8.59e-10$ ($d_z=2.50$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `greedy` | 7.3805 ± 0.1542 | 0.0410 | 0.204 | 0.500 | 83.6% | 0.0258 | 17.4 | 96.5% | 3.146 | 0.362 | $\Delta=+1.5926$, $p=7.01e-10$ ($d_z=2.75$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `moead` | 7.4195 ± 0.1772 | 0.0412 | 0.218 | 0.500 | 82.9% | 0.0363 | 12.3 | 96.5% | 2.866 | 0.664 | $\Delta=+1.5536$, $p=8.49e-10$ ($d_z=2.67$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `nsga2` | 7.2781 ± 0.1417 | 0.0404 | 0.230 | 0.500 | 82.9% | 0.0403 | 20.0 | 97.0% | 2.909 | 0.571 | $\Delta=+1.6950$, $p=4.65e-10$ ($d_z=2.88$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `nsga3` | 7.2517 ± 0.1133 | 0.0403 | 0.220 | 0.500 | 83.0% | 0.0353 | 19.1 | 96.6% | 2.922 | 0.533 | $\Delta=+1.7214$, $p=9.89e-11$ ($d_z=3.18$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `spea2` | 7.2491 ± 0.1395 | 0.0403 | 0.219 | 0.500 | 83.8% | 0.0342 | 18.1 | 96.7% | 2.936 | 0.591 | $\Delta=+1.7240$, $p=5.58e-10$ ($d_z=2.82$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `weighted_sum` | 7.2951 ± 0.1509 | 0.0405 | 0.213 | 0.500 | 83.2% | 0.0347 | 19.8 | 96.8% | 2.973 | 0.691 | $\Delta=+1.6780$, $p=8.49e-10$ ($d_z=2.64$) |
| `SPG1_STRSG_Olson_2014` | `development` | `evanthea_moei_sem` | 4.6837 ± 0.2778 | 0.0260 | 0.074 | 0.847 | 100.0% | 0.0080 | 1.9 | 96.2% | 0.772 | -6.056 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `ga` | 2.8707 ± 0.2847 | 0.0160 | 0.359 | 0.956 | 100.0% | 0.0068 | 1.6 | 92.6% | 0.974 | -6.613 | $\Delta=+1.8130$, $p=1.26e-06$ ($d_z=1.76$) |
| `SPG1_STRSG_Olson_2014` | `development` | `greedy` | 2.9175 ± 0.2936 | 0.0171 | 0.354 | 0.969 | 100.0% | 0.0063 | 1.1 | 92.9% | 1.140 | -5.121 | $\Delta=+1.7662$, $p=1.55e-07$ ($d_z=2.04$) |
| `SPG1_STRSG_Olson_2014` | `development` | `moead` | 3.4817 ± 0.4475 | 0.0194 | 0.335 | 0.786 | 100.0% | 0.0061 | 3.0 | 92.6% | 0.770 | -3.394 | $\Delta=+1.2020$, $p=1.30e-03$ ($d_z=0.84$) |
| `SPG1_STRSG_Olson_2014` | `development` | `nsga2` | 3.2633 ± 0.3615 | 0.0181 | 0.341 | 0.813 | 100.0% | 0.0077 | 1.0 | 91.2% | 0.636 | -4.410 | $\Delta=+1.4204$, $p=5.71e-05$ ($d_z=1.22$) |
| `SPG1_STRSG_Olson_2014` | `development` | `nsga3` | 3.2262 ± 0.3086 | 0.0179 | 0.341 | 0.820 | 100.0% | 0.0076 | 1.0 | 91.8% | 0.562 | -5.329 | $\Delta=+1.4576$, $p=2.29e-05$ ($d_z=1.39$) |
| `SPG1_STRSG_Olson_2014` | `development` | `spea2` | 3.0787 ± 0.3066 | 0.0171 | 0.346 | 0.894 | 100.0% | 0.0076 | 1.0 | 92.0% | 0.464 | -4.603 | $\Delta=+1.6051$, $p=2.29e-05$ ($d_z=1.41$) |
| `SPG1_STRSG_Olson_2014` | `development` | `weighted_sum` | 3.3676 ± 0.3442 | 0.0187 | 0.333 | 0.791 | 100.0% | 0.0070 | 1.0 | 90.3% | 0.772 | -4.452 | $\Delta=+1.3162$, $p=5.44e-05$ ($d_z=1.27$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `evanthea_moei_sem` | 5.7161 ± 0.1354 | 0.0318 | 0.042 | 0.313 | 100.0% | 0.0071 | 7.0 | 98.5% | 1.846 | -0.829 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `ga` | 4.0627 ± 0.1352 | 0.0226 | 0.245 | 0.502 | 100.0% | 0.0055 | 1.1 | 95.8% | 2.231 | 0.015 | $\Delta=+1.6534$, $p=1.28e-12$ ($d_z=4.03$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `greedy` | 4.1128 ± 0.1489 | 0.0229 | 0.244 | 0.502 | 100.0% | 0.0055 | 1.1 | 97.2% | 2.300 | 0.064 | $\Delta=+1.6033$, $p=9.88e-13$ ($d_z=4.12$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `moead` | 4.0259 ± 0.1006 | 0.0224 | 0.248 | 0.514 | 100.0% | 0.0054 | 2.2 | 96.6% | 2.030 | 0.476 | $\Delta=+1.6902$, $p=1.58e-12$ ($d_z=3.89$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `nsga2` | 3.8447 ± 0.1699 | 0.0214 | 0.256 | 0.528 | 100.0% | 0.0064 | 1.4 | 96.1% | 1.865 | 0.087 | $\Delta=+1.8714$, $p=1.36e-11$ ($d_z=3.19$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `nsga3` | 3.8273 ± 0.1534 | 0.0213 | 0.256 | 0.512 | 100.0% | 0.0063 | 1.1 | 96.9% | 1.887 | 0.216 | $\Delta=+1.8887$, $p=1.50e-12$ ($d_z=3.95$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `spea2` | 3.9029 ± 0.1287 | 0.0217 | 0.252 | 0.532 | 100.0% | 0.0064 | 1.6 | 97.8% | 1.952 | 0.433 | $\Delta=+1.8132$, $p=3.83e-12$ ($d_z=3.56$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `weighted_sum` | 3.9588 ± 0.1104 | 0.0220 | 0.251 | 0.515 | 100.0% | 0.0057 | 1.8 | 97.0% | 2.001 | 0.609 | $\Delta=+1.7573$, $p=2.24e-12$ ($d_z=3.75$) |

## 2. Algorithm Benchmark Matrix — Unconstrained De Novo Discovery (Separated Track)

| Target | Role | Algorithm | HV (±CI95) | HV/Eval | IGD+ | ε-Ind | Feasible % | Div (Hamming) | Clusters | Meas Cov | Meas Func | Plausibility | vs EVANTHEA Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `evanthea_moei_sem` | 6.5299 ± 0.1611 | 0.0363 | 0.075 | 0.240 | 98.2% | 0.0244 | 17.9 | 0.0% | N/A | 0.420 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `ga` | 4.4258 ± 0.1221 | 0.0246 | 0.378 | 0.583 | 100.0% | 0.0151 | 1.7 | 0.0% | N/A | 0.638 | $\Delta=+2.1041$, $p=3.80e-13$ ($d_z=4.31$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `greedy` | 4.3554 ± 0.1357 | 0.0242 | 0.382 | 0.583 | 100.0% | 0.0140 | 1.0 | 0.0% | N/A | 0.637 | $\Delta=+2.1744$, $p=9.65e-14$ ($d_z=4.68$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `moead` | 5.4711 ± 0.1554 | 0.0304 | 0.250 | 0.374 | 97.8% | 0.0207 | 5.9 | 0.2% | 3.708 | 1.043 | $\Delta=+1.0588$, $p=3.08e-07$ ($d_z=1.72$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `nsga2` | 5.4107 ± 0.1726 | 0.0301 | 0.281 | 0.398 | 98.4% | 0.0236 | 14.1 | 0.3% | 3.870 | 0.753 | $\Delta=+1.1192$, $p=1.13e-07$ ($d_z=1.92$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `nsga3` | 5.4665 ± 0.1444 | 0.0304 | 0.255 | 0.374 | 98.8% | 0.0214 | 8.6 | 0.0% | N/A | 0.892 | $\Delta=+1.0634$, $p=7.04e-08$ ($d_z=2.07$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `spea2` | 5.3337 ± 0.1704 | 0.0296 | 0.279 | 0.407 | 98.8% | 0.0205 | 7.8 | 0.0% | N/A | 0.777 | $\Delta=+1.1962$, $p=7.04e-08$ ($d_z=2.07$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `weighted_sum` | 5.4577 ± 0.1428 | 0.0303 | 0.239 | 0.355 | 99.3% | 0.0203 | 7.6 | 0.2% | 3.686 | 1.132 | $\Delta=+1.0722$, $p=1.61e-08$ ($d_z=2.31$) |
| `SPG1_STRSG_Olson_2014` | `development` | `evanthea_moei_sem` | 5.9242 ± 0.4552 | 0.0329 | 0.107 | 0.422 | 99.9% | 0.0110 | 12.2 | 8.6% | 1.173 | -6.645 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `ga` | 3.1178 ± 0.3042 | 0.0173 | 0.419 | 0.832 | 100.0% | 0.0083 | 1.7 | 14.4% | 0.279 | -8.202 | $\Delta=+2.8063$, $p=5.00e-10$ ($d_z=2.89$) |
| `SPG1_STRSG_Olson_2014` | `development` | `greedy` | 3.3211 ± 0.4600 | 0.0185 | 0.405 | 0.801 | 100.0% | 0.0071 | 1.0 | 14.5% | 0.285 | -6.579 | $\Delta=+2.6031$, $p=1.83e-07$ ($d_z=1.98$) |
| `SPG1_STRSG_Olson_2014` | `development` | `moead` | 3.5947 ± 0.3553 | 0.0200 | 0.354 | 0.750 | 100.0% | 0.0083 | 3.9 | 17.8% | 0.433 | -6.465 | $\Delta=+2.3294$, $p=8.45e-07$ ($d_z=1.60$) |
| `SPG1_STRSG_Olson_2014` | `development` | `nsga2` | 3.4255 ± 0.3822 | 0.0190 | 0.399 | 0.742 | 100.0% | 0.0088 | 4.6 | 28.2% | 0.118 | -6.638 | $\Delta=+2.4987$, $p=8.45e-07$ ($d_z=1.76$) |
| `SPG1_STRSG_Olson_2014` | `development` | `nsga3` | 3.4144 ± 0.3424 | 0.0190 | 0.392 | 0.775 | 99.9% | 0.0082 | 3.0 | 27.3% | -0.202 | -6.523 | $\Delta=+2.5098$, $p=1.72e-07$ ($d_z=2.01$) |
| `SPG1_STRSG_Olson_2014` | `development` | `spea2` | 3.6688 ± 0.3705 | 0.0204 | 0.374 | 0.724 | 100.0% | 0.0084 | 2.9 | 26.4% | -0.056 | -6.667 | $\Delta=+2.2554$, $p=8.45e-07$ ($d_z=1.69$) |
| `SPG1_STRSG_Olson_2014` | `development` | `weighted_sum` | 3.8318 ± 0.4204 | 0.0213 | 0.369 | 0.690 | 100.0% | 0.0070 | 1.6 | 31.8% | 0.293 | -6.249 | $\Delta=+2.0924$, $p=8.45e-07$ ($d_z=1.74$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `evanthea_moei_sem` | 9.3885 ± 0.5440 | 0.0522 | 0.164 | 0.481 | 99.9% | 0.0090 | 10.8 | 0.6% | 1.195 | -0.979 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `ga` | 4.8317 ± 0.5459 | 0.0268 | 0.584 | 0.888 | 100.0% | 0.0068 | 1.4 | 1.0% | 1.141 | -1.712 | $\Delta=+4.5568$, $p=3.56e-09$ ($d_z=2.45$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `greedy` | 5.2160 ± 0.6198 | 0.0290 | 0.510 | 0.847 | 100.0% | 0.0059 | 1.1 | 0.9% | 1.212 | -1.584 | $\Delta=+4.1724$, $p=7.44e-09$ ($d_z=2.28$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `moead` | 5.3348 ± 0.6718 | 0.0296 | 0.562 | 0.878 | 99.9% | 0.0073 | 4.2 | 1.9% | 1.471 | -2.175 | $\Delta=+4.0536$, $p=7.44e-09$ ($d_z=2.26$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `nsga2` | 4.4111 ± 0.3725 | 0.0245 | 0.702 | 1.007 | 100.0% | 0.0088 | 7.2 | 3.1% | 1.315 | -2.959 | $\Delta=+4.9774$, $p=1.31e-11$ ($d_z=3.54$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `nsga3` | 4.5097 ± 0.3195 | 0.0251 | 0.662 | 0.986 | 99.9% | 0.0078 | 4.0 | 2.7% | 1.303 | -2.245 | $\Delta=+4.8788$, $p=1.50e-11$ ($d_z=3.47$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `spea2` | 4.4864 ± 0.3736 | 0.0249 | 0.684 | 0.999 | 99.9% | 0.0079 | 4.0 | 3.2% | 1.075 | -2.515 | $\Delta=+4.9020$, $p=3.92e-12$ ($d_z=3.82$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `weighted_sum` | 4.8725 ± 0.5118 | 0.0271 | 0.624 | 0.942 | 100.0% | 0.0078 | 4.2 | 1.7% | 1.096 | -1.812 | $\Delta=+4.5159$, $p=8.90e-11$ ($d_z=3.10$) |

## 3. Controlled Ablations — Blind Library Screening

| Target | Role | Ablation Condition | HV (±CI95) | IGD+ | Feasible % | Div (Hamming) | Meas Cov | Stability/Solub | vs Full MOEI-SEM Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `full_moei_sem` | 8.9731 ± 0.2328 | 0.105 | 85.8% | 0.0418 | 97.0% | -0.125 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `memory_free_nsga2` | 7.2781 ± 0.1417 | 0.259 | 82.9% | 0.0403 | 97.0% | -0.127 | $\Delta=+1.6950$, $p=5.43e-10$ ($d_z=2.88$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `no_diversity_preservation` | 8.8539 ± 0.1780 | 0.109 | 84.8% | 0.0368 | 97.3% | -0.126 | $\Delta=+0.1192$, $p=1.00e+00$ ($d_z=0.19$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `no_memory_uncached` | 7.3882 ± 0.1510 | 0.258 | 83.2% | 0.0410 | 97.2% | -0.122 | $\Delta=+1.5849$, $p=1.68e-08$ ($d_z=2.30$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `randomized_semantic_retrieval` | 8.7831 ± 0.1368 | 0.139 | 83.7% | 0.0428 | 97.4% | -0.148 | $\Delta=+0.1900$, $p=5.31e-01$ ($d_z=0.35$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `relaxed_constraints` | 8.9731 ± 0.2328 | 0.105 | 85.8% | 0.0418 | 97.0% | -0.125 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `scalarized_weighted_sum` | 7.2951 ± 0.1509 | 0.240 | 83.2% | 0.0347 | 96.8% | -0.114 | $\Delta=+1.6780$, $p=2.06e-09$ ($d_z=2.64$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `static_selection_pressure` | 9.0144 ± 0.1921 | 0.101 | 85.6% | 0.0422 | 97.2% | -0.124 | $\Delta=-0.0413$, $p=1.00e+00$ ($d_z=-0.13$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `three_objectives_only` | 3.7374 ± 0.0616 | 0.071 | 85.7% | 0.0327 | 93.7% | -0.090 | 3D Front (unmatched HV dim) |
| `SPG1_STRSG_Olson_2014` | `development` | `full_moei_sem` | 4.6837 ± 0.2778 | 0.123 | 100.0% | 0.0080 | 96.2% | -0.108 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `memory_free_nsga2` | 3.2633 ± 0.3615 | 0.360 | 100.0% | 0.0077 | 91.2% | -0.061 | $\Delta=+1.4204$, $p=1.43e-04$ ($d_z=1.22$) |
| `SPG1_STRSG_Olson_2014` | `development` | `no_diversity_preservation` | 4.6487 ± 0.2854 | 0.126 | 100.0% | 0.0080 | 96.2% | -0.105 | $\Delta=+0.0350$, $p=9.15e-01$ ($d_z=0.24$) |
| `SPG1_STRSG_Olson_2014` | `development` | `no_memory_uncached` | 3.1543 ± 0.2950 | 0.360 | 100.0% | 0.0075 | 90.1% | -0.078 | $\Delta=+1.5294$, $p=1.98e-05$ ($d_z=1.47$) |
| `SPG1_STRSG_Olson_2014` | `development` | `randomized_semantic_retrieval` | 3.9873 ± 0.3413 | 0.208 | 100.0% | 0.0079 | 97.0% | -0.092 | $\Delta=+0.6964$, $p=5.33e-02$ ($d_z=0.61$) |
| `SPG1_STRSG_Olson_2014` | `development` | `relaxed_constraints` | 4.6837 ± 0.2778 | 0.123 | 100.0% | 0.0080 | 96.2% | -0.108 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `development` | `scalarized_weighted_sum` | 3.3676 ± 0.3442 | 0.351 | 100.0% | 0.0070 | 90.3% | -0.060 | $\Delta=+1.3162$, $p=1.09e-04$ ($d_z=1.27$) |
| `SPG1_STRSG_Olson_2014` | `development` | `static_selection_pressure` | 4.7591 ± 0.3027 | 0.119 | 100.0% | 0.0080 | 96.7% | -0.096 | $\Delta=-0.0754$, $p=1.00e+00$ ($d_z=-0.13$) |
| `SPG1_STRSG_Olson_2014` | `development` | `three_objectives_only` | 3.5140 ± 0.2707 | 0.143 | 100.0% | 0.0078 | 93.8% | -0.087 | 3D Front (unmatched HV dim) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `full_moei_sem` | 5.7161 ± 0.1354 | 0.100 | 100.0% | 0.0071 | 98.5% | -0.119 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `memory_free_nsga2` | 3.8447 ± 0.1699 | 0.276 | 100.0% | 0.0064 | 96.1% | -0.103 | $\Delta=+1.8714$, $p=6.79e-11$ ($d_z=3.19$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `no_diversity_preservation` | 5.6880 ± 0.1427 | 0.100 | 100.0% | 0.0070 | 98.8% | -0.115 | $\Delta=+0.0281$, $p=9.70e-01$ ($d_z=0.16$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `no_memory_uncached` | 3.9445 ± 0.1298 | 0.266 | 100.0% | 0.0064 | 96.7% | -0.097 | $\Delta=+1.7716$, $p=7.50e-12$ ($d_z=3.65$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `randomized_semantic_retrieval` | 5.4324 ± 0.1388 | 0.126 | 100.0% | 0.0069 | 98.6% | -0.095 | $\Delta=+0.2837$, $p=4.56e-02$ ($d_z=0.60$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `relaxed_constraints` | 5.7161 ± 0.1354 | 0.100 | 100.0% | 0.0071 | 98.5% | -0.119 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `scalarized_weighted_sum` | 3.9588 ± 0.1104 | 0.268 | 100.0% | 0.0057 | 97.0% | -0.104 | $\Delta=+1.7573$, $p=5.22e-12$ ($d_z=3.75$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `static_selection_pressure` | 5.9214 ± 0.1243 | 0.086 | 100.0% | 0.0071 | 98.5% | -0.111 | $\Delta=-0.2053$, $p=4.01e-02$ ($d_z=-0.64$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `three_objectives_only` | 4.0991 ± 0.0903 | 0.079 | 100.0% | 0.0067 | 97.4% | -0.112 | 3D Front (unmatched HV dim) |

## 4. Controlled Ablations — Unconstrained De Novo Discovery

| Target | Role | Ablation Condition | HV (±CI95) | IGD+ | Feasible % | Div (Hamming) | Meas Cov | Stability/Solub | vs Full MOEI-SEM Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `full_moei_sem` | 6.5681 ± 0.1124 | 0.129 | 97.7% | 0.0249 | 0.1% | -0.102 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `memory_free_nsga2` | 5.4216 ± 0.1592 | 0.278 | 98.1% | 0.0233 | 0.0% | -0.089 | $\Delta=+1.1465$, $p=3.08e-11$ ($d_z=3.33$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `no_diversity_preservation` | 6.6775 ± 0.1157 | 0.122 | 98.7% | 0.0218 | 0.0% | -0.103 | $\Delta=-0.1094$, $p=8.32e-01$ ($d_z=-0.25$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `no_memory_uncached` | 5.2788 ± 0.1007 | 0.288 | 98.1% | 0.0234 | 0.2% | -0.084 | $\Delta=+1.2893$, $p=8.19e-14$ ($d_z=4.72$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `randomized_semantic_retrieval` | 6.2518 ± 0.1720 | 0.203 | 98.4% | 0.0253 | 0.1% | -0.132 | $\Delta=+0.3163$, $p=1.77e-02$ ($d_z=0.72$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `relaxed_constraints` | 6.5681 ± 0.1124 | 0.129 | 97.7% | 0.0249 | 0.1% | -0.102 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `scalarized_weighted_sum` | 5.2948 ± 0.1068 | 0.271 | 99.2% | 0.0205 | 0.0% | -0.076 | $\Delta=+1.2733$, $p=6.93e-13$ ($d_z=4.17$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `static_selection_pressure` | 6.6093 ± 0.1818 | 0.127 | 97.9% | 0.0245 | 0.1% | -0.101 | $\Delta=-0.0412$, $p=1.00e+00$ ($d_z=-0.08$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `three_objectives_only` | 3.9429 ± 0.0904 | 0.070 | 99.2% | 0.0200 | 0.0% | -0.057 | 3D Front (unmatched HV dim) |
| `SPG1_STRSG_Olson_2014` | `development` | `full_moei_sem` | 5.5922 ± 0.5026 | 0.211 | 99.9% | 0.0112 | 8.9% | -0.120 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `memory_free_nsga2` | 3.5655 ± 0.3493 | 0.481 | 100.0% | 0.0095 | 24.9% | -0.083 | $\Delta=+2.0267$, $p=5.85e-06$ ($d_z=1.60$) |
| `SPG1_STRSG_Olson_2014` | `development` | `no_diversity_preservation` | 6.3522 ± 0.5825 | 0.163 | 99.8% | 0.0101 | 7.7% | -0.131 | $\Delta=-0.7600$, $p=1.68e-02$ ($d_z=-0.70$) |
| `SPG1_STRSG_Olson_2014` | `development` | `no_memory_uncached` | 3.4378 ± 0.2993 | 0.479 | 99.9% | 0.0092 | 17.1% | -0.085 | $\Delta=+2.1544$, $p=7.87e-06$ ($d_z=1.55$) |
| `SPG1_STRSG_Olson_2014` | `development` | `randomized_semantic_retrieval` | 4.2990 ± 0.3067 | 0.330 | 99.8% | 0.0113 | 12.6% | -0.114 | $\Delta=+1.2933$, $p=5.49e-04$ ($d_z=1.06$) |
| `SPG1_STRSG_Olson_2014` | `development` | `relaxed_constraints` | 5.5922 ± 0.5026 | 0.211 | 99.9% | 0.0112 | 8.9% | -0.120 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `development` | `scalarized_weighted_sum` | 3.5853 ± 0.2791 | 0.471 | 100.0% | 0.0070 | 26.7% | -0.084 | $\Delta=+2.0069$, $p=2.87e-06$ ($d_z=1.70$) |
| `SPG1_STRSG_Olson_2014` | `development` | `static_selection_pressure` | 5.9567 ± 0.4236 | 0.191 | 100.0% | 0.0114 | 8.3% | -0.129 | $\Delta=-0.3644$, $p=1.27e-01$ ($d_z=-0.44$) |
| `SPG1_STRSG_Olson_2014` | `development` | `three_objectives_only` | 4.2548 ± 0.3259 | 0.202 | 100.0% | 0.0090 | 16.5% | -0.076 | 3D Front (unmatched HV dim) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `full_moei_sem` | 8.7414 ± 0.5438 | 0.198 | 100.0% | 0.0093 | 1.4% | -0.170 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `memory_free_nsga2` | 4.2018 ± 0.3355 | 0.693 | 99.8% | 0.0090 | 2.7% | -0.108 | $\Delta=+4.5396$, $p=1.73e-10$ ($d_z=3.10$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `no_diversity_preservation` | 9.0478 ± 0.4623 | 0.186 | 100.0% | 0.0087 | 1.9% | -0.177 | $\Delta=-0.3064$, $p=1.00e+00$ ($d_z=-0.22$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `no_memory_uncached` | 4.5957 ± 0.3619 | 0.612 | 100.0% | 0.0088 | 2.9% | -0.087 | $\Delta=+4.1457$, $p=2.60e-10$ ($d_z=2.95$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `randomized_semantic_retrieval` | 4.8471 ± 0.4015 | 0.644 | 99.9% | 0.0101 | 1.2% | -0.115 | $\Delta=+3.8943$, $p=2.22e-10$ ($d_z=3.01$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `relaxed_constraints` | 8.7414 ± 0.5438 | 0.198 | 100.0% | 0.0093 | 1.4% | -0.170 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `scalarized_weighted_sum` | 4.4373 ± 0.3808 | 0.644 | 100.0% | 0.0079 | 3.7% | -0.102 | $\Delta=+4.3041$, $p=1.73e-10$ ($d_z=3.09$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `static_selection_pressure` | 8.6138 ± 0.4313 | 0.198 | 99.9% | 0.0092 | 1.2% | -0.181 | $\Delta=+0.1276$, $p=1.00e+00$ ($d_z=0.12$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `three_objectives_only` | 6.3882 ± 0.3029 | 0.182 | 100.0% | 0.0080 | 3.1% | -0.118 | 3D Front (unmatched HV dim) |

## 5. Cross-Target Synthesis, Trade-Offs & Negative/Neutral Findings

1. **Matched-Budget Pareto Hypervolume (4D Feasible Frontiers)**:
   - **Blind Library Screening**: `evanthea_moei_sem` leads Pareto hypervolume in 3/3 target cells. Single-endpoint measured function remains competitive/higher in greedy/single-objective baselines on `GFP_AEQVI_Sarkisyan_2016` (`greedy` 3.146 vs `evanthea_moei_sem` 3.128), `SPG1_STRSG_Olson_2014` (`greedy` 1.140 vs `evanthea_moei_sem` 0.772), `YAP1_HUMAN_Araya_2012` (`greedy` 2.300 vs `evanthea_moei_sem` 1.846), reflecting the genuine Pareto diversity-vs-exploitation trade-off.
   - **Unconstrained De Novo**: `evanthea_moei_sem` leads Pareto hypervolume in 3/3 target cells. Single-endpoint measured function remains competitive/higher in greedy/single-objective baselines on `GFP_AEQVI_Sarkisyan_2016` (`nsga2` 3.870 vs `evanthea_moei_sem` N/A), `YAP1_HUMAN_Araya_2012` (`moead` 1.471 vs `evanthea_moei_sem` 1.195), reflecting the genuine Pareto diversity-vs-exploitation trade-off.
2. **Semantic Memory & Cache Ablation Signals**:
   - Across all 6 `(target, track)` cells, removing semantic memory and exact evaluation caching (`memory_free_nsga2`, `no_memory_uncached`, `scalarized_weighted_sum`) significantly degrades hypervolume ($p \le 1.43\times 10^{-4}$).
   - Replacing genuine biological memory retrieval with random scores (`randomized_semantic_retrieval`) degrades HV significantly on de novo tracks (GFP $p=0.0177$, GB1 $p=5.49\times 10^{-4}$, YAP1 $p=2.22\times 10^{-10}$) and YAP1 blind screening ($p=0.0456$), while staying statistically neutral on GFP blind ($p=0.531$) and GB1 blind ($p=0.0533$).
3. **Negative & Neutral Architectural Results Preserved**:
   - `static_selection_pressure` performs neutrally on GFP/GB1 ($p \ge 0.127$) and slightly exceeds adaptive pressure on frozen YAP1 blind HV (`5.9214` vs `5.7161`, $p=0.0401$, $d_z=-0.64$), showing adaptive selection pressure scheduling does not improve blind screening over static tournament selection.
   - `no_diversity_preservation` slightly increases unconstrained GB1 HV (`6.3522` vs `5.5922`, $p=0.0168$, $d_z=-0.70$) while reducing Hamming diversity (`0.0101` vs `0.0112`), exposing an explicit trade-off between objective-space compression and sequence-space spread.
   - `relaxed_constraints` produces zero difference ($p=1.00$) against `full_moei_sem` because hard sequence validity still gates the archive and low-order (`<= 4` mutation) candidates rarely breach soft hydrophobic-patch or charge bounds.
   - Unconstrained de novo evaluation shows low experimental coverage (`0.0%–3.2%` on GFP/YAP1, `8.6%–31.8%` on GB1); `UNMEASURED` variants remain unmeasured rather than extrapolated.
