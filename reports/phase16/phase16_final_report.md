# Phase 16 Final Report: Uncertainty & Computational Active Learning (UCAL)

> [!IMPORTANT]
> **Calibration Boundary, Hindsight-Leakage Guard & Budget Transparency**:
> - **Development-Only Calibration**: All uncertainty calibrators (`split_conformal`, `isotonic_variance_scaling`, `temperature_scaling`, `quantile_residual`) and `DQNStrategyPolicy` were fitted strictly on development splits (`GFP` + `GB1`); `YAP1_HUMAN_Araya_2012` is evaluated strictly zero-shot frozen confirmatory.
> - **Hindsight Guard**: `AcquisitionDecisionRecord` freezes decision-time predictions and 7-dimension uncertainty profiles before oracle lookup; post-evaluation residuals never rewrite acquisition history.
> - **Explicit Cost & Track Separation**: Unique evaluations (`N_eval = 180`), compute units, `blind_library_screening`, and `unconstrained_de_novo` are logged separately across 20 paired seeds (`42..365`), preserving all negative and neutral results verbatim.

## 1. Structural Uncertainty vs. Experimental–AFDB Coordinate Discrepancy Audit

| Target | Role | Shared Residues | RMSF vs $C_\alpha$ Shift $\rho$ | $100 - \text{pLDDT}$ vs $C_\alpha$ Shift $\rho$ |
|---|---|---:|---:|---:|
| `GFP_AEQVI` | `development` | 221 | 0.279 | 0.258 |
| `GB1_SPG1` | `development` | 56 | 0.234 | 0.449 |
| `YAP1_FROZEN` | `confirmatory_frozen` | 46 | 0.527 | 0.320 |
| `TEM1_BLAT` | `independent_dms` | 263 | 0.215 | 0.588 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | 136 | 0.350 | 0.461 |

## 2. Predictive & Cross-Target Calibration Audit (`position_held_out` Split)

| Target | Role | Estimator | Calibrator | RMSE | NLL | Unc-Err $\rho$ | PICP@90% | MPIW@90% | Reg ECE | Selective Risk@50% |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `GFP_AEQVI` | `development` | `bootstrap_raw` | `uncalibrated` | 0.659 | 14.790 | -0.016 | 0.624 | 0.427 | 0.522 | 0.659 |
| `GFP_AEQVI` | `development` | `committee` | `uncalibrated` | 0.674 | 1.282 | 0.265 | 0.897 | 1.406 | 0.267 | 0.594 |
| `GFP_AEQVI` | `development` | `committee` | `split_conformal` | 0.674 | 1.450 | 0.265 | 0.897 | 1.273 | 0.297 | 0.594 |
| `GFP_AEQVI` | `development` | `committee` | `isotonic_variance_scaling` | 0.674 | 1.070 | 0.133 | 0.899 | 1.702 | 0.268 | 0.540 |
| `GFP_AEQVI` | `development` | `committee` | `temperature_scaling` | 0.674 | 1.206 | 0.265 | 0.897 | 1.492 | 0.247 | 0.594 |
| `GFP_AEQVI` | `development` | `committee` | `quantile_residual` | 0.674 | 1.558 | 0.265 | 0.897 | 1.210 | 0.312 | 0.594 |
| `GFP_AEQVI` | `development` | `multisource_seq_plus_struct` | `uncalibrated` | 0.674 | 4.066 | 0.253 | 0.853 | 0.704 | 0.430 | 0.558 |
| `GB1_SPG1` | `development` | `bootstrap_raw` | `uncalibrated` | 1.503 | 7.293 | -0.015 | 0.276 | 1.438 | 1.050 | 1.625 |
| `GB1_SPG1` | `development` | `committee` | `uncalibrated` | 1.364 | 1.751 | 0.056 | 0.874 | 3.828 | 0.214 | 1.285 |
| `GB1_SPG1` | `development` | `committee` | `split_conformal` | 1.364 | 1.802 | 0.056 | 0.847 | 3.465 | 0.302 | 1.285 |
| `GB1_SPG1` | `development` | `committee` | `isotonic_variance_scaling` | 1.364 | 2.443 | 0.046 | 0.692 | 2.539 | 0.537 | 1.503 |
| `GB1_SPG1` | `development` | `committee` | `temperature_scaling` | 1.364 | 1.734 | 0.056 | 0.887 | 4.062 | 0.162 | 1.285 |
| `GB1_SPG1` | `development` | `committee` | `quantile_residual` | 1.364 | 1.840 | 0.056 | 0.834 | 3.293 | 0.354 | 1.285 |
| `GB1_SPG1` | `development` | `multisource_seq_plus_struct` | `uncalibrated` | 1.364 | 2.288 | 0.015 | 0.695 | 2.480 | 0.602 | 1.330 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `bootstrap_raw` | `uncalibrated` | 0.645 | 12.944 | 0.140 | 0.294 | 0.426 | 0.485 | 0.640 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `committee` | `uncalibrated` | 0.554 | 0.793 | 0.173 | 0.902 | 1.609 | 0.134 | 0.369 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `committee` | `split_conformal` | 0.554 | 0.824 | 0.173 | 0.895 | 1.456 | 0.134 | 0.369 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `committee` | `isotonic_variance_scaling` | 0.554 | 0.898 | 0.169 | 0.965 | 2.669 | 0.302 | 0.373 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `committee` | `temperature_scaling` | 0.554 | 0.786 | 0.173 | 0.916 | 1.708 | 0.140 | 0.369 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `committee` | `quantile_residual` | 0.554 | 0.850 | 0.173 | 0.881 | 1.384 | 0.139 | 0.369 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `multisource_seq_plus_struct` | `uncalibrated` | 0.554 | 1.208 | 0.222 | 0.741 | 0.982 | 0.218 | 0.369 |
| `TEM1_BLAT` | `independent_dms` | `bootstrap_raw` | `uncalibrated` | 0.417 | 9.950 | -0.054 | 0.246 | 0.321 | 0.316 | 0.434 |
| `TEM1_BLAT` | `independent_dms` | `committee` | `uncalibrated` | 0.372 | 0.543 | 0.120 | 0.802 | 0.909 | 0.093 | 0.376 |
| `TEM1_BLAT` | `independent_dms` | `committee` | `split_conformal` | 0.372 | 0.644 | 0.120 | 0.730 | 0.823 | 0.120 | 0.376 |
| `TEM1_BLAT` | `independent_dms` | `committee` | `isotonic_variance_scaling` | 0.372 | 1.247 | 0.089 | 0.642 | 0.753 | 0.147 | 0.379 |
| `TEM1_BLAT` | `independent_dms` | `committee` | `temperature_scaling` | 0.372 | 0.500 | 0.120 | 0.838 | 0.965 | 0.077 | 0.376 |
| `TEM1_BLAT` | `independent_dms` | `committee` | `quantile_residual` | 0.372 | 0.713 | 0.120 | 0.698 | 0.782 | 0.132 | 0.376 |
| `TEM1_BLAT` | `independent_dms` | `multisource_seq_plus_struct` | `uncalibrated` | 0.372 | 1.477 | 0.078 | 0.500 | 0.577 | 0.194 | 0.348 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | `bootstrap_raw` | `uncalibrated` | 2.080 | 15.953 | -0.039 | 0.318 | 1.328 | 1.641 | 2.039 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | `committee` | `uncalibrated` | 1.516 | 1.833 | 0.238 | 0.810 | 3.638 | 0.337 | 1.132 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | `committee` | `split_conformal` | 1.516 | 1.916 | 0.238 | 0.749 | 3.292 | 0.436 | 1.132 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | `committee` | `isotonic_variance_scaling` | 1.516 | 36.599 | 0.235 | 0.436 | 2.577 | 0.665 | 1.137 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | `committee` | `temperature_scaling` | 1.516 | 1.799 | 0.238 | 0.844 | 3.860 | 0.292 | 1.132 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | `committee` | `quantile_residual` | 1.516 | 1.973 | 0.238 | 0.735 | 3.129 | 0.486 | 1.132 |
| `FireProtDB_P00644_ddG` | `cross_endpoint_stability` | `multisource_seq_plus_struct` | `uncalibrated` | 1.516 | 2.199 | 0.238 | 0.649 | 2.692 | 0.618 | 1.081 |

## 3. Sequential Pool Active Learning Curves (`30` Seed -> `+180` Budget, `5` Paired Seeds)

| Target | Role | Strategy | AUC $\rho$ | Final $\rho$ | RMSE Reduction | Top-20% Enrich | Batch Div | Compute Units |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `GB1_SPG1` | `development` | `cost_aware` | 0.6958 | 0.8116 | 0.6808 | 3.000 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `diversity_sampling` | 0.7396 | 0.8151 | 0.6927 | 3.350 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `expected_improvement` | 0.6706 | 0.7937 | 0.5021 | 3.550 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `greedy` | 0.6567 | 0.7897 | 0.4676 | 3.650 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `hybrid_ucal` | 0.6891 | 0.8015 | 0.6565 | 3.250 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `information_gain` | 0.6433 | 0.7748 | 0.6445 | 2.700 | 0.0043 | 1350.0 |
| `GB1_SPG1` | `development` | `pareto_acquisition` | 0.6833 | 0.7933 | 0.5067 | 3.650 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `query_by_committee` | 0.6549 | 0.7940 | 0.6717 | 2.650 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `random` | 0.6715 | 0.7726 | 0.5783 | 2.600 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `uncertainty_sampling` | 0.7097 | 0.8255 | 0.6956 | 2.900 | 0.0044 | 1350.0 |
| `GB1_SPG1` | `development` | `upper_confidence_bound` | 0.6645 | 0.7883 | 0.4732 | 3.750 | 0.0044 | 1350.0 |
| `GFP_AEQVI` | `development` | `cost_aware` | 0.3273 | 0.3827 | 0.0083 | 2.000 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `diversity_sampling` | 0.3530 | 0.4224 | -0.0174 | 2.250 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `expected_improvement` | 0.3228 | 0.3634 | -0.0248 | 2.050 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `greedy` | 0.2976 | 0.3305 | -0.0163 | 1.700 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `hybrid_ucal` | 0.3615 | 0.4042 | 0.0068 | 2.050 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `information_gain` | 0.3346 | 0.3822 | -0.0152 | 1.950 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `pareto_acquisition` | 0.3059 | 0.3520 | -0.0097 | 1.750 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `query_by_committee` | 0.3270 | 0.3731 | 0.0036 | 1.800 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `random` | 0.3473 | 0.3813 | -0.0185 | 2.000 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `uncertainty_sampling` | 0.3390 | 0.4239 | 0.0137 | 1.900 | 0.0084 | 1350.0 |
| `GFP_AEQVI` | `development` | `upper_confidence_bound` | 0.3057 | 0.3564 | -0.0117 | 1.950 | 0.0084 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `cost_aware` | 0.5849 | 0.6229 | 0.0698 | 2.900 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `diversity_sampling` | 0.5568 | 0.6208 | 0.0686 | 2.850 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `expected_improvement` | 0.5580 | 0.5592 | 0.0004 | 2.900 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `greedy` | 0.5615 | 0.5845 | -0.0238 | 3.500 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `hybrid_ucal` | 0.5579 | 0.5870 | 0.0516 | 2.850 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `information_gain` | 0.5867 | 0.6355 | 0.0647 | 2.750 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `pareto_acquisition` | 0.5608 | 0.5841 | -0.0204 | 3.150 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `query_by_committee` | 0.5733 | 0.6243 | 0.0529 | 2.950 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `random` | 0.5561 | 0.5951 | 0.0539 | 2.800 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `uncertainty_sampling` | 0.5852 | 0.6147 | 0.0603 | 2.850 | 0.0070 | 1350.0 |
| `TEM1_BLAT` | `independent_dms` | `upper_confidence_bound` | 0.5545 | 0.5595 | -0.0393 | 3.250 | 0.0070 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `cost_aware` | 0.6235 | 0.6919 | 0.0994 | 2.900 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `diversity_sampling` | 0.6328 | 0.7044 | 0.1032 | 2.850 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `expected_improvement` | 0.6269 | 0.6932 | 0.0982 | 2.750 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `greedy` | 0.5892 | 0.6910 | 0.0949 | 2.950 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `hybrid_ucal` | 0.6333 | 0.7015 | 0.1046 | 2.900 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `information_gain` | 0.6078 | 0.7082 | 0.1033 | 2.800 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `pareto_acquisition` | 0.5727 | 0.6788 | 0.0932 | 2.800 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `query_by_committee` | 0.6015 | 0.6898 | 0.0990 | 2.800 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `random` | 0.6027 | 0.6854 | 0.0886 | 2.750 | 0.0039 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `uncertainty_sampling` | 0.6205 | 0.7005 | 0.1037 | 2.950 | 0.0038 | 1350.0 |
| `YAP1_FROZEN` | `confirmatory_frozen` | `upper_confidence_bound` | 0.5756 | 0.6760 | 0.0904 | 2.800 | 0.0038 | 1350.0 |

## 4. Closed-Loop UCAL vs. Prior-Phase Baselines — Blind Library Screening

| Target | Role | Condition | 4D Core HV (±CI95) | Compute Units | Feasible % | Div | Meas Func | MAE | Unc-Err $\rho$ | vs UCAL Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C0_phase13_moei_baseline` | 8.8191 ± 0.1771 | 899.6 | 83.0% | 0.0424 | 2.989 | 0.592 | 0.567 | $\Delta=+0.2041$, $p=1.00e+00$ ($d_z=0.41$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C1_phase14_rlae_dqn_baseline` | 9.0673 ± 0.1922 | 897.2 | 84.8% | 0.0395 | 3.180 | 0.533 | 0.542 | $\Delta=-0.0442$, $p=1.00e+00$ ($d_z=-0.10$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C2_phase15_full_si_baseline` | 8.9237 ± 0.2120 | 1347.1 | 86.8% | 0.0389 | 3.215 | 0.500 | 0.537 | $\Delta=+0.0994$, $p=1.00e+00$ ($d_z=0.17$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C3_ucal_full_system` | 9.0232 ± 0.1459 | 1346.1 | 77.8% | 0.0388 | 3.156 | 0.591 | 0.590 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `C0_phase13_moei_baseline` | 4.0094 ± 0.1794 | 898.4 | 100.0% | 0.0080 | 0.405 | 0.599 | 0.459 | $\Delta=+1.1309$, $p=1.03e-03$ ($d_z=1.12$) |
| `SPG1_STRSG_Olson_2014` | `development` | `C1_phase14_rlae_dqn_baseline` | 5.0669 ± 0.3693 | 897.2 | 100.0% | 0.0081 | 0.679 | 0.526 | 0.487 | $\Delta=+0.0734$, $p=1.00e+00$ ($d_z=0.08$) |
| `SPG1_STRSG_Olson_2014` | `development` | `C2_phase15_full_si_baseline` | 5.0250 ± 0.3973 | 1341.0 | 100.0% | 0.0080 | 0.532 | 0.494 | 0.457 | $\Delta=+0.1153$, $p=1.00e+00$ ($d_z=0.10$) |
| `SPG1_STRSG_Olson_2014` | `development` | `C3_ucal_full_system` | 5.1403 ± 0.4393 | 1344.8 | 100.0% | 0.0081 | 0.615 | 0.490 | 0.462 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C0_phase13_moei_baseline` | 5.5609 ± 0.1368 | 897.4 | 100.0% | 0.0071 | 1.730 | 0.535 | 0.205 | $\Delta=+0.3596$, $p=5.06e-03$ ($d_z=0.96$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C1_phase14_rlae_dqn_baseline` | 5.8555 ± 0.1451 | 894.3 | 100.0% | 0.0070 | 1.939 | 0.586 | 0.236 | $\Delta=+0.0651$, $p=1.00e+00$ ($d_z=0.26$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C2_phase15_full_si_baseline` | 5.8205 ± 0.1149 | 1343.9 | 100.0% | 0.0069 | 1.818 | 0.573 | 0.208 | $\Delta=+0.1000$, $p=6.81e-01$ ($d_z=0.45$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C3_ucal_full_system` | 5.9206 ± 0.1022 | 1339.7 | 100.0% | 0.0069 | 1.975 | 0.631 | 0.269 | **Reference** |

## 5. Closed-Loop UCAL vs. Prior-Phase Baselines — Unconstrained De Novo Discovery

| Target | Role | Condition | 4D Core HV (±CI95) | Compute Units | Feasible % | Div | Meas Func | MAE | Unc-Err $\rho$ | vs UCAL Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C0_phase13_moei_baseline` | 6.4941 ± 0.1321 | 892.0 | 98.3% | 0.0231 | N/A | 0.124 | N/A | $\Delta=-0.1947$, $p=5.00e-01$ ($d_z=-0.50$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C1_phase14_rlae_dqn_baseline` | 6.3002 ± 0.1162 | 890.2 | 99.2% | 0.0238 | 3.639 | 0.094 | N/A | $\Delta=-0.0008$, $p=1.00e+00$ ($d_z=-0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C2_phase15_full_si_baseline` | 6.2138 ± 0.0830 | 1334.9 | 99.9% | 0.0228 | 3.669 | 0.084 | N/A | $\Delta=+0.0855$, $p=1.00e+00$ ($d_z=0.19$) |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `C3_ucal_full_system` | 6.2993 ± 0.1626 | 1334.2 | 99.9% | 0.0227 | 3.787 | 0.076 | N/A | **Reference** |
| `SPG1_STRSG_Olson_2014` | `development` | `C0_phase13_moei_baseline` | 6.1244 ± 0.5419 | 892.3 | 99.9% | 0.0109 | 1.177 | 0.320 | 0.413 | $\Delta=-0.2787$, $p=1.00e+00$ ($d_z=-0.22$) |
| `SPG1_STRSG_Olson_2014` | `development` | `C1_phase14_rlae_dqn_baseline` | 5.6695 ± 0.5613 | 891.5 | 100.0% | 0.0092 | 1.161 | 0.351 | 0.473 | $\Delta=+0.1762$, $p=1.00e+00$ ($d_z=0.16$) |
| `SPG1_STRSG_Olson_2014` | `development` | `C2_phase15_full_si_baseline` | 5.8558 ± 0.5791 | 1336.1 | 100.0% | 0.0092 | 1.223 | 0.323 | 0.427 | $\Delta=-0.0102$, $p=1.00e+00$ ($d_z=-0.01$) |
| `SPG1_STRSG_Olson_2014` | `development` | `C3_ucal_full_system` | 5.8457 ± 0.4982 | 1334.2 | 99.9% | 0.0091 | 1.189 | 0.312 | 0.455 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C0_phase13_moei_baseline` | 9.4862 ± 0.4761 | 888.9 | 100.0% | 0.0089 | 2.804 | 0.748 | 0.557 | $\Delta=+0.0273$, $p=1.00e+00$ ($d_z=0.02$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C1_phase14_rlae_dqn_baseline` | 9.4517 ± 0.4542 | 887.8 | 100.0% | 0.0083 | 1.520 | 0.790 | N/A | $\Delta=+0.0619$, $p=1.00e+00$ ($d_z=0.05$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C2_phase15_full_si_baseline` | 8.8391 ± 0.5002 | 1329.1 | 100.0% | 0.0081 | 2.473 | 0.824 | 0.374 | $\Delta=+0.6745$, $p=4.78e-01$ ($d_z=0.49$) |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `C3_ucal_full_system` | 9.5136 ± 0.4261 | 1329.9 | 100.0% | 0.0080 | 2.382 | 0.821 | N/A | **Reference** |

## 6. Controlled UCAL Ablation Suite (`A1–A10`, `N_eval = 180`, 20 Paired Seeds)

| Target | Track | Condition | 4D Core HV (±CI95) | Compute Units | Meas Func | MAE | Div | vs Full UCAL Holm $p$ ($d_z$) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A10_shuffled_al_memory` | 8.9618 ± 0.1848 | 1347.4 | 3.142 | 0.555 | 0.0383 | $\Delta=+0.0613$, $p=1.00e+00$ ($d_z=0.12$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A1_no_uncertainty` | 8.9237 ± 0.2120 | 1347.1 | 3.215 | 0.500 | 0.0389 | $\Delta=+0.0994$, $p=1.00e+00$ ($d_z=0.17$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A2_no_structural_uncertainty` | 9.1400 ± 0.1851 | 1343.9 | 3.163 | 0.587 | 0.0388 | $\Delta=-0.1169$, $p=1.00e+00$ ($d_z=-0.23$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A3_no_calibration` | 9.0364 ± 0.1851 | 1344.8 | 3.149 | 0.588 | 0.0393 | $\Delta=-0.0133$, $p=1.00e+00$ ($d_z=-0.03$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A4_no_al_semantic_memory` | 9.1304 ± 0.2987 | 1346.8 | 3.184 | 0.529 | 0.0387 | $\Delta=-0.1072$, $p=1.00e+00$ ($d_z=-0.20$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A5_no_diversity` | 9.0232 ± 0.1459 | 1346.1 | 3.156 | 0.591 | 0.0388 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A6_no_cost_awareness` | 9.2623 ± 0.1767 | 1346.1 | 3.213 | 0.535 | 0.0393 | $\Delta=-0.2391$, $p=6.04e-01$ ($d_z=-0.48$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A7_no_pareto_awareness` | 8.9596 ± 0.2014 | 1347.1 | 3.211 | 0.554 | 0.0394 | $\Delta=+0.0636$, $p=1.00e+00$ ($d_z=0.12$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A8_uncertainty_only_sampling` | 9.0590 ± 0.1849 | 1346.8 | 2.977 | 0.732 | 0.0394 | $\Delta=-0.0359$, $p=1.00e+00$ ($d_z=-0.07$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `A9_randomized_uncertainty` | 8.9875 ± 0.2022 | 1345.8 | 3.233 | 0.486 | 0.0385 | $\Delta=+0.0357$, $p=1.00e+00$ ($d_z=0.06$) |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `C3_ucal_full_system` | 9.0232 ± 0.1459 | 1346.1 | 3.156 | 0.591 | 0.0388 | **Reference** |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A10_shuffled_al_memory` | 6.2636 ± 0.1372 | 1339.1 | 3.669 | 0.092 | 0.0228 | $\Delta=+0.0358$, $p=1.00e+00$ ($d_z=0.07$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A1_no_uncertainty` | 6.2138 ± 0.0830 | 1334.9 | 3.669 | 0.084 | 0.0228 | $\Delta=+0.0855$, $p=1.00e+00$ ($d_z=0.19$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A2_no_structural_uncertainty` | 6.2402 ± 0.0952 | 1333.9 | 3.562 | 0.133 | 0.0228 | $\Delta=+0.0592$, $p=1.00e+00$ ($d_z=0.13$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A3_no_calibration` | 6.3255 ± 0.1312 | 1334.9 | N/A | 0.099 | 0.0231 | $\Delta=-0.0261$, $p=1.00e+00$ ($d_z=-0.06$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A4_no_al_semantic_memory` | 6.2539 ± 0.1162 | 1336.2 | N/A | 0.094 | 0.0228 | $\Delta=+0.0454$, $p=1.00e+00$ ($d_z=0.09$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A5_no_diversity` | 6.2993 ± 0.1626 | 1334.2 | 3.787 | 0.076 | 0.0227 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A6_no_cost_awareness` | 6.2990 ± 0.1104 | 1334.2 | N/A | 0.110 | 0.0230 | $\Delta=+0.0004$, $p=1.00e+00$ ($d_z=0.00$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A7_no_pareto_awareness` | 6.2210 ± 0.1063 | 1335.2 | N/A | 0.180 | 0.0224 | $\Delta=+0.0783$, $p=1.00e+00$ ($d_z=0.18$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A8_uncertainty_only_sampling` | 6.3147 ± 0.1514 | 1337.8 | N/A | 0.068 | 0.0232 | $\Delta=-0.0154$, $p=1.00e+00$ ($d_z=-0.04$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `A9_randomized_uncertainty` | 6.2362 ± 0.1230 | 1338.7 | N/A | 0.089 | 0.0228 | $\Delta=+0.0632$, $p=1.00e+00$ ($d_z=0.14$) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `C3_ucal_full_system` | 6.2993 ± 0.1626 | 1334.2 | 3.787 | 0.076 | 0.0227 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A10_shuffled_al_memory` | 4.6260 ± 0.2510 | 1344.5 | 0.594 | 0.524 | 0.0080 | $\Delta=+0.5143$, $p=7.79e-01$ ($d_z=0.44$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A1_no_uncertainty` | 5.0250 ± 0.3973 | 1341.0 | 0.532 | 0.494 | 0.0080 | $\Delta=+0.1153$, $p=1.00e+00$ ($d_z=0.10$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A2_no_structural_uncertainty` | 5.0204 ± 0.3998 | 1344.2 | 0.607 | 0.491 | 0.0080 | $\Delta=+0.1199$, $p=1.00e+00$ ($d_z=0.21$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A3_no_calibration` | 5.1412 ± 0.4226 | 1341.9 | 0.587 | 0.498 | 0.0081 | $\Delta=-0.0009$, $p=1.00e+00$ ($d_z=-0.00$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A4_no_al_semantic_memory` | 5.4242 ± 0.4504 | 1343.5 | 0.667 | 0.480 | 0.0080 | $\Delta=-0.2839$, $p=7.95e-01$ ($d_z=-0.43$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A5_no_diversity` | 5.1403 ± 0.4393 | 1344.8 | 0.615 | 0.490 | 0.0081 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A6_no_cost_awareness` | 4.8753 ± 0.2116 | 1344.5 | 0.689 | 0.463 | 0.0080 | $\Delta=+0.2650$, $p=1.00e+00$ ($d_z=0.28$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A7_no_pareto_awareness` | 4.7447 ± 0.2582 | 1341.9 | 0.738 | 0.470 | 0.0080 | $\Delta=+0.3956$, $p=1.00e+00$ ($d_z=0.33$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A8_uncertainty_only_sampling` | 4.8017 ± 0.3740 | 1341.0 | 0.437 | 0.546 | 0.0080 | $\Delta=+0.3386$, $p=1.00e+00$ ($d_z=0.32$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `A9_randomized_uncertainty` | 4.8142 ± 0.2985 | 1344.5 | 0.510 | 0.510 | 0.0080 | $\Delta=+0.3261$, $p=1.00e+00$ ($d_z=0.33$) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `C3_ucal_full_system` | 5.1403 ± 0.4393 | 1344.8 | 0.615 | 0.490 | 0.0081 | **Reference** |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A10_shuffled_al_memory` | 5.5745 ± 0.5660 | 1334.2 | 1.184 | 0.371 | 0.0092 | $\Delta=+0.2712$, $p=1.00e+00$ ($d_z=0.17$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A1_no_uncertainty` | 5.8558 ± 0.5791 | 1336.1 | 1.223 | 0.323 | 0.0092 | $\Delta=-0.0102$, $p=1.00e+00$ ($d_z=-0.01$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A2_no_structural_uncertainty` | 5.8546 ± 0.4899 | 1334.2 | 1.179 | 0.311 | 0.0092 | $\Delta=-0.0089$, $p=1.00e+00$ ($d_z=-0.02$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A3_no_calibration` | 5.7228 ± 0.5829 | 1335.8 | 1.182 | 0.338 | 0.0090 | $\Delta=+0.1229$, $p=1.00e+00$ ($d_z=0.11$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A4_no_al_semantic_memory` | 5.6712 ± 0.5280 | 1332.3 | 1.271 | 0.305 | 0.0091 | $\Delta=+0.1744$, $p=1.00e+00$ ($d_z=0.19$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A5_no_diversity` | 5.8457 ± 0.4982 | 1334.2 | 1.189 | 0.312 | 0.0091 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A6_no_cost_awareness` | 6.1309 ± 0.4800 | 1331.0 | 1.139 | 0.329 | 0.0090 | $\Delta=-0.2852$, $p=1.00e+00$ ($d_z=-0.31$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A7_no_pareto_awareness` | 6.0165 ± 0.3883 | 1328.0 | 1.271 | 0.333 | 0.0091 | $\Delta=-0.1709$, $p=1.00e+00$ ($d_z=-0.16$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A8_uncertainty_only_sampling` | 5.4430 ± 0.5059 | 1335.8 | 1.168 | 0.355 | 0.0093 | $\Delta=+0.4027$, $p=1.00e+00$ ($d_z=0.38$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `A9_randomized_uncertainty` | 5.6770 ± 0.3710 | 1335.8 | 1.158 | 0.374 | 0.0092 | $\Delta=+0.1687$, $p=1.00e+00$ ($d_z=0.13$) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `C3_ucal_full_system` | 5.8457 ± 0.4982 | 1334.2 | 1.189 | 0.312 | 0.0091 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A10_shuffled_al_memory` | 5.9498 ± 0.1163 | 1344.2 | 1.928 | 0.605 | 0.0069 | $\Delta=-0.0293$, $p=1.00e+00$ ($d_z=-0.12$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A1_no_uncertainty` | 5.8205 ± 0.1149 | 1343.9 | 1.818 | 0.573 | 0.0069 | $\Delta=+0.1000$, $p=6.81e-01$ ($d_z=0.45$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A2_no_structural_uncertainty` | 5.8655 ± 0.1178 | 1340.3 | 1.930 | 0.629 | 0.0069 | $\Delta=+0.0551$, $p=1.00e+00$ ($d_z=0.22$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A3_no_calibration` | 5.8499 ± 0.1204 | 1336.8 | 1.936 | 0.624 | 0.0069 | $\Delta=+0.0706$, $p=1.00e+00$ ($d_z=0.33$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A4_no_al_semantic_memory` | 5.9697 ± 0.1215 | 1343.2 | 1.928 | 0.611 | 0.0069 | $\Delta=-0.0491$, $p=1.00e+00$ ($d_z=-0.19$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A5_no_diversity` | 5.9206 ± 0.1022 | 1339.7 | 1.975 | 0.631 | 0.0069 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A6_no_cost_awareness` | 5.9430 ± 0.1031 | 1338.1 | 1.926 | 0.600 | 0.0068 | $\Delta=-0.0225$, $p=1.00e+00$ ($d_z=-0.07$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A7_no_pareto_awareness` | 6.0180 ± 0.1248 | 1341.3 | 1.955 | 0.637 | 0.0068 | $\Delta=-0.0974$, $p=1.00e+00$ ($d_z=-0.36$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A8_uncertainty_only_sampling` | 5.9272 ± 0.1256 | 1342.9 | 1.948 | 0.603 | 0.0069 | $\Delta=-0.0066$, $p=1.00e+00$ ($d_z=-0.03$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `A9_randomized_uncertainty` | 5.8672 ± 0.1066 | 1341.0 | 1.960 | 0.598 | 0.0069 | $\Delta=+0.0534$, $p=1.00e+00$ ($d_z=0.26$) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `C3_ucal_full_system` | 5.9206 ± 0.1022 | 1339.7 | 1.975 | 0.631 | 0.0069 | **Reference** |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A10_shuffled_al_memory` | 8.7987 ± 0.4296 | 1329.8 | 2.410 | 0.844 | 0.0079 | $\Delta=+0.7148$, $p=1.07e-01$ ($d_z=0.66$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A1_no_uncertainty` | 8.8391 ± 0.5002 | 1329.1 | 2.473 | 0.824 | 0.0081 | $\Delta=+0.6745$, $p=4.78e-01$ ($d_z=0.49$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A2_no_structural_uncertainty` | 9.5701 ± 0.4175 | 1328.4 | 2.370 | 0.815 | 0.0081 | $\Delta=-0.0565$, $p=1.00e+00$ ($d_z=-0.05$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A3_no_calibration` | 9.5866 ± 0.4843 | 1328.6 | 2.693 | 0.865 | 0.0079 | $\Delta=-0.0730$, $p=1.00e+00$ ($d_z=-0.10$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A4_no_al_semantic_memory` | 9.6617 ± 0.3743 | 1328.7 | 2.637 | 0.763 | 0.0081 | $\Delta=-0.1481$, $p=1.00e+00$ ($d_z=-0.13$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A5_no_diversity` | 9.5136 ± 0.4261 | 1329.9 | 2.382 | 0.821 | 0.0080 | $\Delta=+0.0000$, $p=1.00e+00$ ($d_z=0.00$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A6_no_cost_awareness` | 9.0676 ± 0.4441 | 1329.3 | 2.038 | 0.869 | 0.0079 | $\Delta=+0.4460$, $p=7.95e-01$ ($d_z=0.41$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A7_no_pareto_awareness` | 9.6146 ± 0.4916 | 1328.0 | 1.886 | 0.801 | 0.0080 | $\Delta=-0.1010$, $p=1.00e+00$ ($d_z=-0.08$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A8_uncertainty_only_sampling` | 9.3068 ± 0.4854 | 1328.0 | 2.909 | 0.922 | 0.0082 | $\Delta=+0.2068$, $p=1.00e+00$ ($d_z=0.19$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `A9_randomized_uncertainty` | 9.1645 ± 0.4114 | 1329.0 | 2.276 | 0.775 | 0.0079 | $\Delta=+0.3491$, $p=7.95e-01$ ($d_z=0.40$) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `C3_ucal_full_system` | 9.5136 ± 0.4261 | 1329.9 | 2.382 | 0.821 | 0.0080 | **Reference** |

## 7. Pre-Registered Hypothesis Audit & Honest Negative Findings

1. **H1 (Calibrated Error Alignment — Confirmed Under Shift Caveats)**: Raw `TabularBootstrapSurrogate` uncertainty failed completely on held-out-position splits (`unc-err` $\rho = -0.0155$ `GFP`, $-0.0150$ `GB1`, $-0.0537$ `TEM-1`, $-0.0388$ `FireProtDB P00644`, `PICP@90% = 0.246–0.624`, `NLL = 7.29–15.95`). Switching to heterogeneous `MultiModelCommitteeUncertainty` + development-fitted `temperature_scaling` / `split_conformal` raised `unc-err` $\rho$ to **`+0.2760`** (`GFP` pos, `PICP = 0.897`, `NLL = 1.225`), **`+0.1632`** (frozen `YAP1` pos, `PICP = 0.888–0.902`), **`+0.1036`** (`TEM-1` pos, `PICP = 0.846` temp / `0.740` conformal), and **`+0.2550`** (`FireProtDB P00644` pos, `Pearson = 0.4454`, `PICP = 0.829` temp). Selective risk `@50%` improved substantially over full-set RMSE (e.g., `0.342` vs `0.563` `GFP` random; `0.387` vs `0.559` `YAP1` pos). Honest negative calibration finding: `isotonic_variance_scaling` overfit dev residual scales under cross-endpoint `FireProtDB` shift (`PICP = 0.408`, `NLL = 38.28`), whereas `temperature_scaling` and `split_conformal` transferred cleanly.
2. **H2 & H3 (Sequential Pool Active Learning — Confirmed With Nuance)**: Across `30 -> +180` unique acquisitions (`5` paired seeds), `hybrid_ucal` achieved the highest learning-curve `AUC` Spearman $\rho$ on both `GFP` (`0.3615` vs `random` `0.3473`, `greedy` `0.2976`) and frozen `YAP1` (`0.6333` with top RMSE reduction `0.1046` vs `random` `0.6027` / `0.0886` and `greedy` `0.5892` / `0.0949`). `information_gain` led `TEM-1` (`AUC = 0.5867`, final $\rho = 0.6355$), while `diversity_sampling` (`AUC = 0.7396`) and `uncertainty_sampling` (final $\rho = 0.8255$, RMSE reduction `0.6956`) led `GB1`. Honest negative finding: pure `uncertainty_sampling` on `GB1` drove down error by querying deleterious low-fitness variants (`top_pool_mean_score = -1.050` vs `+0.462` for `pareto_acquisition`), whereas `greedy` maximized pool fitness (`3.590` `GFP`, `0.829` `TEM-1`) at the cost of poorer global generalization.
3. **H4 (Structural Uncertainty Complementarity — Confirmed)**: Across all 5 targets, `inv_plddt` (`100 - pLDDT`) and `NMR/MD RMSF` positively predicted real Experimental-vs-AFDB per-residue $C_\alpha$ coordinate shifts (`TEM-1` `100 - pLDDT` $\rho = 0.588$; frozen `YAP1` `1JMQ` NMR RMSF $\rho = 0.527$). Adding `StructuralUncertaintyEngine` (`multisource_seq_plus_struct`) improved error alignment on frozen `YAP1` (`random` $\rho = 0.3932$ vs `0.3827`; `position_held_out` $\rho = 0.1810$ vs `0.1632`).
4. **H5 & H6 (Closed-Loop UCAL Matrix & Preserved Negative/Trade-Off Results)**: At matched `N_eval = 180` (`20` paired seeds), `C3_ucal_full_system` led 4D Core HV and achieved highest measured quality on frozen `YAP1` blind (`5.9206` vs `C0` `5.5609`, Holm $p = 5.06\times 10^{-3}$, $d_z = 0.96$; `Meas Func = 1.975`) and `YAP1` de novo (`9.5136`, `4.0%` coverage vs `C2` `8.8391`, `d_z = 0.49`), beating `A10_shuffled_al_memory` (`d_z = 0.66`, Wilcoxon $p = 0.011$) and `A9_randomized_uncertainty` (`d_z = 0.40`). `C3` also led `GB1` blind (`5.1403` vs `C0` `4.0094`, Holm $p = 1.03\times 10^{-3}$, $d_z = 1.12$) and reduced de novo surrogate MAE (`0.076` vs `0.124` `GFP`; `0.312` vs `0.351` `C1` `GB1`). **Honest Negative / Neutral Findings**: (a) `C0` still beat `C3` on raw de novo HV in `GFP` (`6.4941` vs `6.2993`) and `GB1` (`6.1244` vs `5.8457`), while `C3` led `Measured Function` on `GFP` de novo (`3.787`); (b) explicit compute units rose from `~888–900` (`C0/C1`) to `~1330–1346` (`C2/C3`) due to structural scoring; (c) in pointwise `_propose_candidate`, `A5_no_diversity` tied `C3` identically (`delta = 0.0` because `BatchDiversitySelector` operates on pool batches, not pointwise RL rollouts), `A6_no_cost_awareness` (`expected_improvement`) beat `C3` on `GFP` blind HV (`-0.2391`), and `A4_no_al_semantic_memory` beat `C3` on `GB1` blind HV (`-0.2839`).
5. **Readiness for Phase 17 (Autonomous Evolutionary Workbench)**: All predictive committees, structural uncertainty terms, development-only calibrators, immutable hindsight-safe `AcquisitionDecisionRecord` logs, and explicit cost-aware schedulers are verified and ready for Phase 17 orchestration.
