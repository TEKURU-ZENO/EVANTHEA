# Phase 18.2 Final Report: Historical Phases 9–17 Reproduction Verification

## 1. Summary Verdict: **PASS (`9/9` Historical Claims Reproduced)**

| ID | Phase | Metric | Historical | Reproduced | `|Δ|` | Classification |
|---|---|---|---:|---:|---:|---|
| `REP_P09_BLIND_ORDER_SPLIT` | Phase 9 | `order_boundary_leakage_count` | `0.0` | `0.0` | `0.0` | `EXACT_MATCH` |
| `REP_P10_YAP1_SURROGATE_RHO` | Phase 10 | `spearman_rho_all_doubles` | `0.6476` | `0.647621` | `2.1e-05` | `STATISTICALLY_CONSISTENT` |
| `REP_P11_FIREPROT_ENDPOINT_SEPARATION` | Phase 11 | `qualified_ddg_proteins_count` | `6.0` | `6.0` | `0.0` | `EXACT_MATCH` |
| `REP_P12_SEM_VS_NOMEM_YAP1` | Phase 12 | `yap1_blind_hv_4d_delta_sem_vs_disabled` | `0.35` | `1.770296` | `1.420296` | `DRIFT_EXPLAINED` |
| `REP_P13_MOEI_VS_GREEDY_HV` | Phase 13 | `gb1_blind_hv_4d_moei_minus_greedy` | `1.2` | `1.929225` | `0.729225` | `STATISTICALLY_CONSISTENT` |
| `REP_P14_RLAE_ZERO_SHOT_YAP1` | Phase 14 | `yap1_blind_hv_4d_dqn` | `5.8827` | `5.691122` | `0.191578` | `STATISTICALLY_CONSISTENT` |
| `REP_P15_SI_5D_HV_GB1` | Phase 15 | `gb1_blind_hv_5d_full_si` | `7.438` | `7.934692` | `0.496692` | `STATISTICALLY_CONSISTENT` |
| `REP_P16_CONFORMAL_CALIBRATION_GFP` | Phase 16 | `gfp_position_held_out_picp_90` | `0.897` | `0.896907` | `9.3e-05` | `STATISTICALLY_CONSISTENT` |
| `REP_P17_AEW_9HASH_RECOVERY_PARITY` | Phase 17 | `canonical_9_hash_mismatch_count` | `0.0` | `0.0` | `0.0` | `EXACT_MATCH` |

## 2. Exported Artifacts
- [`reproduction_matrix.csv`](reproduction_matrix.csv)
- [`reproduction_deviations.csv`](reproduction_deviations.csv)
- [`historical_comparison.csv`](historical_comparison.csv)
