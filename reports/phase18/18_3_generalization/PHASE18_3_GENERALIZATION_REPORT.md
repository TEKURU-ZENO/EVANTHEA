# Phase 18.3 Final Report: Cross-Target, Endpoint-Shift & Strict Zero-Label Family-Holdout Generalization

## 1. Predictive Generalization: Supervised Adaptation (Tracks A/B) vs Strict Zero-Label Family Holdout (Track C)

| Target | Role | Endpoint | Held-Out `N` | Track A/B Supervised `ρ` | Track C Zero-Label `ρ` | Zero-Label Gap | 3D Structure |
|---|---|---|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `dms_fluorescence` | 1500 | `0.7389` | `0.2212` | `-0.5177` | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `dms_binding` | 1500 | `0.8257` | `0.3224` | `-0.5033` | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `dms_binding` | 1500 | `0.6519` | `0.4224` | `-0.2295` | `True` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `dms_catalytic_fitness` | 963 | `0.5580` | `0.6339` | `+0.0759` | `True` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `final_validation` | `dms_transcription_factor` | 1482 | `0.1377` | `0.3477` | `+0.2101` | `False` |
| `FireProtDB_ddG_v2__P00648` | `final_validation` | `thermodynamic_ddg_negated` | 28 | `0.4127` | `0.2863` | `-0.1264` | `True` |
| `FireProtDB_ddG_v2__P01053` | `final_validation` | `thermodynamic_ddg_negated` | 16 | `0.8382` | `0.7529` | `-0.0853` | `False` |

## 2. Closed-Loop 20-Seed Search Across Tracks A, B, C & Static Baseline (`blind_library_screening`)

| Target | Regime | Budget | 4D HV (`Mean ± CI95`) | Full HV | Post-Hoc Assay Mean | `ΔHV (Track B - Regime)` | Holm `p` |
|---|---|---:|---|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `TRACK_A_TARGET_ADAPTED` | 180 | `8.6923 ± 0.1589` | `12.8924` | `2.9535` | `+0.4424` | `1.3300e-04` |
| `GFP_AEQVI_Sarkisyan_2016` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `9.1347 ± 0.1401` | `13.5357` | `3.133` | `+0.0000` | `1.0000e+00` |
| `GFP_AEQVI_Sarkisyan_2016` | `TRACK_C_STRICT_ZERO_LABEL_HOLDOUT` | 180 | `15.9995 ± 0.4352` | `23.7345` | `2.8239` | `-6.8648` | `0.0000e+00` |
| `GFP_AEQVI_Sarkisyan_2016` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `7.2258 ± 0.1301` | `7.2251` | `2.9539` | `+1.9088` | `0.0000e+00` |
| `SPG1_STRSG_Olson_2014` | `TRACK_A_TARGET_ADAPTED` | 180 | `4.4112 ± 0.2246` | `6.6041` | `0.3209` | `+0.4720` | `1.5550e-03` |
| `SPG1_STRSG_Olson_2014` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `4.8832 ± 0.1279` | `7.3222` | `0.6435` | `+0.0000` | `1.0000e+00` |
| `SPG1_STRSG_Olson_2014` | `TRACK_C_STRICT_ZERO_LABEL_HOLDOUT` | 180 | `6.0449 ± 0.6697` | `9.0568` | `-0.5319` | `-1.1617` | `4.1140e-03` |
| `SPG1_STRSG_Olson_2014` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `2.7603 ± 0.1790` | `2.7614` | `0.447` | `+2.1229` | `0.0000e+00` |
| `YAP1_HUMAN_Araya_2012` | `TRACK_A_TARGET_ADAPTED` | 180 | `5.5018 ± 0.1222` | `7.7872` | `1.6196` | `+0.4477` | `1.0000e-06` |
| `YAP1_HUMAN_Araya_2012` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `5.9494 ± 0.1160` | `8.4320` | `1.9902` | `+0.0000` | `1.0000e+00` |
| `YAP1_HUMAN_Araya_2012` | `TRACK_C_STRICT_ZERO_LABEL_HOLDOUT` | 180 | `9.9186 ± 0.3118` | `14.2250` | `1.1236` | `-3.9692` | `0.0000e+00` |
| `YAP1_HUMAN_Araya_2012` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `3.9136 ± 0.1556` | `3.9137` | `1.7589` | `+2.0359` | `0.0000e+00` |
| `BLAT_ECOLX_Firnberg_2014` | `TRACK_A_TARGET_ADAPTED` | 180 | `2.6513 ± 0.0719` | `3.9600` | `0.8117` | `+0.0647` | `8.2959e-02` |
| `BLAT_ECOLX_Firnberg_2014` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `2.7160 ± 0.0556` | `4.0528` | `0.8444` | `+0.0000` | `1.0000e+00` |
| `BLAT_ECOLX_Firnberg_2014` | `TRACK_C_STRICT_ZERO_LABEL_HOLDOUT` | 180 | `6.2948 ± 0.3821` | `9.3328` | `0.8353` | `-3.5788` | `0.0000e+00` |
| `BLAT_ECOLX_Firnberg_2014` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `1.6451 ± 0.0379` | `1.6446` | `0.7547` | `+1.0709` | `0.0000e+00` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `TRACK_A_TARGET_ADAPTED` | 180 | `3.0220 ± 0.0973` | `3.0212` | `0.0973` | `+0.0128` | `1.0000e+00` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `3.0349 ± 0.0891` | `3.0349` | `0.2005` | `+0.0000` | `1.0000e+00` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `TRACK_C_STRICT_ZERO_LABEL_HOLDOUT` | 180 | `5.8647 ± 0.5951` | `5.8647` | `0.2508` | `-2.8299` | `0.0000e+00` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `1.8380 ± 0.0545` | `1.8385` | `0.0785` | `+1.1969` | `0.0000e+00` |
| `FireProtDB_ddG_v2__P00648` | `TRACK_A_TARGET_ADAPTED` | 28 | `3.3339 ± 0.0059` | `4.9805` | `-1.6308` | `+0.0046` | `1.3308e-01` |
| `FireProtDB_ddG_v2__P00648` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 28 | `3.3386 ± 0.0051` | `4.9873` | `-1.6253` | `+0.0000` | `1.0000e+00` |
| `FireProtDB_ddG_v2__P00648` | `TRACK_C_STRICT_ZERO_LABEL_HOLDOUT` | 28 | `3.4374 ± 0.0946` | `5.1075` | `-1.8163` | `-0.0988` | `1.3308e-01` |
| `FireProtDB_ddG_v2__P00648` | `BASELINE_ISOLATED_STATIC_SEQ` | 28 | `2.0025 ± 0.0082` | `2.0023` | `-1.5847` | `+1.3361` | `0.0000e+00` |
| `FireProtDB_ddG_v2__P01053` | `TRACK_A_TARGET_ADAPTED` | 16 | `3.1093 ± 0.0537` | `3.1098` | `-0.6166` | `+0.0564` | `8.1662e-02` |
| `FireProtDB_ddG_v2__P01053` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 16 | `3.1658 ± 0.0048` | `3.1661` | `-0.5995` | `+0.0000` | `1.0000e+00` |
| `FireProtDB_ddG_v2__P01053` | `TRACK_C_STRICT_ZERO_LABEL_HOLDOUT` | 16 | `2.3938 ± 0.1739` | `2.3936` | `-0.5766` | `+0.7720` | `0.0000e+00` |
| `FireProtDB_ddG_v2__P01053` | `BASELINE_ISOLATED_STATIC_SEQ` | 16 | `1.8778 ± 0.0267` | `1.8781` | `-0.165` | `+1.2880` | `0.0000e+00` |

## 3. Uncertainty Calibration Under Family & Endpoint Shift

| Target | Endpoint | Uncalibrated PICP@90 | Dev-Conformal Transfer PICP@90 | Coverage Error (`PICP - 0.90`) | Transfer MPIW@90 | Unc-Err `ρ` |
|---|---|---:|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `dms_fluorescence` | `0.6760` | `0.6480` | `-0.2520` | `1.7657` | `0.6501` |
| `SPG1_STRSG_Olson_2014` | `dms_binding` | `0.8667` | `0.8367` | `-0.0633` | `3.4841` | `0.4602` |
| `YAP1_HUMAN_Araya_2012` | `dms_binding` | `0.8453` | `0.8080` | `-0.0920` | `1.5506` | `0.2958` |
| `BLAT_ECOLX_Firnberg_2014` | `dms_catalytic_fitness` | `0.7497` | `0.6916` | `-0.2084` | `0.8306` | `0.2889` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `dms_transcription_factor` | `0.7868` | `0.7389` | `-0.1611` | `2.2076` | `0.1298` |
| `FireProtDB_ddG_v2__P00648` | `thermodynamic_ddg_negated` | `0.7857` | `0.7500` | `-0.1500` | `3.1359` | `0.2704` |
| `FireProtDB_ddG_v2__P01053` | `thermodynamic_ddg_negated` | `0.6250` | `0.6250` | `-0.2750` | `2.2150` | `0.7206` |
