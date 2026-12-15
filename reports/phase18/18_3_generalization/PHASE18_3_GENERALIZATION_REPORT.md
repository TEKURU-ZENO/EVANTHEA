# Phase 18.3 Final Report: Cross-Target, Endpoint-Shift & Strict Zero-Label Family-Holdout Generalization

## 1. Predictive Generalization With Analytical 95% CIs (Supervised Tracks A/B vs Strict Zero-Label Track C)

> **Small-Sample Caution**: `FireProtDB_ddG_v2__P00648` ($n=28$ held-out) and `FireProtDB_ddG_v2__P01053` ($n=16$ held-out / $79$ total) exhibit wide Bonett–Wright Fisher-$z$ 95% confidence intervals and are flagged `SMALL_SAMPLE_HIGH_VARIANCE`.

| Target | Role | Endpoint | Held-Out `N` | Sample Tier | Track A/B Supervised `ρ (95% CI)` | Track C Zero-Label `ρ (95% CI)` | Zero-Label Gap | 3D Structure |
|---|---|---|---:|---|---|---|---|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `dms_fluorescence` | 1500 | `ADEQUATE` | `0.7389` `[+0.712, +0.764]` | `0.2212` `[+0.172, +0.269]` | `-0.5177` | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `dms_binding` | 1500 | `ADEQUATE` | `0.8257` `[+0.806, +0.844]` | `0.3224` `[+0.275, +0.368]` | `-0.5033` | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `dms_binding` | 1500 | `ADEQUATE` | `0.6519` `[+0.619, +0.683]` | `0.4224` `[+0.378, +0.465]` | `-0.2295` | `True` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `dms_catalytic_fitness` | 963 | `ADEQUATE` | `0.5580` `[+0.509, +0.603]` | `0.6339` `[+0.591, +0.674]` | `+0.0759` | `True` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `final_validation` | `dms_transcription_factor` | 1482 | `ADEQUATE` | `0.1377` `[+0.087, +0.188]` | `0.3477` `[+0.301, +0.393]` | `+0.2101` | `False` |
| `FireProtDB_ddG_v2__P00648` | `final_validation` | `thermodynamic_ddg_negated` | 28 | `SMALL_SAMPLE_HIGH_VARIANCE` | `0.4127` `[+0.030, +0.690]` | `0.2863` `[-0.105, +0.601]` | `-0.1264` | `True` |
| `FireProtDB_ddG_v2__P01053` | `final_validation` | `thermodynamic_ddg_negated` | 16 | `SMALL_SAMPLE_HIGH_VARIANCE` | `0.8382` `[+0.525, +0.952]` | `0.7529` `[+0.348, +0.921]` | `-0.0853` | `False` |

## 2a. Closed-Loop 20-Seed Search: Commensurable Supervised-Scale Comparisons (`Tracks A, B & Static Baseline`)

> `TRACK_A_TARGET_ADAPTED`, `TRACK_B_ZERO_SHOT_POLICY_TRANSFER`, and `BASELINE_ISOLATED_STATIC_SEQ` evaluate hypervolumes under the same supervised `TabularBootstrapSurrogate` + committee objective scale.

| Target | Regime | Budget | 4D HV (`Mean ± CI95`) | Full HV | Post-Hoc Assay Mean | `ΔHV (Track B - Regime)` | Holm `p` (`m=2`) |
|---|---|---:|---|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `TRACK_A_TARGET_ADAPTED` | 180 | `8.7091 ± 0.1798` | `12.9209` | `2.9453` | `+0.2127` | `8.3615e-02` |
| `GFP_AEQVI_Sarkisyan_2016` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `8.9218 ± 0.1734` | `13.2489` | `3.1121` | `+0.0000` | `1.0000e+00` |
| `GFP_AEQVI_Sarkisyan_2016` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `7.1996 ± 0.1279` | `7.1985` | `2.9613` | `+1.7221` | `0.0000e+00` |
| `SPG1_STRSG_Olson_2014` | `TRACK_A_TARGET_ADAPTED` | 180 | `4.4268 ± 0.2337` | `6.6228` | `0.3401` | `+0.2765` | `6.5698e-02` |
| `SPG1_STRSG_Olson_2014` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `4.7033 ± 0.2059` | `7.0477` | `0.5429` | `+0.0000` | `1.0000e+00` |
| `SPG1_STRSG_Olson_2014` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `2.7603 ± 0.1790` | `2.7614` | `0.447` | `+1.9430` | `0.0000e+00` |
| `YAP1_HUMAN_Araya_2012` | `TRACK_A_TARGET_ADAPTED` | 180 | `5.5668 ± 0.1197` | `7.8771` | `1.6777` | `+0.2519` | `2.9840e-03` |
| `YAP1_HUMAN_Araya_2012` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `5.8188 ± 0.1308` | `8.2388` | `1.9298` | `+0.0000` | `1.0000e+00` |
| `YAP1_HUMAN_Araya_2012` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `3.9136 ± 0.1556` | `3.9137` | `1.7589` | `+1.9052` | `0.0000e+00` |
| `BLAT_ECOLX_Firnberg_2014` | `TRACK_A_TARGET_ADAPTED` | 180 | `2.6677 ± 0.0635` | `3.9872` | `0.8129` | `-0.0097` | `6.1836e-01` |
| `BLAT_ECOLX_Firnberg_2014` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `2.6580 ± 0.0652` | `3.9736` | `0.7855` | `+0.0000` | `1.0000e+00` |
| `BLAT_ECOLX_Firnberg_2014` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `1.6451 ± 0.0379` | `1.6446` | `0.7547` | `+1.0129` | `0.0000e+00` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `TRACK_A_TARGET_ADAPTED` | 180 | `3.0090 ± 0.0928` | `3.0091` | `0.1192` | `+0.0129` | `4.0781e-01` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 180 | `3.0219 ± 0.0938` | `3.0221` | `0.1606` | `+0.0000` | `1.0000e+00` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `BASELINE_ISOLATED_STATIC_SEQ` | 180 | `1.8380 ± 0.0545` | `1.8385` | `0.0785` | `+1.1839` | `0.0000e+00` |
| `FireProtDB_ddG_v2__P00648` | `TRACK_A_TARGET_ADAPTED` | 28 | `3.3352 ± 0.0056` | `4.9817` | `-1.6261` | `+0.0013` | `3.1331e-01` |
| `FireProtDB_ddG_v2__P00648` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 28 | `3.3365 ± 0.0050` | `4.9834` | `-1.6377` | `+0.0000` | `1.0000e+00` |
| `FireProtDB_ddG_v2__P00648` | `BASELINE_ISOLATED_STATIC_SEQ` | 28 | `2.0025 ± 0.0082` | `2.0023` | `-1.5847` | `+1.3340` | `0.0000e+00` |
| `FireProtDB_ddG_v2__P01053` | `TRACK_A_TARGET_ADAPTED` | 16 | `3.1516 ± 0.0270` | `3.1519` | `-0.636` | `+0.0127` | `3.4504e-01` |
| `FireProtDB_ddG_v2__P01053` | `TRACK_B_ZERO_SHOT_POLICY_TRANSFER` | 16 | `3.1643 ± 0.0059` | `3.1647` | `-0.6435` | `+0.0000` | `1.0000e+00` |
| `FireProtDB_ddG_v2__P01053` | `BASELINE_ISOLATED_STATIC_SEQ` | 16 | `1.8778 ± 0.0267` | `1.8781` | `-0.165` | `+1.2866` | `0.0000e+00` |

## 2b. Strict Zero-Label Family Holdout (`Track C`) vs Track B on Shared True Experimental Assay Scale

> **Comparability Rule (CF-01.1)**: Track C optimizes `ZeroLabelPriorSurrogate` (uncalibrated ESM-2/biophysical prior scale), so its surrogate `4D HV` is **non-commensurable** with supervised `4D HV` and raw `ΔHV` is explicitly omitted (`N/A`). Fair cross-regime comparison uses `Post-Hoc Measured Assay Mean`, which lies on the exact same held-out experimental biological scale.

| Target | Track C Surrogate 4D HV *(Own Prior Scale)* | Track B Assay Mean | Track C Assay Mean | Shared Assay `Δ (Track B - Track C)` | Track C Assay Coverage |
|---|---:|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `16.1611 ± 0.4413` | `3.1121` | `2.7716` | `+0.3405` | `0.9727` |
| `SPG1_STRSG_Olson_2014` | `6.0704 ± 0.6909` | `0.5429` | `-0.6448` | `+1.1877` | `0.9507` |
| `YAP1_HUMAN_Araya_2012` | `9.6416 ± 0.2567` | `1.9298` | `1.0796` | `+0.8502` | `0.9587` |
| `BLAT_ECOLX_Firnberg_2014` | `6.3515 ± 0.5185` | `0.7855` | `0.8627` | `-0.0772` | `0.9495` |
| `P53_HUMAN_Giacomelli_NULL_Nutlin_2018` | `5.9911 ± 0.5646` | `0.1606` | `0.2692` | `-0.1086` | `0.9350` |
| `FireProtDB_ddG_v2__P00648` | `3.4703 ± 0.0680` | `-1.6377` | `-1.834` | `+0.1963` | `0.9065` |
| `FireProtDB_ddG_v2__P01053` | `2.2127 ± 0.2463` | `-0.6435` | `-0.5973` | `-0.0462` | `0.7245` |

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
