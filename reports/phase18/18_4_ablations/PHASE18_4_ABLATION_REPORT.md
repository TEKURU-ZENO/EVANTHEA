# Phase 18.4 Final Report: Full-System Ablations (`F0..F8`) & Pairwise Subsystem Interactions

## 1. Marginal Component Contributions (`F0_FULL_EVANTHEA` vs `F1..F8`, 20 Paired Seeds)

| Target | Track | Ablated Arm | `Δ4D HV (F0 - Arm)` | `ΔFull HV` | `ΔUnits` | Cohen's `d_z` | Holm `p` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F1_NO_SEM` | `+1.9674` | `+2.9657` | `+277.3` | `+3.690` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F2_NO_RLAE` | `+0.4243` | `+0.6500` | `-19.8` | `+0.927` | `2.7580e-03` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F3_NO_SI` | `+0.1840` | `+2.6252` | `+432.9` | `+0.673` | `2.1676e-02` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F4_NO_UCAL` | `+0.1251` | `+0.1942` | `+2.3` | `+0.589` | `3.2645e-02` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F5_SINGLE_OBJECTIVE` | `+0.6123` | `+0.9257` | `-28.1` | `+0.946` | `2.7080e-03` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F6_STATIC_BASELINE` | `+2.1295` | `+4.5704` | `+460.8` | `+5.270` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F7_NO_CACHING` | `+0.0827` | `+0.1278` | `+4.4` | `+0.767` | `1.1273e-02` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F1_NO_SEM` | `+1.4266` | `+2.0274` | `+17.2` | `+4.624` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F2_NO_RLAE` | `+0.3365` | `+0.5037` | `-6.5` | `+1.522` | `1.0000e-05` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F3_NO_SI` | `-0.1533` | `+2.3208` | `+443.9` | `-0.414` | `3.1972e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F4_NO_UCAL` | `+0.1567` | `+0.2194` | `-3.2` | `+0.392` | `3.1972e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F5_SINGLE_OBJECTIVE` | `+0.4288` | `+0.6119` | `-9.3` | `+1.076` | `6.0500e-04` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F6_STATIC_BASELINE` | `+2.0231` | `+4.4989` | `+440.9` | `+5.209` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F7_NO_CACHING` | `+0.0120` | `+0.0267` | `+1.4` | `+0.080` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F1_NO_SEM` | `+2.0267` | `+2.8360` | `-11.7` | `+2.114` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F2_NO_RLAE` | `+0.1119` | `+0.1392` | `-1.1` | `+0.075` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F3_NO_SI` | `-0.0774` | `+3.4987` | `+439.2` | `-0.066` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F4_NO_UCAL` | `+0.4343` | `+0.5819` | `-5.6` | `+0.396` | `5.5365e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F5_SINGLE_OBJECTIVE` | `+0.1205` | `+0.1458` | `-4.9` | `+0.129` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F6_STATIC_BASELINE` | `+5.0523` | `+8.6445` | `+424.9` | `+3.603` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F7_NO_CACHING` | `+0.0098` | `+0.0205` | `+19.0` | `+0.008` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F1_NO_SEM` | `+1.3327` | `+1.9900` | `+1.9` | `+154.370` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F2_NO_RLAE` | `+0.0037` | `+0.0061` | `-0.0` | `+0.500` | `2.2465e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F3_NO_SI` | `+0.0003` | `+1.6495` | `+57.7` | `+0.224` | `9.8963e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F4_NO_UCAL` | `+0.0003` | `+0.0005` | `+1.0` | `+0.224` | `9.8963e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F5_SINGLE_OBJECTIVE` | `+0.0049` | `+0.0073` | `+0.3` | `+0.483` | `2.2465e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F6_STATIC_BASELINE` | `+1.3364` | `+2.9855` | `+55.7` | `+91.352` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F7_NO_CACHING` | `+0.0132` | `+0.0198` | `-0.5` | `+0.363` | `4.8518e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0003` | `+0.0005` | `+2.3` | `+0.224` | `9.8963e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |

## 2. Pairwise $2 \times 2$ Factorial Subsystem Interactions (Holm-Bonferroni Adjusted)

| Target | Track | Interaction | `Δ_int = F0 - Off_A - Off_B + Off_AB` | Cohen's `d_z` | Raw `p` | Holm `p` (cell, `m=6`) | Holm `p` (global, `m=24`) | Regime (`α_cell=0.05`) |
|---|---|---|---:|---:|---:|---:|---:|---|
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT1_SEM_x_RLAE` | `+0.3929` | `+0.855` | `1.1500e-03` | `6.9000e-03` | `2.6450e-02` | `SYNERGISTIC_SUPERADDITIVE` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT2_SEM_x_UCAL` | `+0.0381` | `+0.060` | `7.9053e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT3_SI_x_MOEI` | `+0.1463` | `+0.240` | `2.9686e-01` | `8.9059e-01` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT4_SI_x_UCAL` | `+0.1426` | `+0.384` | `1.0251e-01` | `4.1006e-01` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT5_MOEI_x_UCAL` | `+0.2766` | `+0.492` | `4.0176e-02` | `2.0088e-01` | `8.4370e-01` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT6_RLAE_x_ROUTER` | `-0.0376` | `-0.122` | `5.9248e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT1_SEM_x_RLAE` | `-0.0797` | `-0.175` | `4.4245e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT2_SEM_x_UCAL` | `-0.4138` | `-0.767` | `2.8160e-03` | `1.6896e-02` | `6.1952e-02` | `SUBADDITIVE_OVERLAPPING` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT3_SI_x_MOEI` | `-0.0740` | `-0.119` | `6.0110e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT4_SI_x_UCAL` | `-0.1016` | `-0.140` | `5.3821e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT5_MOEI_x_UCAL` | `+0.1629` | `+0.335` | `1.5018e-01` | `6.0070e-01` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT6_RLAE_x_ROUTER` | `-0.0900` | `-0.407` | `8.4665e-02` | `4.2333e-01` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT1_SEM_x_RLAE` | `-0.0538` | `-0.028` | `9.0280e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT2_SEM_x_UCAL` | `-2.0774` | `-1.206` | `3.3000e-05` | `1.9800e-04` | `7.9200e-04` | `SUBADDITIVE_OVERLAPPING` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT3_SI_x_MOEI` | `+0.2128` | `+0.119` | `6.0186e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT4_SI_x_UCAL` | `+0.1764` | `+0.130` | `5.6800e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT5_MOEI_x_UCAL` | `+0.3525` | `+0.184` | `4.2018e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT6_RLAE_x_ROUTER` | `-0.0758` | `-0.138` | `5.4307e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT1_SEM_x_RLAE` | `+0.0034` | `+0.481` | `4.4472e-02` | `2.6683e-01` | `8.8944e-01` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT2_SEM_x_UCAL` | `-0.0033` | `-0.224` | `3.2988e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT3_SI_x_MOEI` | `-0.0037` | `-0.182` | `4.2583e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT4_SI_x_UCAL` | `+0.0003` | `+0.193` | `3.9906e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT5_MOEI_x_UCAL` | `+0.0003` | `+0.193` | `3.9906e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT6_RLAE_x_ROUTER` | `-0.0009` | `-0.205` | `3.7024e-01` | `1.0000e+00` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
