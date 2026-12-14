# Phase 18.4 Final Report: Full-System Ablations (`F0..F8`) & Pairwise Subsystem Interactions

## 1. Marginal Component Contributions (`F0_FULL_EVANTHEA` vs `F1..F8`, 20 Paired Seeds)

| Target | Track | Ablated Arm | `Δ4D HV (F0 - Arm)` | `ΔFull HV` | `ΔUnits` | Cohen's `d_z` | Holm `p` | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F1_NO_SEM` | `+1.9495` | `+2.9350` | `+216.5` | `+3.291` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F2_NO_RLAE` | `+0.4391` | `+0.6582` | `-16.1` | `+0.875` | `5.6060e-03` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F3_NO_SI` | `+0.0949` | `+2.5147` | `+434.6` | `+0.330` | `4.6794e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F4_NO_UCAL` | `+0.1157` | `+0.1748` | `+4.0` | `+0.452` | `2.3079e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F5_SINGLE_OBJECTIVE` | `+0.5895` | `+0.8827` | `-20.3` | `+0.873` | `5.6060e-03` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F6_STATIC_BASELINE` | `+2.1067` | `+4.5274` | `+468.6` | `+4.535` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F7_NO_CACHING` | `+0.0806` | `+0.1246` | `+9.6` | `+0.290` | `4.6794e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F1_NO_SEM` | `+1.4100` | `+1.9834` | `+11.0` | `+5.227` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F2_NO_RLAE` | `+0.3434` | `+0.4992` | `-2.9` | `+1.496` | `1.3000e-05` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F3_NO_SI` | `-0.1504` | `+2.2816` | `+447.2` | `-0.383` | `3.0890e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F4_NO_UCAL` | `+0.0261` | `+0.0288` | `-0.7` | `+0.092` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F5_SINGLE_OBJECTIVE` | `+0.3457` | `+0.4845` | `-5.2` | `+0.945` | `2.2920e-03` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F6_STATIC_BASELINE` | `+1.9400` | `+4.3715` | `+445.1` | `+5.265` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F7_NO_CACHING` | `-0.0685` | `-0.1021` | `+1.1` | `-0.535` | `1.0909e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F1_NO_SEM` | `+2.3642` | `+3.2284` | `-16.8` | `+1.624` | `5.0000e-06` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F2_NO_RLAE` | `+0.0261` | `+0.0258` | `-3.0` | `+0.022` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F3_NO_SI` | `-0.1013` | `+3.4976` | `+435.4` | `-0.076` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F4_NO_UCAL` | `+0.2441` | `+0.3587` | `-4.2` | `+0.164` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F5_SINGLE_OBJECTIVE` | `+0.0166` | `+0.0224` | `-8.2` | `+0.013` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F6_STATIC_BASELINE` | `+5.0953` | `+8.7014` | `+422.2` | `+3.534` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F7_NO_CACHING` | `+0.4069` | `+0.5340` | `+15.1` | `+0.314` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F1_NO_SEM` | `+1.3305` | `+1.9859` | `-1.0` | `+135.800` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F2_NO_RLAE` | `+0.0026` | `+0.0029` | `-1.6` | `+0.383` | `5.1662e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F3_NO_SI` | `+0.0052` | `+1.6527` | `+57.8` | `+0.203` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F4_NO_UCAL` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F5_SINGLE_OBJECTIVE` | `+0.0025` | `+0.0030` | `-0.3` | `+0.375` | `5.1662e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F6_STATIC_BASELINE` | `+1.3340` | `+2.9811` | `+55.1` | `+67.595` | `0.0000e+00` | `POSITIVE_SIGNIFICANT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F7_NO_CACHING` | `+0.0192` | `+0.0277` | `-1.9` | `+0.482` | `2.6584e-01` | `NEUTRAL_OR_SCOPE_DEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `F8_NO_ADAPTIVE_ROUTER` | `+0.0000` | `+0.0000` | `+0.0` | `+0.000` | `1.0000e+00` | `NEUTRAL_OR_SCOPE_DEPENDENT` |

## 2. Pairwise $2 \times 2$ Factorial Subsystem Interactions

| Target | Track | Interaction | `Δ_int = F0 - Off_A - Off_B + Off_AB` | Cohen's `d_z` | `p`-value | Regime |
|---|---|---|---:|---:|---:|---|
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT1_SEM_x_RLAE` | `+0.3373` | `+0.462` | `5.2779e-02` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT2_SEM_x_UCAL` | `-0.0385` | `-0.070` | `7.5663e-01` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT3_SI_x_MOEI` | `+0.0572` | `+0.095` | `6.7426e-01` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT4_SI_x_UCAL` | `+0.0523` | `+0.147` | `5.1777e-01` | `ADDITIVE_INDEPENDENT` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT5_MOEI_x_UCAL` | `+0.2672` | `+0.638` | `1.0141e-02` | `SYNERGISTIC_SUPERADDITIVE` |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `INT6_RLAE_x_ROUTER` | `+0.0000` | `+0.000` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT1_SEM_x_RLAE` | `-0.0905` | `-0.199` | `3.8531e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT2_SEM_x_UCAL` | `-0.4416` | `-1.009` | `2.3900e-04` | `SUBADDITIVE_OVERLAPPING` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT3_SI_x_MOEI` | `-0.0711` | `-0.126` | `5.7917e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT4_SI_x_UCAL` | `-0.1985` | `-0.374` | `1.1066e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT5_MOEI_x_UCAL` | `+0.0323` | `+0.069` | `7.6021e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `INT6_RLAE_x_ROUTER` | `+0.0000` | `+0.000` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT1_SEM_x_RLAE` | `-0.0379` | `-0.021` | `9.2519e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT2_SEM_x_UCAL` | `-1.7550` | `-0.934` | `5.1400e-04` | `SUBADDITIVE_OVERLAPPING` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT3_SI_x_MOEI` | `+0.3116` | `+0.140` | `5.3771e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT4_SI_x_UCAL` | `-0.0164` | `-0.009` | `9.6862e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT5_MOEI_x_UCAL` | `-0.1057` | `-0.049` | `8.2810e-01` | `ADDITIVE_INDEPENDENT` |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `INT6_RLAE_x_ROUTER` | `+0.0000` | `+0.000` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT1_SEM_x_RLAE` | `+0.0026` | `+0.383` | `1.0332e-01` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT2_SEM_x_UCAL` | `-0.0003` | `-0.293` | `2.0571e-01` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT3_SI_x_MOEI` | `+0.0012` | `+0.034` | `8.8096e-01` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT4_SI_x_UCAL` | `+0.0003` | `+0.224` | `3.2988e-01` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT5_MOEI_x_UCAL` | `-0.0000` | `-0.224` | `3.2988e-01` | `ADDITIVE_INDEPENDENT` |
| `FireProtDB_ddG_v2__P00648` | `blind_library_screening` | `INT6_RLAE_x_ROUTER` | `+0.0000` | `+0.000` | `1.0000e+00` | `ADDITIVE_INDEPENDENT` |
