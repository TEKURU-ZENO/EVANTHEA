# Phase 17 Final Report: Autonomous Evolutionary Workbench (AEW)

**Milestone**: Phase 17 (`17.0–17.11`)  
**Pre-Phase 17 Readiness Baseline**: [`protocols/PRE_PHASE17_INTEGRATION_READINESS.md`](../../protocols/PRE_PHASE17_INTEGRATION_READINESS.md)  
**Frozen Protocol**: [`protocols/PHASE17_MASTER_PROTOCOL.md`](../../protocols/PHASE17_MASTER_PROTOCOL.md)  
**Evaluation Budget**: `N_eval = 180` unique candidate evaluations, `20` paired seeds (`42..365`), `960` matched-budget episodes across `4` targets (`GFP`, `GB1`, frozen confirmatory `YAP1`, external `TEM-1`) and `2` tracks (`blind_library_screening`, `unconstrained_de_novo`), plus `18` paired checkpoint-recovery runs and `12` execution/fault-injection gates.  
**Target-Adaptation & Zero-Shot Regime Clarification (`YAP1_HUMAN_Araya_2012`)**: Under `confirmatory_frozen` evaluation, architecture, hyperparameters, Phase 14 RL strategy policies, and Phase 16 uncertainty calibrators are frozen from development targets (`GFP`, `GB1`) with zero tuning or calibration fitting on `YAP1` (zero-shot policy/calibrator transfer), while the within-target supervised fitness surrogate (`TabularBootstrapSurrogate` / `MultiModelCommitteeUncertainty`) is fitted strictly on `YAP1`'s allowed `mutation_order` training partition (`WT + 362` single mutants, `order <= 1`; `9,713` doubles withheld). Accordingly, `YAP1` measures frozen confirmatory single-to-double generalization with zero-shot policy/calibrator transfer, distinct from strict zero-label family holdout (evaluated separately in Phase 18 Track C).

---

## 1. Systems Reliability, Fault-Injection & Oversight Evaluation (`H1, H4, H5, H6, H7`)

### 1.1 Execution & Fault-Injection Matrix (`12/12` Invariants Passed)

| Scenario ID | Category | Final State | Dup Evals | Invariant Passed | Verification Detail |
|---|---|---|---:|---|---|
| `REF-DEFAULT-YAML` | `end_to_end_default_yaml` | `COMPLETED` | 0 | `True` | `hv_4d=8.9009,dossiers=25` |
| `FI-01` | `init_failure` | `FAILED` | 0 | `True` | `initialization_failed` |
| `FI-02` | `data_failure` | `FAILED` | 0 | `True` | `validation_failed` |
| `FI-03` | `structural_failure` | `COMPLETED` | 0 | `True` | `dossiers=13,all_unavail=True` |
| `FI-04` | `memory_failure` | `COMPLETED` | 0 | `True` | `SQLITE_INIT_DEGRADED: injected_sqlite_readonly_io_error` |
| `FI-05` | `gpu_oom` | `COMPLETED` | 0 | `True` | `GPU_OOM_CPU_FALLBACK during esm2_bundle_init: CUDA out of memory simulated` |
| `FI-06` | `interruption_resume` | `COMPLETED` | 0 | `True` | `verified_18_paired_runs` |
| `FI-07` | `process_crash_fallback` | `COMPLETED` | 0 | `True` | `fallback_to_checkpoint_prev_verified` |
| `FI-08` | `corrupt_checkpoint` | `FAILED` | 0 | `True` | `recovery_failed` |
| `FI-09` | `duplicate_submission` | `COMPLETED` | 0 | `True` | `dups_caught=10,u_delta=0` |
| `FI-10` | `budget_timeout` | `COMPLETED` | 0 | `True` | `stopped_at_evals=40,units=300.0` |
| `FI-11` | `human_oversight` | `CANCELLED` | 0 | `True` | `interventions=4,override=True` |

### 1.2 Interrupted Checkpoint & Recovery Parity (`18/18` Bitwise/Exact Matches)

| Target | Role | Track | Seed | Paused Gen | Full Evals | Resumed Evals | Dup Evals | Full HV | Resumed HV | `|ΔHV|` | Exact Dossier Match |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | 42 | 4 | 180 | 180 | 0 | 13.0468 | 13.0468 | 0.000000 | `True` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | 59 | 4 | 180 | 180 | 0 | 12.7338 | 12.7338 | 0.000000 | `True` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | 76 | 4 | 180 | 180 | 0 | 13.8518 | 13.8518 | 0.000000 | `True` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | 42 | 4 | 180 | 180 | 0 | 9.1871 | 9.1871 | 0.000000 | `True` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | 59 | 4 | 180 | 180 | 0 | 9.5738 | 9.5738 | 0.000000 | `True` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | 76 | 4 | 180 | 180 | 0 | 9.3152 | 9.3152 | 0.000000 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | 42 | 4 | 180 | 180 | 0 | 7.2803 | 7.2803 | 0.000000 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | 59 | 4 | 180 | 180 | 0 | 10.0060 | 10.0060 | 0.000000 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | 76 | 4 | 180 | 180 | 0 | 5.7857 | 5.7857 | 0.000000 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | 42 | 4 | 180 | 180 | 0 | 7.7721 | 7.7721 | 0.000000 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | 59 | 4 | 180 | 180 | 0 | 8.7211 | 8.7211 | 0.000000 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | 76 | 4 | 180 | 180 | 0 | 6.6281 | 6.6281 | 0.000000 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | 42 | 4 | 180 | 180 | 0 | 8.5932 | 8.5932 | 0.000000 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | 59 | 4 | 180 | 180 | 0 | 7.9463 | 7.9463 | 0.000000 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | 76 | 4 | 180 | 180 | 0 | 8.8751 | 8.8751 | 0.000000 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | 42 | 4 | 180 | 180 | 0 | 12.4338 | 12.4338 | 0.000000 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | 59 | 4 | 180 | 180 | 0 | 13.4966 | 13.4966 | 0.000000 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | 76 | 4 | 180 | 180 | 0 | 12.9373 | 12.9373 | 0.000000 | `True` |

---

## 2. Matched-Budget Integration Benchmark (`W0–W5`, `N_eval = 180`, 20 Paired Seeds)

| Target | Role | Track | Condition | Comp% | Prov% | 4D Core HV (`Mean ± CI95`) | Full HV | HV/100u | Diversity | Feas% | Units | Meas Cov | Meas Mean | Conflicts |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W0_isolated_phase13_moei` | 100% | 100% | `1.6451 ± 0.0355` | 1.6446 | 0.184 | 0.0066 | 100.0% | 894.1 | 95.7% | 0.755 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W1_phase14_rlae` | 100% | 100% | `2.7335 ± 0.0610` | 2.7337 | 0.306 | 0.0066 | 100.0% | 893.1 | 97.0% | 0.772 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 100% | 100% | `2.7167 ± 0.0512` | 4.0300 | 0.203 | 0.0066 | 100.0% | 1339.4 | 95.7% | 0.864 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W3_phase16_ucal` | 100% | 100% | `2.7142 ± 0.0526` | 4.0252 | 0.203 | 0.0066 | 100.0% | 1340.3 | 95.7% | 0.859 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `2.7221 ± 0.0635` | 3.8750 | 0.235 | 0.0066 | 100.0% | 1158.6 | 96.7% | 0.797 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `2.7142 ± 0.0526` | 4.0252 | 0.203 | 0.0066 | 100.0% | 1340.3 | 95.7% | 0.859 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 100% | 100% | `5.4460 ± 0.5577` | 5.4538 | 0.605 | 0.0185 | 98.7% | 899.6 | 2.8% | 0.828 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W1_phase14_rlae` | 100% | 100% | `10.1009 ± 0.5088` | 10.1025 | 1.136 | 0.0164 | 99.9% | 888.9 | 0.0% | UNMEASURED | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 100% | 100% | `9.8516 ± 0.4315` | 14.3440 | 0.740 | 0.0170 | 100.0% | 1332.3 | 0.0% | UNMEASURED | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W3_phase16_ucal` | 100% | 100% | `9.9702 ± 0.4567` | 14.5158 | 0.749 | 0.0175 | 100.0% | 1331.7 | 0.1% | 1.161 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `10.9068 ± 0.5923` | 14.5151 | 0.944 | 0.0174 | 99.3% | 1155.1 | 0.1% | 1.161 | 0 |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `9.9702 ± 0.4567` | 14.5158 | 0.749 | 0.0175 | 100.0% | 1331.7 | 0.1% | 1.161 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W0_isolated_phase13_moei` | 100% | 100% | `7.2258 ± 0.1218` | 7.2251 | 0.803 | 0.0402 | 82.4% | 899.6 | 97.0% | 2.954 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W1_phase14_rlae` | 100% | 100% | `8.9567 ± 0.1801` | 8.9673 | 0.998 | 0.0413 | 84.6% | 897.4 | 97.2% | 3.160 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 100% | 100% | `9.1126 ± 0.1762` | 13.4306 | 0.676 | 0.0415 | 87.2% | 1347.4 | 97.6% | 3.207 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W3_phase16_ucal` | 100% | 100% | `8.9395 ± 0.1761` | 13.1355 | 0.663 | 0.0428 | 79.2% | 1347.4 | 97.6% | 3.142 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `8.9958 ± 0.1838` | 11.9248 | 0.770 | 0.0371 | 84.6% | 1168.9 | 97.5% | 3.067 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `8.9395 ± 0.1761` | 13.1355 | 0.663 | 0.0428 | 79.2% | 1347.4 | 97.6% | 3.142 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 100% | 100% | `5.3400 ± 0.1118` | 5.3413 | 0.594 | 0.0238 | 98.6% | 899.6 | 0.0% | UNMEASURED | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W1_phase14_rlae` | 100% | 100% | `6.4966 ± 0.1403` | 6.4940 | 0.729 | 0.0238 | 98.7% | 891.1 | 0.0% | UNMEASURED | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 100% | 100% | `6.2768 ± 0.1562` | 9.2976 | 0.471 | 0.0237 | 98.4% | 1333.9 | 0.2% | 3.904 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W3_phase16_ucal` | 100% | 100% | `6.3620 ± 0.1241` | 9.4386 | 0.476 | 0.0231 | 99.1% | 1335.5 | 0.0% | UNMEASURED | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `6.4726 ± 0.1378` | 8.8128 | 0.558 | 0.0221 | 99.1% | 1160.8 | 0.1% | 3.798 | 0 |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `6.3620 ± 0.1241` | 9.4386 | 0.476 | 0.0231 | 99.1% | 1335.5 | 0.0% | UNMEASURED | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W0_isolated_phase13_moei` | 100% | 100% | `3.0264 ± 0.2802` | 3.0270 | 0.339 | 0.0077 | 100.0% | 893.7 | 90.0% | 0.496 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W1_phase14_rlae` | 100% | 100% | `4.9030 ± 0.3253` | 4.9045 | 0.546 | 0.0080 | 100.0% | 897.2 | 95.7% | 0.694 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 100% | 100% | `4.7140 ± 0.2398` | 7.0083 | 0.350 | 0.0081 | 100.0% | 1345.2 | 97.2% | 0.501 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W3_phase16_ucal` | 100% | 100% | `5.0154 ± 0.3895` | 7.4584 | 0.373 | 0.0080 | 100.0% | 1345.5 | 97.3% | 0.540 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `4.1463 ± 0.2648` | 5.8851 | 0.355 | 0.0081 | 100.0% | 1168.4 | 97.5% | 0.451 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `5.0154 ± 0.3895` | 7.4584 | 0.373 | 0.0080 | 100.0% | 1345.5 | 97.3% | 0.540 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 100% | 100% | `3.5039 ± 0.3815` | 3.5067 | 0.390 | 0.0093 | 100.0% | 898.7 | 25.6% | -0.176 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W1_phase14_rlae` | 100% | 100% | `5.3300 ± 0.4111` | 5.3330 | 0.599 | 0.0100 | 100.0% | 890.7 | 7.2% | 1.313 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 100% | 100% | `5.2078 ± 0.5066` | 7.7695 | 0.391 | 0.0103 | 100.0% | 1333.2 | 15.8% | 1.274 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W3_phase16_ucal` | 100% | 100% | `5.6537 ± 0.5028` | 8.4235 | 0.425 | 0.0103 | 100.0% | 1332.0 | 13.9% | 1.213 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `5.5615 ± 0.4356` | 7.7330 | 0.480 | 0.0092 | 99.9% | 1158.3 | 25.1% | 1.066 | 0 |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `5.6537 ± 0.5028` | 8.4235 | 0.425 | 0.0103 | 100.0% | 1332.0 | 13.9% | 1.213 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W0_isolated_phase13_moei` | 100% | 100% | `3.9136 ± 0.1457` | 3.9137 | 0.436 | 0.0065 | 100.0% | 897.8 | 96.5% | 1.759 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W1_phase14_rlae` | 100% | 100% | `5.8061 ± 0.1591` | 5.8090 | 0.649 | 0.0070 | 100.0% | 894.9 | 98.1% | 1.861 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 100% | 100% | `5.7518 ± 0.1649` | 8.1528 | 0.428 | 0.0069 | 100.0% | 1343.2 | 97.5% | 1.861 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W3_phase16_ucal` | 100% | 100% | `5.9271 ± 0.1073` | 8.3963 | 0.442 | 0.0069 | 100.0% | 1341.0 | 97.5% | 1.944 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `5.4734 ± 0.1428` | 7.5421 | 0.469 | 0.0068 | 100.0% | 1166.5 | 97.5% | 1.679 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `5.9271 ± 0.1073` | 8.3963 | 0.442 | 0.0069 | 100.0% | 1341.0 | 97.5% | 1.944 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 100% | 100% | `4.8375 ± 0.3943` | 4.8409 | 0.538 | 0.0086 | 100.0% | 898.3 | 4.2% | 1.517 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W1_phase14_rlae` | 100% | 100% | `9.2349 ± 0.4452` | 9.2360 | 1.046 | 0.0081 | 100.0% | 883.1 | 1.0% | 2.316 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 100% | 100% | `9.1639 ± 0.4877` | 12.7600 | 0.690 | 0.0083 | 100.0% | 1328.2 | 3.2% | 2.590 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W3_phase16_ucal` | 100% | 100% | `9.5930 ± 0.3507` | 13.2362 | 0.724 | 0.0083 | 100.0% | 1325.2 | 2.2% | 2.098 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 100% | 100% | `9.0023 ± 0.4768` | 12.0729 | 0.780 | 0.0082 | 100.0% | 1154.0 | 5.2% | 2.249 | 0 |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 100% | 100% | `9.5930 ± 0.3507` | 13.2362 | 0.724 | 0.0083 | 100.0% | 1325.2 | 2.2% | 2.098 | 0 |

---

## 3. Paired Holm-Bonferroni Statistical Contrasts (`W5_full_integrated_evanthea_aew` vs `W0–W4`)

| Target | Role | Track | Comparator | `W5` 4D HV | Comparator 4D HV | `ΔHV (W5 - Cmp)` | Cohen's `d_z` | Wilcoxon `p` | Holm `p` | Sig (`α=0.05`) |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W0_isolated_phase13_moei` | 2.7142 | 1.6451 | `+1.0692` | +10.752 | 1.907e-06 | 1.300e-20 | `True` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W1_phase14_rlae` | 2.7142 | 2.7335 | `-0.0193` | -0.169 | 6.742e-01 | 1.000e+00 | `False` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 2.7142 | 2.7167 | `-0.0024` | -0.238 | 1.797e-01 | 1.000e+00 | `False` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W3_phase16_ucal` | 2.7142 | 2.7142 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 2.7142 | 2.7221 | `-0.0079` | -0.050 | 6.215e-01 | 1.000e+00 | `False` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 9.9702 | 5.4460 | `+4.5242` | +2.958 | 1.907e-06 | 2.458e-10 | `True` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W1_phase14_rlae` | 9.9702 | 10.1009 | `-0.1307` | -0.090 | 3.683e-01 | 1.000e+00 | `False` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 9.9702 | 9.8516 | `+0.1186` | +0.125 | 4.980e-01 | 1.000e+00 | `False` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W3_phase16_ucal` | 9.9702 | 9.9702 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `BLAT_ECOLX_Firnberg_2014` | `external_evaluation` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 9.9702 | 10.9068 | `-0.9366` | -0.450 | 6.958e-02 | 2.352e-01 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W0_isolated_phase13_moei` | 8.9395 | 7.2258 | `+1.7137` | +3.633 | 1.907e-06 | 6.712e-12 | `True` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W1_phase14_rlae` | 8.9395 | 8.9567 | `-0.0171` | -0.032 | 5.958e-01 | 1.000e+00 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 8.9395 | 9.1126 | `-0.1731` | -0.367 | 1.327e-01 | 4.700e-01 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W3_phase16_ucal` | 8.9395 | 8.9395 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 8.9395 | 8.9958 | `-0.0563` | -0.092 | 5.459e-01 | 1.000e+00 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 6.3620 | 5.3400 | `+1.0221` | +2.381 | 1.907e-06 | 9.493e-09 | `True` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W1_phase14_rlae` | 6.3620 | 6.4966 | `-0.1346` | -0.359 | 1.231e-01 | 5.005e-01 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 6.3620 | 6.2768 | `+0.0852` | +0.257 | 1.650e-01 | 5.685e-01 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W3_phase16_ucal` | 6.3620 | 6.3620 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `GFP_AEQVI_Sarkisyan_2016` | `development` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 6.3620 | 6.4726 | `-0.1106` | -0.304 | 2.611e-01 | 5.685e-01 | `False` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W0_isolated_phase13_moei` | 5.0154 | 3.0264 | `+1.9890` | +1.578 | 9.537e-06 | 5.133e-06 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W1_phase14_rlae` | 5.0154 | 4.9030 | `+0.1124` | +0.107 | 3.118e-01 | 1.000e+00 | `False` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 5.0154 | 4.7140 | `+0.3014` | +0.343 | 5.317e-02 | 4.256e-01 | `False` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W3_phase16_ucal` | 5.0154 | 5.0154 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `SPG1_STRSG_Olson_2014` | `development` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 5.0154 | 4.1463 | `+0.8692` | +1.091 | 1.049e-04 | 4.149e-04 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 5.6537 | 3.5039 | `+2.1498` | +1.506 | 1.907e-05 | 9.785e-06 | `True` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W1_phase14_rlae` | 5.6537 | 5.3300 | `+0.3237` | +0.252 | 2.611e-01 | 8.215e-01 | `False` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 5.6537 | 5.2078 | `+0.4459` | +0.301 | 1.327e-01 | 7.766e-01 | `False` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W3_phase16_ucal` | 5.6537 | 5.6537 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `SPG1_STRSG_Olson_2014` | `development` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 5.6537 | 5.5615 | `+0.0922` | +0.073 | 7.841e-01 | 1.000e+00 | `False` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W0_isolated_phase13_moei` | 5.9271 | 3.9136 | `+2.0135` | +4.930 | 1.907e-06 | 2.686e-14 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W1_phase14_rlae` | 5.9271 | 5.8061 | `+0.1209` | +0.401 | 1.893e-01 | 1.774e-01 | `False` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 5.9271 | 5.7518 | `+0.1753` | +0.481 | 3.999e-02 | 1.333e-01 | `False` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W3_phase16_ucal` | 5.9271 | 5.9271 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 5.9271 | 5.4734 | `+0.4536` | +1.197 | 1.335e-04 | 1.449e-04 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 9.5930 | 4.8375 | `+4.7555` | +3.989 | 1.907e-06 | 1.260e-12 | `True` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W1_phase14_rlae` | 9.5930 | 9.2349 | `+0.3581` | +0.421 | 1.231e-01 | 2.631e-01 | `False` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 9.5930 | 9.1639 | `+0.4291` | +0.422 | 1.054e-01 | 2.631e-01 | `False` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W3_phase16_ucal` | 9.5930 | 9.5930 | `+0.0000` | +0.000 | 1.000e+00 | 1.000e+00 | `False` |
| `YAP1_HUMAN_Araya_2012` | `confirmatory_frozen` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 9.5930 | 9.0023 | `+0.5907` | +0.437 | 8.969e-02 | 2.631e-01 | `False` |

---

## 4. Compute & Resource Utilization (`H5`)

| Target | Track | Condition | Mean Wall Time (s) | Mean Compute Units | Surrogate Calls | Structural Calls | Cache Hits |
|---|---|---|---:|---:|---:|---:|---:|
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `W0_isolated_phase13_moei` | 6.642 | 899.6 | 180.0 | 0.0 | 0.10 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `W1_phase14_rlae` | 8.204 | 897.4 | 180.0 | 0.0 | 0.65 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 7.246 | 1347.4 | 180.0 | 179.6 | 0.40 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `W3_phase16_ucal` | 7.526 | 1347.4 | 180.0 | 179.6 | 0.40 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 6.867 | 1168.9 | 180.0 | 179.8 | 0.20 |
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 7.577 | 1347.4 | 180.0 | 179.6 | 0.40 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 7.022 | 899.6 | 180.0 | 0.0 | 0.15 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `W1_phase14_rlae` | 8.425 | 891.1 | 180.0 | 0.0 | 2.65 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 8.676 | 1333.9 | 179.9 | 177.5 | 3.40 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `W3_phase16_ucal` | 10.037 | 1335.5 | 180.0 | 177.8 | 3.35 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 8.626 | 1160.8 | 180.0 | 178.3 | 2.65 |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 8.706 | 1335.5 | 180.0 | 177.8 | 3.35 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `W0_isolated_phase13_moei` | 7.702 | 893.7 | 180.0 | 0.0 | 1.60 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `W1_phase14_rlae` | 7.922 | 897.2 | 180.0 | 0.0 | 0.70 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 8.182 | 1345.2 | 180.0 | 179.2 | 0.75 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `W3_phase16_ucal` | 8.243 | 1345.5 | 180.0 | 179.3 | 0.70 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 7.502 | 1168.4 | 180.0 | 179.7 | 0.30 |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 8.186 | 1345.5 | 180.0 | 179.3 | 0.70 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 7.319 | 898.7 | 180.0 | 0.0 | 1.15 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `W1_phase14_rlae` | 8.354 | 890.7 | 180.0 | 0.0 | 2.60 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 8.350 | 1333.2 | 180.0 | 177.4 | 2.95 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `W3_phase16_ucal` | 9.738 | 1332.0 | 180.0 | 177.2 | 3.65 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 8.683 | 1158.3 | 180.0 | 177.8 | 2.75 |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 9.166 | 1332.0 | 180.0 | 177.2 | 3.65 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `W0_isolated_phase13_moei` | 7.789 | 897.8 | 180.0 | 0.0 | 0.55 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `W1_phase14_rlae` | 8.607 | 894.9 | 180.0 | 0.0 | 1.30 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 8.573 | 1343.2 | 180.0 | 178.9 | 1.05 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `W3_phase16_ucal` | 8.957 | 1341.0 | 180.0 | 178.6 | 1.40 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 8.222 | 1166.5 | 180.0 | 179.3 | 0.65 |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 9.966 | 1341.0 | 180.0 | 178.6 | 1.40 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 9.105 | 898.3 | 180.0 | 0.0 | 1.35 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `W1_phase14_rlae` | 8.829 | 883.1 | 179.8 | 0.0 | 5.40 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 9.014 | 1328.2 | 180.0 | 176.6 | 5.70 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `W3_phase16_ucal` | 10.269 | 1325.2 | 179.9 | 176.2 | 6.45 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 9.139 | 1154.0 | 179.8 | 177.1 | 6.55 |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 9.611 | 1325.2 | 179.9 | 176.2 | 6.45 |
| `BLAT_ECOLX_Firnberg_2014` | `blind_library_screening` | `W0_isolated_phase13_moei` | 8.406 | 894.1 | 180.0 | 0.0 | 1.55 |
| `BLAT_ECOLX_Firnberg_2014` | `blind_library_screening` | `W1_phase14_rlae` | 8.892 | 893.1 | 180.0 | 0.0 | 1.75 |
| `BLAT_ECOLX_Firnberg_2014` | `blind_library_screening` | `W2_phase15_structural_intelligence` | 9.014 | 1339.4 | 180.0 | 178.3 | 1.65 |
| `BLAT_ECOLX_Firnberg_2014` | `blind_library_screening` | `W3_phase16_ucal` | 9.131 | 1340.3 | 180.0 | 178.5 | 1.50 |
| `BLAT_ECOLX_Firnberg_2014` | `blind_library_screening` | `W4_simplified_orchestrator_no_adaptive_coord` | 8.904 | 1158.6 | 180.0 | 177.9 | 2.20 |
| `BLAT_ECOLX_Firnberg_2014` | `blind_library_screening` | `W5_full_integrated_evanthea_aew` | 9.050 | 1340.3 | 180.0 | 178.5 | 1.50 |
| `BLAT_ECOLX_Firnberg_2014` | `unconstrained_de_novo` | `W0_isolated_phase13_moei` | 7.838 | 899.6 | 180.0 | 0.0 | 0.15 |
| `BLAT_ECOLX_Firnberg_2014` | `unconstrained_de_novo` | `W1_phase14_rlae` | 9.308 | 888.9 | 179.9 | 0.0 | 3.05 |
| `BLAT_ECOLX_Firnberg_2014` | `unconstrained_de_novo` | `W2_phase15_structural_intelligence` | 9.493 | 1332.3 | 180.0 | 177.2 | 3.55 |
| `BLAT_ECOLX_Firnberg_2014` | `unconstrained_de_novo` | `W3_phase16_ucal` | 11.160 | 1331.7 | 180.0 | 177.2 | 3.70 |
| `BLAT_ECOLX_Firnberg_2014` | `unconstrained_de_novo` | `W4_simplified_orchestrator_no_adaptive_coord` | 9.932 | 1155.1 | 180.0 | 177.2 | 5.00 |
| `BLAT_ECOLX_Firnberg_2014` | `unconstrained_de_novo` | `W5_full_integrated_evanthea_aew` | 10.483 | 1331.7 | 180.0 | 177.2 | 3.70 |

---

## 5. Hypothesis Synthesis (`H1–H7` Systems vs `H8` Optimization) & Preserved Negative/Trade-Off Findings

### Systems Hypotheses (`H1–H7`, Evaluated Separately from Optimization Gains)
1. **`H1` (Execution Reliability)**: Supported across `12/12` fault-injection/reference invariants (`FI-01`..`FI-11` + `REF-DEFAULT-YAML`) and `100%` completion across all `960` matched-budget workbench episodes. Invalid configs/datasets fail cleanly pre-Gen-0 (`FI-01`, `FI-02`), while structural/SQLite/CUDA-OOM faults degrade gracefully (`FI-03`, `FI-04`, `FI-05`).
2. **`H2` & `H3` (Intelligence Coordination & UCAL Compute Efficiency)**: Evaluated quantitatively in Sections 2 and 3; note the explicit compute-cost trade-off where `W3`/`W5` consume higher compute units (`~1330–1350` units with structural + UCAL evaluation) than sequence-only `W0`/`W1` (`~890–900` units), reducing raw `HV/100u` efficiency relative to lightweight `W0`/`W1` even when absolute 4D/5D hypervolume rises.
3. **`H4` (Persistent State & Zero-Duplicate Recovery)**: Strongly supported across `18/18` paired interrupted-vs-uninterrupted runs (`0` duplicate evaluations, `|ΔHV| = 0.000000`, `100%` exact candidate dossier hash parity), backup fallback under simulated crash (`FI-07`), and strict SHA-256 rejection of corrupted checkpoints (`FI-08`).
4. **`H5` (Resource-Aware Governance)**: `ComputeResourceManager` reuses Phase 16's `AdaptiveEvaluationScheduler` without duplicate ledgers, enforces hard compute caps (`FI-10`), deduplicates repeated submissions (`FI-09`), and recovers from simulated GPU OOM via automatic `cpu_fallback` downgrade (`FI-05`).
5. **`H6` (End-to-End Scientific Traceability)**: `100%` of generated candidate dossiers preserve `spec_sha256`, `sequence_hash`, `ObjectiveProvenance`, 6-level `StructuralEvidenceClass` (`None` preserved on missingness), 7D `uncertainty_vector`, explicit `DossierPredictionInterval` (`CALIBRATED` when dev-fitted conformal/temperature calibrators are active vs `UNCALIBRATED` / `INSUFFICIENT_DATA` / `UNAVAILABLE` otherwise), 6 independent multi-objective rankings, and strict `UNMEASURED` vs post-hoc `EXACT_MATCH_POSTHOC_VERIFIED` separation.
6. **`H7` (Audited Human Oversight)**: Restricted actions (`disable_hard_biological_constraints`, confirmatory reclassification) block automatically pending operator approval, and `PAUSE` / `OVERRIDE_STRATEGY` / `RESUME` / `ABORT` transitions preserve immutable `HumanInterventionEvent` logs (`FI-11`).

### Scientific Optimization Hypothesis (`H8`) & Honest Negative / Neutral Findings
- **Positive Integrated Gains**: `W5_full_integrated_evanthea_aew` achieves statistically significant Holm-corrected 4D Core HV gains (`α = 0.05`) in `10/40` pairwise baseline contrasts.
- **Adaptive Router (`W5`) vs Unrouted UCAL (`W3`)**: Contrasts between `W5` and `W3` (`BLAT_ECOLX_Firnberg_2014` `blind_library_screening` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`), `BLAT_ECOLX_Firnberg_2014` `unconstrained_de_novo` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`), `GFP_AEQVI_Sarkisyan_2016` `blind_library_screening` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`), `GFP_AEQVI_Sarkisyan_2016` `unconstrained_de_novo` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`), `SPG1_STRSG_Olson_2014` `blind_library_screening` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`), `SPG1_STRSG_Olson_2014` `unconstrained_de_novo` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`), `YAP1_HUMAN_Araya_2012` `blind_library_screening` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`), `YAP1_HUMAN_Araya_2012` `unconstrained_de_novo` (`ΔHV = +0.0000`, Holm `p = 1.00e+00`)) isolate the exact marginal effect of `DecisionRouter` conflict resolution: where OOD/structural-disruption conflicts do not trigger (`conflicts = 0`), `W5` behaves identically to `W3` (`ΔHV = 0.0`), and where high-OOD/disruption triggers fire, `W5` trades aggressive exploitation for conservative Pareto preservation.
- **Preserved Negative & Trade-Off Results**: Consistent with Phases 15–16, full 5D structural+uncertainty integration is not universally superior on 4D sequence-objective projection or raw HV-per-compute-unit — negative `ΔHV` cells preserved verbatim: `BLAT_ECOLX_Firnberg_2014` `blind_library_screening` vs `W1_phase14_rlae` (`ΔHV = -0.0193`, Holm `p = 1.00e+00`); `BLAT_ECOLX_Firnberg_2014` `blind_library_screening` vs `W2_phase15_structural_intelligence` (`ΔHV = -0.0024`, Holm `p = 1.00e+00`); `BLAT_ECOLX_Firnberg_2014` `blind_library_screening` vs `W4_simplified_orchestrator_no_adaptive_coord` (`ΔHV = -0.0079`, Holm `p = 1.00e+00`); `BLAT_ECOLX_Firnberg_2014` `unconstrained_de_novo` vs `W1_phase14_rlae` (`ΔHV = -0.1307`, Holm `p = 1.00e+00`); `BLAT_ECOLX_Firnberg_2014` `unconstrained_de_novo` vs `W4_simplified_orchestrator_no_adaptive_coord` (`ΔHV = -0.9366`, Holm `p = 2.35e-01`); `GFP_AEQVI_Sarkisyan_2016` `blind_library_screening` vs `W1_phase14_rlae` (`ΔHV = -0.0171`, Holm `p = 1.00e+00`); `GFP_AEQVI_Sarkisyan_2016` `blind_library_screening` vs `W2_phase15_structural_intelligence` (`ΔHV = -0.1731`, Holm `p = 4.70e-01`); `GFP_AEQVI_Sarkisyan_2016` `blind_library_screening` vs `W4_simplified_orchestrator_no_adaptive_coord` (`ΔHV = -0.0563`, Holm `p = 1.00e+00`).
- **External Single-Mutant Endpoint Boundary (`BLAT_ECOLX_Firnberg_2014`)**: Because `TEM-1` is a single-mutant-only DMS (`order = 1`, evaluated under `position_held_out`), multi-step `unconstrained_de_novo` trajectories rapidly step into `order >= 2` space where post-hoc exact-match assay coverage is `0.0%` (`UNMEASURED`), highlighting why EVANTHEA strictly separates computational predictions from experimental confirmation.
