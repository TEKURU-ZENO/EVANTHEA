# Pre-Phase 17 Reproducibility Baseline Report (`P17-E`)

**Baseline Commit**: `80a29cb` | **Seed**: `42` | **Full Metric Ledger**: [`baseline_execution_metrics.csv`](baseline_execution_metrics.csv)

## 1. Empirical Determinism Verification (`N_eval = 180`, 18 Paired Runs)
Every reference workflow across `GFP_AEQVI_Sarkisyan_2016` (development), `SPG1_STRSG_Olson_2014` (`GB1`, development), and `YAP1_HUMAN_Araya_2012` (confirmatory frozen) reproduced with **exact bitwise hypervolume parity (`hv_diff = 0.0`, `unique_evals = 180 == 180`)** on back-to-back seed-42 runs:

| Target | Track | Phase 13 MOEI HV | Phase 14 RLAE HV | Phase 16 SI+UCAL HV | Exact Match (`Run1 == Run2`) |
|---|---|---|---|---|---|
| `GFP_AEQVI_Sarkisyan_2016` | `blind_library_screening` | `6.895303` (`1.54s`) | `6.953299` (`1.00s`) | `10.242205` (`3.36s`) | `hv_diff = 0.0` (100%) |
| `GFP_AEQVI_Sarkisyan_2016` | `unconstrained_de_novo` | `5.101505` (`0.90s`) | `5.294107` (`0.91s`) | `7.422884` (`2.70s`) | `hv_diff = 0.0` (100%) |
| `SPG1_STRSG_Olson_2014` | `blind_library_screening` | `4.306244` (`1.81s`) | `4.291416` (`1.02s`) | `6.434080` (`2.69s`) | `hv_diff = 0.0` (100%) |
| `SPG1_STRSG_Olson_2014` | `unconstrained_de_novo` | `5.148919` (`1.17s`) | `4.807400` (`1.12s`) | `7.473058` (`3.06s`) | `hv_diff = 0.0` (100%) |
| `YAP1_HUMAN_Araya_2012` | `blind_library_screening` | `4.460431` (`1.21s`) | `4.499743` (`1.12s`) | `7.091995` (`3.77s`) | `hv_diff = 0.0` (100%) |
| `YAP1_HUMAN_Araya_2012` | `unconstrained_de_novo` | `5.971506` (`1.18s`) | `7.016126` (`1.20s`) | `9.255813` (`3.03s`) | `hv_diff = 0.0` (100%) |

**Conclusion**: Pre-Phase 17 numerical determinism is verified cleanly across all three targets and both evaluation tracks prior to modifying any orchestration layer.
