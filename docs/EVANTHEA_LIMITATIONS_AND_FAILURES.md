# EVANTHEA — Documented Limitations, Negative Results & Failure Boundaries

| ID | Severity | Component | Documented Finding |
|---|---|---|---|
| `LIM-01_NO_WETLAB_VALIDATION` | `CRITICAL_SCOPE_BOUNDARY` | System-Wide | All Phase 9–18 evaluations are computational (held-out benchmark assays or predictive objectives). Zero physical protein synthesis or new wet-lab testing has been executed (reserved for Phase 19+). |
| `LIM-02_CAL_SHIFT` | `SCIENTIFIC_BOUNDARY` | Phase 16 UCAL Calibration | Dev-fitted conformal intervals lose coverage accuracy under cross-family or severe endpoint scale shift (SCI-05 + 18.3 calibration_under_shift.csv). |
| `LIM-03_COMPUTE_OVERHEAD` | `ENGINEERING_TRADEOFF` | SI + UCAL Integration | Enabling 3D structural intelligence and committee UCAL raises compute units (~1.5x vs sequence-only), reducing HV-per-100-units even when Pareto HV rises. |
| `LIM-04_TRACK_C_GAP` | `SCIENTIFIC_BOUNDARY` | Zero-Label Generalization | Strict zero-label Track-C priors trail within-target supervised surrogates (Track A/B) on held-out targets. |
| `LIM-05_DE_NOVO_UNMEASURED` | `BENCHMARK_BOUNDARY` | Unconstrained De Novo Search | Unconstrained de novo multi-step variants mostly occupy unmeasured sequence space (UNMEASURED), where post-hoc exact-match coverage is typically <5%. |
| `LIM-06_OPENMM_OPENCL_NONDET` | `SCIENTIFIC_BOUNDARY` | Phase 15 OpenMM Langevin MD | Uncached OpenMM LangevinMiddleIntegrator trajectories on OpenCL/CPU multi-thread exhibit non-bitwise parallel reduction drift (max CA diff 1.69 A, |dHV|=0.062614 on GFP gpu_full); setRandomNumberSeed(42) and versioned frozen Phase 15 MD ensembles are required for bitwise clean-clone parity. |
| `LIM-07_SMALL_SAMPLE_FIREPROT` | `STATISTICAL_BOUNDARY` | FireProtDB Small-Sample Targets (P00648 / P01053) | FireProtDB_ddG_v2__P00648 (n=28 held-out) and FireProtDB_ddG_v2__P01053 (n=16 held-out, n=79 total) yield wide Bonett-Wright 95% Spearman CIs (including P00648 Track C rho=0.2863 [-0.105, +0.601], spanning zero), precluding over-interpretation of single-protein rank estimates. |
| `LIM-CAL-SHIFT-01` | `DOCUMENTED_LIMITATION` | known_scientific_boundary | Under 2.5x endpoint scale shift, transferred conformal PICP@90 drops to 0.258 (ECE=4.188), motivating explicit UNCALIBRATED/transfer warnings under endpoint shift. |

Full preserved negative/neutral ablation contrasts are archived in [`reports/phase18/18_8_synthesis/negative_results.md`](../reports/phase18/18_8_synthesis/negative_results.md).
