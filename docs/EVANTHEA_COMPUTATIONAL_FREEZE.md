# EVANTHEA — Computational Completion & Freeze Record

- **Project**: Evolutionary Variant Analysis for Theoretical Protein Adaptation (EVANTHEA)
- **Completed Scope**: Phases 1–18 (Computational Research & Engineering Programme)
- **Final Development Branch**: `master` (no tags, no feature branches, no history rewriting)
- **Verified Code & Validation Baseline Commit**: `fd62b0236e5198716cf0ea56a9544494a250bfec` (clean-clone verified); documentation & close-out baseline `b41835f` (followed by this freeze commit)
- **Next Programme**: Phase 19 — Experimental Validation (Wet-Lab Design–Build–Test–Learn)

---

## 1. Verified Environment & Execution Snapshot

- **Python**: `3.11.9` (`Windows-10-10.0.26300-SP0`)
- **PyTorch / CUDA**: `2.11.0+cu128` (`cuda_available=True`, `NVIDIA GeForce RTX 5050 Laptop GPU`)
- **Pinned Environment Lock (`pip freeze`)**: `68` packages archived in [`reports/phase18/18_7_clean_reproduction/environment_manifest.json`](../reports/phase18/18_7_clean_reproduction/environment_manifest.json)
- **Full Regression Suite (`pytest tests/ -q`)**: **`263 passed, 2 warnings in 372.83s`** (`0` failures, `0` skipped), including cryptographic verification of all `41` SHA-256 digests in [`reports/phase18/18_9_closeout/artifact_checksum_manifest.json`](../reports/phase18/18_9_closeout/artifact_checksum_manifest.json)
- **Acceptance Gates**: **`24/24 PASS`** (`0` waived with limitations, `0` failed) in [`reports/phase18/18_9_closeout/acceptance_gates_24.csv`](../reports/phase18/18_9_closeout/acceptance_gates_24.csv)
- **Clean-Clone Reproduction (`18.7`)**: `gpu_full` (`4D HV = 8.9642`, `|ΔHV| = 0.000000000`) and `cpu_fallback` (`4D HV = 6.9578`, `|ΔHV| = 0.000000000`), `9/9` SHA-256 parity across workspace, isolated `git clone`, and checkpoint recovery

---

## 2. Computational Finish & Evidence Manifest

| Document / Artifact | Purpose | Path |
|---|---|---|
| Final Research Report | Empirical synthesis across `C01–C18` and Tracks A/B/C | [`docs/EVANTHEA_FINAL_RESEARCH_REPORT.md`](EVANTHEA_FINAL_RESEARCH_REPORT.md) |
| Final System Architecture | Layered Phases 1–18 computational architecture | [`docs/EVANTHEA_FINAL_SYSTEM_ARCHITECTURE.md`](EVANTHEA_FINAL_SYSTEM_ARCHITECTURE.md) |
| Final Validation Report | Workstream summary (`18.1–18.9`) and `24/24` gate status | [`docs/EVANTHEA_FINAL_VALIDATION_REPORT.md`](EVANTHEA_FINAL_VALIDATION_REPORT.md) |
| Limitations & Negative Results | Preserved negative/neutral findings & `LIM-01..LIM-07` | [`docs/EVANTHEA_LIMITATIONS_AND_FAILURES.md`](EVANTHEA_LIMITATIONS_AND_FAILURES.md) |
| Reproducibility Guide | Exact CLI commands and environment requirements | [`docs/EVANTHEA_REPRODUCIBILITY_GUIDE.md`](EVANTHEA_REPRODUCIBILITY_GUIDE.md) |
| Master Research Protocol | Frozen Phase 18 hypotheses, rules, and gate definitions | [`protocols/PHASE18_MASTER_PROTOCOL.md`](../protocols/PHASE18_MASTER_PROTOCOL.md) |
| Close-Out Checksum Manifest | `41` verified SHA-256 digests across `reports/phase18/` | [`reports/phase18/18_9_closeout/artifact_checksum_manifest.json`](../reports/phase18/18_9_closeout/artifact_checksum_manifest.json) |
| Claim-to-Evidence Registry | Quantitative classification of all `18` claims (`C01–C18`) | [`reports/phase18/18_8_synthesis/final_claim_register.csv`](../reports/phase18/18_8_synthesis/final_claim_register.csv) |

---

## 3. Documented Scientific Boundaries & Deferred Scope

- **Cross-Track HV Non-Comparability (`CF-01.1`)**: Tracks A/B and Baseline optimize supervised `TabularBootstrapSurrogate` scales; Track C optimizes `ZeroLabelPriorSurrogate` (uncalibrated prior scale), so raw surrogate `4D HV` is non-commensurable (`N/A` in `cross_target_generalization.csv`) and cross-regime comparison uses `Post-Hoc Measured Assay Mean` on the shared experimental scale.
- **Multiple-Testing Control (`CF-01.2`)**: All `24` $2 \times 2$ factorial interaction contrasts carry within-cell (`m=6`) and global (`m=24`) Holm-Bonferroni adjusted $p$-values in [`reports/phase18/18_4_ablations/interaction_matrix.csv`](../reports/phase18/18_4_ablations/interaction_matrix.csv).
- **Small-Sample FireProtDB Caution (`CF-01.4`)**: `FireProtDB_ddG_v2__P00648` ($n=28$ held-out) and `FireProtDB_ddG_v2__P01053` ($n=16$ held-out / $79$ total) exhibit wide Bonett–Wright 95% Spearman CIs (`P00648` Track C spans zero: `[-0.105, +0.601]`).
- **Calibration Under Shift (`LIM-02`, `LIM-CAL-SHIFT-01`)**: Dev-fitted conformal intervals degrade under target/endpoint shift (`2.5x` shift `PICP@90 = 0.258`).
- **OpenMM Langevin Non-Bitwise Drift (`LIM-06`)**: Uncached OpenMM `OpenCL` / multi-thread `CPU` MD trajectories vary across runs (`|ΔHV| = 0.062614` on uncached `GFP`); `setRandomNumberSeed(42)` and versioned Phase 15 MD reference ensembles (`reports/phase15/structure_cache/md_ensembles/`) guarantee bitwise parity.
- **Explicitly Deferred Out-of-Scope Additions**: Additional evolutionary optimizers, new RL architectures, extra PLM families, new structural prediction/memory/orchestration engines, RAG biological knowledge layers, experimental workflow DAGs, and mechanistic ODE hybrids are excluded from the Phases 1–18 computational freeze (`Phase 19+` candidates once wet-lab data exist).

---

## 4. EVANTHEA — Computational Completion and Freeze Declaration

> **Project**: Evolutionary Variant Analysis for Theoretical Protein Adaptation  
> **Completed scope**: Phases 1–18  
> **Final development branch**: `master`  
> **Next programme**: Phase 19 — Experimental Validation
>
> ### Computational Completion
> EVANTHEA has completed its computational research and engineering programme through Phase 18, covering predictive evaluation, leakage-resistant benchmarking, semantic evolutionary memory, multi-objective optimization, reinforcement-learning-based adaptive strategy selection, structural intelligence, uncertainty quantification, computational active learning, autonomous execution, robustness testing, cross-target generalization and independent computational reproduction.
>
> The completed system has been evaluated using documented experimental datasets, controlled computational benchmarks, subsystem ablations, statistical comparisons, scientific stress tests, fault-injection scenarios, resource profiling and clean-environment reproduction.
>
> All claims remain bounded by their associated datasets, experimental endpoints, validation regimes and documented limitations. Computational predictions and inferred structural properties are not treated as experimentally confirmed biological improvements.
>
> ### Freeze Boundary
> Following completion of the final computational consistency, artifact-integrity, regression and reproducibility checks, the existing computational architecture is accepted as the baseline for subsequent experimental research.
>
> No further major computational architecture expansion is planned within the Phase 1–18 programme. Future computational modifications will be limited to necessary corrections, reproducibility maintenance, security and dependency updates, and improvements directly justified by experimental evidence.
>
> ### Scientific Boundary
> No claim of improved real-world protein function, stability, expression or binding is made solely on the basis of computational benchmark performance.
>
> Wet-lab synthesis, experimental quality control, functional assays, measurement ingestion and experimentally informed evolutionary learning are reserved for Phase 19 and subsequent research.
>
> **EVANTHEA Phase 1–18: Computational Programme Complete.**
