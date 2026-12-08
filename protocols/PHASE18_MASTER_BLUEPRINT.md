# EVANTHEA — Phase 18 Master Technical Blueprint (`18.0–18.9`)

## 1. Validation Package Architecture (`src/evanthea/validation/`)

Phase 18 introduces an independent, read-mostly verification and validation layer (`src/evanthea/validation/`) sitting above `evanthea.workbench` and Phases 9–16 without altering domain search semantics:

```
src/evanthea/validation/
├── __init__.py                        # Public validation exports
├── validation_registry.py             # Loads frozen Phase 18 YAML manifests & tracks 24 acceptance gates
├── dataset_auditor.py                 # 18.1A: Verifies raw CSV/FASTA SHA-256, residue mapping & sign semantics
├── leakage_auditor.py                 # 18.1B: Verifies split disjointness, hindsight-free decisions & Track C zero-label isolation
├── structure_auditor.py               # 18.1C: Verifies PDB/AlphaFold SHA-256, QC status & UNAVAILABLE non-fabrication
├── model_auditor.py                   # 18.1D: Verifies dev-only training provenance of surrogates, RL policies & calibrators
├── provenance_auditor.py              # 18.1E: Wraps 12-dim ScientificProvenanceAuditor across historical & Phase 18 dossiers
├── artifact_auditor.py                # 18.1 Master coordinator generating reports/phase18/18_1_integrity/*
├── reproduction_engine.py             # 18.2: ReproductionSpecification & Phases 9–17 historical claim reproduction
├── generalization_engine.py           # 18.3: Cross-target & strict zero-label family-holdout engine (Tracks A, B, C)
├── ablation_engine.py                 # 18.4: Full-system F0..F8 ablations + 6 pairwise subsystem interactions
├── robustness_engine.py               # 18.5: 10 scientific stress tests + FI-12..FI-20 systems fault injections
├── resource_profiler.py               # 18.6: Scaling (pop 20/40/80, budget 180/360/720) & capability cost-benefit profiler
└── final_validation_orchestrator.py   # 18.8–18.9: Claim register synthesis, 24-gate evaluator & final artifact checksums
```

## 2. Workstream Execution Flow & Artifact Map

1. **`18.0` Protocol Freeze**: `protocols/PHASE18_*.{md,yaml}` + `configs/validation/*.yaml` committed on `master` prior to confirmatory execution.
2. **`18.1` Integrity Audit**: `scripts/phase18/run_integrity_audit.py` $\to$ `reports/phase18/18_1_integrity/{dataset_integrity.csv, leakage_audit.csv, structure_integrity.csv, model_artifact_audit.csv, PHASE18_1_FINAL_REPORT.md}`.
3. **`18.2` Historical Reproduction**: `scripts/phase18/run_reproduction.py` $\to$ `reports/phase18/18_2_reproduction/{reproduction_matrix.csv, reproduction_deviations.csv, historical_comparison.csv, PHASE18_2_REPRODUCTION_REPORT.md}`.
4. **`18.3` Generalization (Tracks A/B/C)**: `scripts/phase18/run_generalization.py` $\to$ `reports/phase18/18_3_generalization/{cross_target_generalization.csv, family_holdout_metrics.csv, endpoint_shift_metrics.csv, calibration_under_shift.csv, PHASE18_3_GENERALIZATION_REPORT.md}`.
5. **`18.4` Full-System Ablations & Interactions**: `scripts/phase18/run_ablations.py` $\to$ `reports/phase18/18_4_ablations/{ablation_matrix.csv, component_contributions.csv, interaction_matrix.csv, statistical_comparisons.csv, PHASE18_4_ABLATION_REPORT.md}`.
6. **`18.5` Scientific & Systems Robustness**: `scripts/phase18/run_robustness.py` $\to$ `reports/phase18/18_5_robustness/{scientific_robustness.csv, fault_injection.csv, recovery_validation.csv, failure_registry.csv, PHASE18_5_ROBUSTNESS_REPORT.md}`.
7. **`18.6` Efficiency & Scalability**: `scripts/phase18/run_efficiency.py` $\to$ `reports/phase18/18_6_efficiency/{resource_benchmark.csv, scaling_matrix.csv, compute_cost_analysis.csv, throughput_analysis.csv, PHASE18_6_EFFICIENCY_REPORT.md}`.
8. **`18.7` Clean-Environment Reproduction**: `scripts/phase18/run_clean_reproduction.py` (isolated temporary `git clone` with zero untracked caches) $\to$ `reports/phase18/18_7_clean_reproduction/{environment_manifest.json, dependency_lock_audit.md, artifact_hashes.json, reproduction_results.csv, PHASE18_7_REPRODUCTION_REPORT.md}`.
9. **`18.8–18.9` Scientific Synthesis, 24 Gates & Final Documentation**: `scripts/phase18/generate_final_report.py` $\to$ `reports/phase18/18_8_synthesis/*`, `reports/phase18/18_9_closeout/*`, and `docs/EVANTHEA_FINAL_*.md`.
