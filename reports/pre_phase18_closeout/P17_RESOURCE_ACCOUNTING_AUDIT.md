# Phase 17 Close-Out — Audit 6: Complete Hardware, Memory & Compute Resource Accounting

## 1. Summary Verdict: **PASS (All 13 Required Resource Metrics Recorded; Explicit Default Limits Enforced)**

- **Verified Default Config (`configs/workbench/default_experiment.yaml`)**: Enforces `require_explicit_resource_limits: true`, `max_compute_units: 2500.0`, `max_wall_time_sec: 600.0`, `max_memory_gb: 24.0`, `max_gpu_memory_gb: 8.0`.
- **Measured Reference Execution (`default_experiment.yaml`)**:
  - `unique_candidates`: `180` | `cache_hits`: `1` | `compute_units_total`: `1343.55`
  - `wall_time_sec`: `27.740s` | `cpu_time_sec`: `86.469s` | `gpu_time_sec`: `6.194s`
  - `embedding_time_sec`: `5.619s` | `structural_eval_time_sec`: `0.576s` | `model_loading_time_sec`: `0.000s`
  - `peak_ram_used_gb`: `20.483 GB` | `peak_gpu_vram_mb`: `729.57 MB` | `disk_consumed_mb`: `23.395 MB` | `cpu_fallback_events`: `0`
