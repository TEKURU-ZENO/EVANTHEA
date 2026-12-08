# Pre-Phase 17 Compute & Infrastructure Readiness Report (`P17-F`)

**Host Hardware Verified**:
- **CPU / OS**: Windows-10 (`26300`), `16` logical CPUs, Python `3.11.9`
- **Memory & Storage**: `24.72 GB` total RAM (`0.57–2.42 GB` available during active Python sessions), `241.07 GB` free disk (`1022.93 GB` total)
- **GPU**: `NVIDIA GeForce RTX 5050 Laptop GPU` (`8.55 GB` VRAM, PyTorch `2.11.0+cu128` CUDA enabled)
- **Molecular Mechanics**: OpenMM `8.6.1` platforms `['Reference', 'CPU', 'OpenCL']` (`OpenCL` is GPU backend; no OpenMM `CUDA` binary platform installed)
- **Absent Optional Packages**: `faiss`, `statsmodels`, `psutil` are not installed; fallbacks (exact NumPy vector search, `scipy.stats`, `ctypes.windll.kernel32.GlobalMemoryStatusEx`) are active and verified.

## Empirical Compute Timings
1. **Target & Structure Init**: `GFP` (`6.17s`), `GB1` (`12.57s`), `YAP1` (`1.30s`).
2. **ESM-2 `150M` (`facebook/esm2_t30_150M_UR50D`) Masked Marginals (4 positions on `YAP1`)**:
   - `CUDA` (`bfloat16`): `2.10s` model load + `0.38s` inference (`361.94 MB` peak VRAM, `8.4x` faster per-batch than CPU).
   - `CPU` (`float32` fallback): `0.12s` model load + `3.20s` inference (`0.0 MB` VRAM).
3. **Closed-Loop Per-Episode Cost (`N_eval = 180`)**: `0.90–1.81s` (Phase 13/14 sequence-only) vs `2.69–3.77s` (Phase 15+16 SI+UCAL).
4. **Enforced Workbench Limits**: Stored in [`configs/workbench/RESOURCE_LIMITS.yaml`](../../configs/workbench/RESOURCE_LIMITS.yaml) and [`configs/workbench/EXECUTION_PROFILES.yaml`](../../configs/workbench/EXECUTION_PROFILES.yaml) (`max_worker_processes = 1`, explicit GC cleanup, GPU->CPU fallback on CUDA OOM).
