# Phase 18.7 Dependency & Environment Lock Audit

- **Git Commit Cloned**: `fd62b0236e5198716cf0ea56a9544494a250bfec`
- **Python**: `3.11.9` (`Windows-10-10.0.26300-SP0`)
- **PyTorch / CUDA**: `2.11.0+cu128` (`cuda_available=True`, `NVIDIA GeForce RTX 5050 Laptop GPU`)
- **Frozen Package Count (`pip freeze`)**: `68` packages recorded in [`environment_manifest.json`](environment_manifest.json).
- **Clean Clone Isolation**: Cloned via `git clone --no-hardlinks` into an isolated temp directory with `0` untracked files, `0` `.sqlite` stores, and `0` cached checkpoints; only immutable `data/raw/` linked.
- **OpenMM Deterministic Reference Note**: OpenMM `OpenCL`/`CPU` multi-thread Langevin integration is non-bitwise across fresh simulations (`max_diff=1.69 A` / `|ΔHV|=0.062614` on uncached `gpu_full`); `setRandomNumberSeed(42)` is enforced on all integrators and the 7 frozen Phase 15 MD reference ensembles (`reports/phase15/structure_cache/md_ensembles/`) are versioned in git.
