# EVANTHEA — Reproducibility Guide (Phase 18 Verified)

## 1. Environment Requirements
- Python `3.11.9` (`pip install -e ".[dev]"`) — pinned dependency snapshot recorded in [`reports/phase18/18_7_clean_reproduction/environment_manifest.json`](../reports/phase18/18_7_clean_reproduction/environment_manifest.json).
- Hardware verified on 16-core CPU / 24.7 GB RAM / NVIDIA RTX 5050 (8.55 GB VRAM) with automatic `cpu_fallback` support.

## 2. Deterministic Re-Execution Commands
```powershell
# Phase 17 Close-Out Verification
.\.venv\Scripts\python.exe scripts/run_phase17_closeout_audits.py

# Phase 18 Independent Validation Modules
.\.venv\Scripts\python.exe scripts/phase18/run_integrity_audit.py
.\.venv\Scripts\python.exe scripts/phase18/run_reproduction.py
.\.venv\Scripts\python.exe scripts/phase18/run_generalization.py
.\.venv\Scripts\python.exe scripts/phase18/run_ablations.py
.\.venv\Scripts\python.exe scripts/phase18/run_robustness.py
.\.venv\Scripts\python.exe scripts/phase18/run_efficiency.py
.\.venv\Scripts\python.exe scripts/phase18/run_clean_reproduction.py
.\.venv\Scripts\python.exe scripts/phase18/generate_final_report.py

# Full Automated Pytest Regression Suite
.\.venv\Scripts\python.exe -m pytest tests/ -q
```
