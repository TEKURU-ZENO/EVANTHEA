"""Phase 18.1D Historical Benchmark Artifact, Model Training-Boundary & Close-Out Baseline Auditor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from evanthea.validation.validation_registry import file_sha256


REQUIRED_HISTORICAL_ARTIFACTS: tuple[tuple[str, str], ...] = (
    ("Phase 9.2", "reports/phase9_2/scientific_verification_report.md"),
    ("Phase 10", "reports/phase10/external_generalization_report.md"),
    ("Phase 11", "reports/phase11/phase11_final_report.md"),
    ("Phase 12", "reports/phase12/phase12_final_report.md"),
    ("Phase 13", "reports/phase13/phase13_final_report.md"),
    ("Phase 14", "reports/phase14/phase14_final_report.md"),
    ("Phase 15", "reports/phase15/phase15_final_report.md"),
    ("Phase 16", "reports/phase16/phase16_final_report.md"),
    ("Phase 17", "reports/phase17/phase17_final_report.md"),
    ("Phase 17 Close-Out", "reports/pre_phase18_closeout/P17_FINAL_CLOSEOUT_REPORT.md"),
    ("Phase 17 Close-Out Matrix", "reports/pre_phase18_closeout/recovery_integrity_matrix.csv"),
    ("Phase 18 Protocol", "protocols/PHASE18_MASTER_PROTOCOL.md"),
    ("Phase 18 Claim Register", "protocols/PHASE18_CLAIM_REGISTER.md"),
    ("Phase 18 Manifest", "protocols/PHASE18_VALIDATION_MANIFEST.yaml"),
)


class ModelAndArtifactAuditor:
    """Audits historical phase artifacts, protocol freeze files, and component training provenance."""

    def __init__(self, repo_root: Path = Path(".")) -> None:
        self.repo_root = Path(repo_root)

    def audit_all(self) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for phase_label, rel_path in REQUIRED_HISTORICAL_ARTIFACTS:
            p = self.repo_root / rel_path
            exists = p.is_file()
            size_bytes = p.stat().st_size if exists else 0
            sha = file_sha256(p) if exists else ""
            rows.append(
                {
                    "phase_or_scope": phase_label,
                    "artifact_path": rel_path,
                    "exists": exists,
                    "size_bytes": size_bytes,
                    "sha256_prefix": sha[:16],
                    "sha256_full": sha,
                    "integrity_passed": (exists and size_bytes > 64),
                }
            )
        return rows
