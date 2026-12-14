"""Phase 18.1 Master Artifact, Dataset, Leakage, Structure & Provenance Integrity Coordinator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from evanthea.validation.dataset_auditor import DatasetIntegrityAuditor
from evanthea.validation.leakage_auditor import LeakageIntegrityAuditor
from evanthea.validation.model_auditor import ModelAndArtifactAuditor
from evanthea.validation.structure_auditor import StructureIntegrityAuditor
from evanthea.validation.validation_registry import ValidationRegistry, write_csv_rows


class MasterArtifactIntegrityAuditor:
    """Runs Phase 18.1A–18.1E integrity verification and writes reports/phase18/18_1_integrity/*."""

    def __init__(self, repo_root: Path = Path(".")) -> None:
        self.repo_root = Path(repo_root)
        self.registry = ValidationRegistry(self.repo_root)

    def run_and_export(self, out_dir: Path = Path("reports/phase18/18_1_integrity")) -> Dict[str, Any]:
        target_dir = self.repo_root / out_dir
        target_dir.mkdir(parents=True, exist_ok=True)

        ds_rows = DatasetIntegrityAuditor(self.repo_root).audit_all()
        lk_rows = LeakageIntegrityAuditor(self.repo_root).audit_all()
        st_rows = StructureIntegrityAuditor(self.repo_root).audit_all()
        md_rows = ModelAndArtifactAuditor(self.repo_root).audit_all()

        write_csv_rows(target_dir / "dataset_integrity.csv", ds_rows)
        write_csv_rows(target_dir / "leakage_audit.csv", lk_rows)
        write_csv_rows(target_dir / "structure_integrity.csv", st_rows)
        write_csv_rows(target_dir / "model_artifact_audit.csv", md_rows)

        ds_ok = all(bool(r["integrity_passed"]) for r in ds_rows)
        lk_ok = all(bool(r["leakage_free"]) for r in lk_rows)
        st_ok = all(bool(r["integrity_passed"]) for r in st_rows)
        md_ok = all(bool(r["integrity_passed"]) for r in md_rows)
        all_passed = ds_ok and lk_ok and st_ok and md_ok

        manifest_hashes = self.registry.compute_manifest_checksums()
        lines = [
            "# Phase 18.1 Final Report: Artifact, Dataset, Split-Leakage & Structural Evidence Integrity",
            "",
            f"## 1. Overall Integrity Verdict: **{'PASS' if all_passed else 'FAIL'}**",
            "",
            f"- **Datasets Verified (`18.1A`)**: `{sum(1 for r in ds_rows if r['integrity_passed'])}/{len(ds_rows)}` passed SHA-256 CSV/FASTA, residue-mapping, and score-sign checks ([`dataset_integrity.csv`](dataset_integrity.csv)).",
            f"- **Split & Hindsight Leakage Checks (`18.1B`)**: `{sum(1 for r in lk_rows if r['leakage_free'])}/{len(lk_rows)}` passed zero-overlap, unmeasured-None, calibration-isolation, and target-role lock checks ([`leakage_audit.csv`](leakage_audit.csv)).",
            f"- **3D Structure & Non-Fabrication Checks (`18.1C`)**: `{sum(1 for r in st_rows if r['integrity_passed'])}/{len(st_rows)}` passed PDB/AFDB SHA-256 and `UNAVAILABLE` missingness honesty checks (`P53` and `CI-2` confirmed `UNAVAILABLE`/`None`) ([`structure_integrity.csv`](structure_integrity.csv)).",
            f"- **Historical & Protocol Artifact Checks (`18.1D`)**: `{sum(1 for r in md_rows if r['integrity_passed'])}/{len(md_rows)}` verified present and non-empty ([`model_artifact_audit.csv`](model_artifact_audit.csv)).",
            "",
            "## 2. Frozen Phase 18.0 Protocol & Manifest SHA-256 Digest Table",
            "",
            "| Frozen Protocol / Manifest File | SHA-256 Digest |",
            "|---|---|",
        ]
        for f_rel, f_sha in sorted(manifest_hashes.items()):
            lines.append(f"| `{f_rel}` | `{f_sha}` |")

        (target_dir / "PHASE18_1_FINAL_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {
            "all_passed": all_passed,
            "datasets_passed": ds_ok,
            "leakage_passed": lk_ok,
            "structures_passed": st_ok,
            "artifacts_passed": md_ok,
            "dataset_count": len(ds_rows),
            "leakage_checks_count": len(lk_rows),
            "structure_checks_count": len(st_rows),
            "artifact_checks_count": len(md_rows),
        }
