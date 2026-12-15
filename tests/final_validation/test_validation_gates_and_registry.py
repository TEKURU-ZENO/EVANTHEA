"""Phase 18 Final Validation Tests: Frozen Manifest Registry, Critical Gate Non-Waiver & Dataset Integrity."""

from __future__ import annotations

import pytest

from evanthea.validation import (
    AcceptanceGateRecord,
    DatasetIntegrityAuditor,
    ModelAndArtifactAuditor,
    ValidationRegistry,
)


def test_frozen_phase18_manifests_and_checksums() -> None:
    reg = ValidationRegistry()
    master = reg.load_master_manifest()
    assert master["frozen_prior_to_confirmatory_runs"] is True
    assert master["wet_lab_scope_excluded"] is True
    assert master["claims_registered_count"] == 18
    assert master["acceptance_gates_count"] == 24
    checksums = reg.compute_manifest_checksums()
    assert len(checksums) >= 11
    assert all(len(v) == 64 for v in checksums.values())


def test_critical_gate_cannot_be_waived_with_limitations() -> None:
    with pytest.raises(ValueError, match="cannot use ACCEPTED_WITH_LIMITATIONS"):
        AcceptanceGateRecord(
            gate_id="G03",
            category="Integrity",
            title="Leakage gate",
            is_critical=True,
            status="ACCEPTED_WITH_LIMITATIONS",
            evidence_artifact="reports/phase18/18_1_integrity/leakage_audit.csv",
            summary="Attempted waiver must raise",
        )
    # Non-critical gate MAY use ACCEPTED_WITH_LIMITATIONS
    g15 = AcceptanceGateRecord(
        gate_id="G15",
        category="Generalization",
        title="Shift calibration",
        is_critical=False,
        status="ACCEPTED_WITH_LIMITATIONS",
        evidence_artifact="reports/phase18/18_3_generalization/calibration_under_shift.csv",
        summary="Documented coverage shift under endpoint scaling",
    )
    assert g15.status == "ACCEPTED_WITH_LIMITATIONS"


def test_dataset_and_historical_artifact_auditors() -> None:
    ds_rows = DatasetIntegrityAuditor().audit_all()
    assert len(ds_rows) == 8
    assert all(r["integrity_passed"] for r in ds_rows)
    art_rows = ModelAndArtifactAuditor().audit_all()
    assert len(art_rows) >= 14
    assert all(r["integrity_passed"] for r in art_rows)


def test_artifact_checksum_manifest_matches_all_disk_files() -> None:
    import json
    from pathlib import Path
    from evanthea.validation.validation_registry import file_sha256

    manifest_path = Path("reports/phase18/18_9_closeout/artifact_checksum_manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert len(manifest) >= 40
    mismatches = [
        rel for rel, expected in manifest.items()
        if not Path(rel).is_file() or file_sha256(Path(rel)) != expected
    ]
    assert mismatches == []
