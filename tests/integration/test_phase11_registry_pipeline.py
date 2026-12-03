"""Integration test verifying the Phase 11 registry & qualification deliverables."""

from pathlib import Path
import json

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry


def test_phase11_registry_and_fireprotdb_qualification_artifacts():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    checks = reg.verify_files_and_checksums(repo_root=Path("."), verify_csv_columns=True)
    assert len(checks) == 6
    assert all(c["raw_csv_sha256_verified"] and c["csv_columns_verified"] for c in checks)

    fp_dir = Path("reports/phase11/fireprotdb")
    for fname in [
        "source_audit.json",
        "sequence_mapping_audit.json",
        "ddg_qualification.json",
        "dtm_qualification.json",
        "qualified_targets.csv",
        "excluded_records.csv",
    ]:
        assert (fp_dir / fname).is_file(), f"Missing FireProtDB deliverable: {fname}"

    ddg_q = json.loads((fp_dir / "ddg_qualification.json").read_text(encoding="utf-8"))
    dtm_q = json.loads((fp_dir / "dtm_qualification.json").read_text(encoding="utf-8"))
    assert ddg_q["endpoint"] == "ddG"
    assert dtm_q["endpoint"] == "dTm"
    assert ddg_q["sign_convention"] == "ddg_negative_stabilizing"
    assert dtm_q["sign_convention"] == "dtm_positive_stabilizing"
    assert ddg_q["qualified_proteins_count"] >= 5
    assert dtm_q["qualified_proteins_count"] >= 4
