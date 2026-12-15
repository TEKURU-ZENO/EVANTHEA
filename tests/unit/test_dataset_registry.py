"""Unit tests for Phase 11.0 unified DatasetRegistry loading, SHA-256 verification, and CSV schemas."""

from pathlib import Path
import pytest

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry


def test_dataset_registry_loads_all_five_families_and_verifies_real_files():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    expected_ids = {
        "GFP_AEQVI_Sarkisyan_2016",
        "SPG1_STRSG_Olson_2014",
        "YAP1_HUMAN_Araya_2012",
        "BLAT_ECOLX_Firnberg_2014",
        "P53_HUMAN_Giacomelli_NULL_Nutlin_2018",
        "FireProtDB_ddG_v2",
        "FireProtDB_dTm_v2",
    }
    assert set(reg.list_ids()) == expected_ids

    # Verify YAP1 is strictly frozen reference and TEM-1 does not advertise mutation_order
    yap1 = reg.get("YAP1_HUMAN_Araya_2012")
    assert yap1.status == "FROZEN_BENCHMARK_REFERENCE"
    assert yap1.benchmark_role == "frozen_phase10_reference"

    tem1 = reg.get("BLAT_ECOLX_Firnberg_2014")
    assert "mutation_order" not in tem1.supported_split_protocols

    # Verify separate FireProtDB endpoints and real column mappings (tm, is_curated, derived_type)
    ddg = reg.get("FireProtDB_ddG_v2")
    dtm = reg.get("FireProtDB_dTm_v2")
    assert ddg.score_semantics.sign_convention == "ddg_negative_stabilizing"
    assert dtm.score_semantics.direction == "higher_is_better"
    assert ddg.column_mapping["tm"] == "tm"
    assert ddg.column_mapping["is_curated"] == "is_curated"
    assert ddg.column_mapping["derived_type"] == "derived_type"

    # Verify real raw CSV SHA-256 checksums, FASTA sequence SHA-256, and CSV header columns
    reports = reg.verify_files_and_checksums(repo_root=Path("."), verify_csv_columns=True)
    assert len(reports) == 7
    assert all(r["raw_csv_sha256_verified"] for r in reports)
    assert all(r["fasta_sha256_verified"] for r in reports)
    assert all(r["csv_columns_verified"] for r in reports)

    summary = reg.summary_rows()
    assert len(summary) == 7


def test_dataset_registry_rejects_missing_mapped_column(tmp_path):
    csv_p = tmp_path / "dummy.csv"
    csv_p.write_text("mutant,DMS_score\nA1C,1.0\n", encoding="utf-8")

    ds_yaml = tmp_path / "ds.yaml"
    ds_yaml.write_text(
        "\n".join([
            'dataset_id: "TEST_DS"',
            'version: "1.0"',
            'source_family: "proteingym"',
            'benchmark_role: "independent_dms"',
            'protein_name: "Test"',
            'leakage_group: "test_group"',
            f'raw_data_path: "{csv_p.as_posix()}"',
            'publication: "Test"',
            'dataset_url: "https://example.org"',
            'license: "MIT"',
            'assay_name: "Test"',
            'column_mapping:',
            '  mutant: "mutant"',
            '  score: "DMS_score"',
            '  missing_col: "nonexistent_col"',
            'mutation_notation: "HGVS"',
            'coordinate_mapping: "1based"',
            'score_semantics:',
            '  score_column: "DMS_score"',
            '  property_name: "activity"',
            '  units: "ratio"',
            '  direction: "higher_is_better"',
            'replicate_policy: "mean_by_canonical_mutation"',
            'supported_split_protocols: ["random"]',
        ]),
        encoding="utf-8",
    )
    reg_yaml = tmp_path / "registry.yaml"
    reg_yaml.write_text('registry_version: "1.0"\ndataset_files: ["ds.yaml"]\n', encoding="utf-8")

    reg = DatasetRegistry.load(reg_yaml)
    with pytest.raises(ValueError, match="missing mapped columns"):
        reg.verify_files_and_checksums(repo_root=Path("/"), verify_csv_columns=True)
