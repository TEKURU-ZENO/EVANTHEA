"""Unit tests for ProteinGymAdapter, FireProtDBAdapter, and BenchmarkDataset."""

from pathlib import Path
import pytest

from evanthea.benchmark.adapters import FireProtDBAdapter, ProteinGymAdapter
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.schemas import DatasetRegistryEntry, ScoreSemantics


def test_proteingym_adapter_loads_yap1_and_tem1_preserving_raw_scores():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    adapter = ProteinGymAdapter()

    yap1 = adapter.load(reg.get("YAP1_HUMAN_Araya_2012"))
    summary_y = yap1.validate()
    assert summary_y["total_records_incl_indexed_multis"] == 10075
    assert yap1.entry.status == "FROZEN_BENCHMARK_REFERENCE"
    # Verify raw score is preserved verbatim without forced global normalization
    assert any(v.raw_score is not None and v.normalized_score is None for v in yap1.records)

    tem1 = adapter.load(reg.get("BLAT_ECOLX_Firnberg_2014"))
    summary_t = tem1.validate()
    assert summary_t["order_distribution"] == {1: 4783}


def test_fireprotdb_adapter_separates_ddg_dtm_reconciles_coords_and_flags_conflicts(tmp_path):
    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT"
    csv_p = tmp_path / "mini_fireprot.csv"
    csv_p.write_text(
        "\n".join([
            "experiment_id,protein_name,uniprot_id,pdb_id,chain,position,wild_type,mutation,ddG,dTm,is_curated,type,derived_type,method,technique,pH,tm,publication_doi,sequence",
            f"1,ProtA,P11111,1AAA,A,3,K,E,-1.2,,True,,,DSC,CD,7.0,55.0,10.1/a,{wt}",
            f"2,ProtA,P11111,1AAA,A,3,K,E,1.4,,True,,,DSC,CD,7.0,55.0,10.1/b,{wt}",
            f"3,ProtA,P11111,1AAA,A,8,F,L,-0.8,,False,,,Auto,Auto,7.0,55.0,10.1/c,{wt}",
            f"4,ProtA,P11111,1AAA,A,8,F,L,,4.5,True,,,CD,CD,7.0,55.0,10.1/d,{wt}",
            f"5,ProtA,P11111,1AAA,A,8,A,L,,2.0,True,,,CD,CD,7.0,55.0,10.1/e,{wt}",
        ]),
        encoding="utf-8",
    )

    common = dict(
        version="2.0",
        source_family="fireprotdb",
        protein_name="ProtA",
        leakage_group="fireprot_test",
        raw_data_path=str(csv_p),
        publication="Test",
        dataset_url="https://example.org",
        license="MIT",
        assay_name="Stability",
        mutation_notation="uniprot_wt_position_mut_reconciled",
        coordinate_mapping="per_uniprot_sequence_1based",
        replicate_policy="median_by_canonical_mutation",
        validation_policy={"require_curated_only": True, "conflict_spread_threshold": 1.5, "flag_sign_conflicts": True},
        supported_split_protocols=["random", "position_held_out"],
    )
    ddg_entry = DatasetRegistryEntry(
        dataset_id="FP_DDG_TEST",
        benchmark_role="stability_ddg",
        score_semantics=ScoreSemantics(
            score_column="ddG",
            property_name="thermodynamic_stability_ddg",
            units="kcal/mol",
            direction="lower_is_better",
            sign_convention="ddg_negative_stabilizing",
            optimization_transform="negate",
        ),
        **common,
    )
    dtm_entry = DatasetRegistryEntry(
        dataset_id="FP_DTM_TEST",
        benchmark_role="stability_dtm",
        score_semantics=ScoreSemantics(
            score_column="dTm",
            property_name="thermal_stability_dtm",
            units="celsius",
            direction="higher_is_better",
            sign_convention="dtm_positive_stabilizing",
            optimization_transform="identity",
        ),
        **common,
    )

    adapter = FireProtDBAdapter()
    ds_ddg, rep_ddg, _, _, _, excl_ddg = adapter.load_with_qualification(ddg_entry, repo_root=Path("/"))
    assert rep_ddg.endpoint == "ddG"
    assert len(ds_ddg.records) == 1
    # Raw physical ddG preserved verbatim (median of -1.2 and 1.4 = 0.1, NOT negated!)
    assert ds_ddg.records[0].raw_score == pytest.approx(0.1, abs=1e-6)
    assert ds_ddg.records[0].metadata["has_measurement_conflict"] is True
    assert ds_ddg.records[0].metadata["tm_baseline_C"] == pytest.approx(55.0)
    assert any(e["reason"] == "uncurated_excluded_under_strict_policy" for e in excl_ddg)

    ds_dtm, rep_dtm, _, _, _, excl_dtm = adapter.load_with_qualification(dtm_entry, repo_root=Path("/"))
    assert rep_dtm.endpoint == "dTm"
    assert len(ds_dtm.records) == 1
    assert ds_dtm.records[0].raw_score == pytest.approx(4.5, abs=1e-6)
    assert any("coordinate_or_residue_mismatch" in e["reason"] for e in excl_dtm)
