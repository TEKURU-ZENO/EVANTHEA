"""Unit tests for Phase 11.0 benchmark schemas and protocol-specific leakage contracts."""

import pytest

from evanthea.benchmark.schemas import (
    BenchmarkMetricRecord,
    BenchmarkSplitManifest,
    DatasetRegistryEntry,
    ScoreSemantics,
    SearchBenchmarkRecord,
)


def test_score_semantics_sign_convention_guards():
    valid_ddg = ScoreSemantics(
        score_column="ddG",
        property_name="thermodynamic_stability_ddg",
        units="kcal/mol",
        direction="lower_is_better",
        sign_convention="ddg_negative_stabilizing",
        optimization_transform="negate",
    )
    assert valid_ddg.optimization_transform == "negate"

    with pytest.raises(ValueError, match="lower_is_better"):
        ScoreSemantics(
            score_column="ddG",
            property_name="thermodynamic_stability_ddg",
            units="kcal/mol",
            direction="higher_is_better",
            sign_convention="ddg_negative_stabilizing",
            optimization_transform="negate",
        )

    with pytest.raises(ValueError, match="negate"):
        ScoreSemantics(
            score_column="ddG",
            property_name="thermodynamic_stability_ddg",
            units="kcal/mol",
            direction="lower_is_better",
            sign_convention="ddg_negative_stabilizing",
            optimization_transform="identity",
        )


def test_yap1_and_fireprot_endpoint_separation_contracts():
    base_kwargs = dict(
        dataset_id="YAP1_HUMAN_Araya_2012",
        version="1.0",
        source_family="proteingym",
        benchmark_role="established_dms",  # Invalid for YAP1 after Phase 10
        protein_name="YAP1",
        leakage_group="ww_domain",
        raw_data_path="data/raw/proteingym/YAP1_HUMAN_Araya_2012.csv",
        publication="Araya 2012",
        dataset_url="https://example.org",
        license="MIT",
        assay_name="WW binding",
        mutation_notation="HGVS",
        coordinate_mapping="1based",
        score_semantics=ScoreSemantics(
            score_column="DMS_score",
            property_name="binding_activity",
            units="enrichment_ratio",
            direction="higher_is_better",
        ),
        replicate_policy="mean_by_canonical_mutation",
        supported_split_protocols=["mutation_order"],
        status="ACTIVE",
    )
    with pytest.raises(ValueError, match="FROZEN_BENCHMARK_REFERENCE"):
        DatasetRegistryEntry(**base_kwargs)

    # FireProtDB must not mix stability_dtm with ddG score_column
    with pytest.raises(ValueError, match="score_column='dTm'"):
        DatasetRegistryEntry(
            **{
                **base_kwargs,
                "dataset_id": "FireProtDB_mixed",
                "source_family": "fireprotdb",
                "benchmark_role": "stability_dtm",
                "status": "ACTIVE",
                "score_semantics": ScoreSemantics(
                    score_column="ddG",
                    property_name="thermal_stability_dtm",
                    units="celsius",
                    direction="higher_is_better",
                ),
            }
        )


def test_protocol_specific_split_leakage_validation():
    # mutation_order passes without requiring position_overlap=0 or family_overlap=0
    m_order = BenchmarkSplitManifest(
        dataset_id="YAP1_HUMAN_Araya_2012",
        protocol="mutation_order",
        research_question="Single-to-double extrapolation",
        train_order=[1],
        validation_order=[1],
        test_order=[2],
        seed=42,
        dataset_sha256="abc",
        train_ids_sha256="t1",
        validation_ids_sha256="v1",
        test_ids_sha256="te1",
        train_variant_ids=["A1C"],
        validation_variant_ids=["A1D"],
        test_variant_ids=["A1C:G2D"],
        leakage_verification={
            "train_val_hash_overlap": 0,
            "train_test_hash_overlap": 0,
            "val_test_hash_overlap": 0,
            "order_boundary_overlap": 0,
        },
    )
    assert m_order.protocol == "mutation_order"

    # position_held_out fails if position_overlap != 0
    with pytest.raises(ValueError, match="zero-leakage verification"):
        BenchmarkSplitManifest(
            dataset_id="GFP",
            protocol="position_held_out",
            research_question="Unseen positions",
            seed=42,
            dataset_sha256="abc",
            train_ids_sha256="t1",
            validation_ids_sha256="v1",
            test_ids_sha256="te1",
            train_variant_ids=["A1C"],
            validation_variant_ids=["G2D"],
            test_variant_ids=["A1E"],
            leakage_verification={
                "train_val_hash_overlap": 0,
                "train_test_hash_overlap": 0,
                "val_test_hash_overlap": 0,
                "position_overlap": 1,
            },
        )

    # family_held_out fails if family_overlap key missing
    with pytest.raises(ValueError, match="missing leakage checks"):
        BenchmarkSplitManifest(
            dataset_id="FireProtDB_ddG_v2",
            protocol="family_held_out",
            research_question="Cross-family",
            seed=42,
            dataset_sha256="abc",
            train_ids_sha256="t1",
            validation_ids_sha256="v1",
            test_ids_sha256="te1",
            train_variant_ids=["P1"],
            validation_variant_ids=["P2"],
            test_variant_ids=["P3"],
            leakage_verification={
                "train_val_hash_overlap": 0,
                "train_test_hash_overlap": 0,
                "val_test_hash_overlap": 0,
            },
        )


def test_metric_and_search_records_unsupported_status():
    m = BenchmarkMetricRecord(
        dataset_id="BLAT_ECOLX_Firnberg_2014",
        assay_property="antibiotic_resistance",
        protocol="mutation_order",
        seed=42,
        model_name="AdditiveSingleMutant",
        model_category="statistical",
        status="UNSUPPORTED",
        unsupported_reason="TEM-1 dataset contains only order=1 single mutants.",
        coverage=0.0,
    )
    assert m.status == "UNSUPPORTED"

    s = SearchBenchmarkRecord(
        dataset_id="BLAT_ECOLX_Firnberg_2014",
        experiment_type="blind_library_screening",
        surrogate_name="TabularBootstrapSurrogate",
        algorithm="adaptive_closed_loop",
        enable_memory=True,
        status="UNSUPPORTED",
        unsupported_reason="No multi-mutant combinatorial search space.",
    )
    assert s.status == "UNSUPPORTED"
