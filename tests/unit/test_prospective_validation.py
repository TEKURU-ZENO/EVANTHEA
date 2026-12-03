"""Unit and end-to-end tests for Phase 9.3 prospective validation, blinding, unblinding, and round-2 loop."""

import csv
import numpy as np
import pytest

from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.prospective import (
    FORBIDDEN_OPERATOR_FIELDS,
    Phase93ProtocolSpec,
    build_round2_versioned_dataset_and_retrain,
    create_untouched_external_target_lock,
    evaluate_phase93_endpoints,
    evaluate_untouched_external_target,
    export_blinded_operator_csv,
    freeze_prospective_manifest,
    generate_blinded_plate_package,
    ingest_and_unblind_assay_results,
)
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash, parse_mutation_string
from evanthea.verification import ExactMatchExperimentalEvaluator


WT_SEQ = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSY"


def _build_fixture_inputs():
    protocol = Phase93ProtocolSpec(replicates_per_variant=3, wt_replicates=4, blinding_seed=12345).with_computed_hash()
    mut_train = parse_mutation_string("K3E")
    train_var = VariantRecord(
        variant_id="GFP_K3E",
        protein_id="GFP",
        mutations=mut_train,
        mutated_sequence=apply_mutations(WT_SEQ, mut_train),
        raw_score=3.8,
        num_mutations=1,
    )
    full_eval = ExactMatchExperimentalEvaluator(dataset_id="TEST_GFP", experimental_records=[train_var])

    shortlist_rows = [
        {
            "protein_id": "GFP",
            "mutation_string": "K3E:G10A",
            "predicted_fitness": 4.25,
            "epistemic_uncertainty": 0.12,
            "uncertainty_adjusted_fitness": 4.20,
            "esm2_masked_conditional_llr": 1.1,
            "discovering_algorithms": "adaptive_closed_loop",
            "discovery_count_across_runs": 10,
        },
        {
            "protein_id": "GFP",
            "mutation_string": "F8L:G10A",
            "predicted_fitness": 3.40,
            "epistemic_uncertainty": 0.35,
            "uncertainty_adjusted_fitness": 3.28,
            "esm2_masked_conditional_llr": -0.4,
            "discovering_algorithms": "adaptive_closed_loop",
            "discovery_count_across_runs": 5,
        },
        {
            "protein_id": "GFP",
            "mutation_string": "K3E:T9S",
            "predicted_fitness": 4.05,
            "epistemic_uncertainty": 0.18,
            "uncertainty_adjusted_fitness": 3.99,
            "esm2_masked_conditional_llr": 0.8,
            "discovering_algorithms": "adaptive_closed_loop",
            "discovery_count_across_runs": 7,
        },
    ]
    controls = [
        {"protein_id": "GFP", "role": "wildtype_control", "mutation_string": "WT"},
        {"protein_id": "GFP", "role": "positive_control", "mutation_string": "K3E", "prior_known_fitness": 3.8},
        {"protein_id": "GFP", "role": "negative_control", "mutation_string": "G10D", "prior_known_fitness": 1.2},
        {
            "protein_id": "GFP",
            "role": "single_mutant_constituent_control",
            "mutation_string": "F8L",
            "prior_known_fitness": 3.5,
        },
    ]
    return protocol, full_eval, shortlist_rows, controls


def test_freeze_rejects_already_measured_candidate():
    protocol, full_eval, shortlist_rows, controls = _build_fixture_inputs()
    leaked_row = dict(shortlist_rows[0], mutation_string="K3E")
    with pytest.raises(ValueError, match="already exists in dataset"):
        freeze_prospective_manifest(
            protocol=protocol,
            wildtype_sequences={"GFP": WT_SEQ},
            source_dataset_ids={"GFP": "TEST_GFP"},
            shortlist_rows=[leaked_row],
            control_specs=controls,
            full_evaluators={"GFP": full_eval},
        )


def test_blinding_isolation_unblinding_and_three_endpoints(tmp_path):
    protocol, full_eval, shortlist_rows, controls = _build_fixture_inputs()
    manifest = freeze_prospective_manifest(
        protocol=protocol,
        wildtype_sequences={"GFP": WT_SEQ},
        source_dataset_ids={"GFP": "TEST_GFP"},
        shortlist_rows=shortlist_rows,
        control_specs=controls,
        full_evaluators={"GFP": full_eval},
    )
    manifest.verify_integrity()

    op_sheet, key = generate_blinded_plate_package(manifest, protocol)
    key.verify_integrity()

    op_csv = export_blinded_operator_csv(op_sheet, tmp_path / "operator_plate.csv")
    csv_text = op_csv.read_text(encoding="utf-8")
    op_json_text = op_sheet.model_dump_json()

    # Verify algorithm-agnostic blinding: no algorithm, rank, predictions, roles, or mutation strings exposed
    with open(op_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert FORBIDDEN_OPERATOR_FIELDS.isdisjoint(set(reader.fieldnames or []))
        rows = list(reader)

    for forbidden_tok in [
        "adaptive_closed_loop",
        "K3E:G10A",
        "prospective_candidate",
        "wildtype_control",
        "4.25",
        "selection_rationale",
    ]:
        assert forbidden_tok not in csv_text
        assert forbidden_tok not in op_json_text

    # Simulate operator entering raw replicate assay measurements blindly
    key_lookup = {m.blind_sample_id: m for m in key.mappings}
    rng = np.random.default_rng(99)
    true_means = {
        "WT": 3.55,
        "K3E": 3.80,
        "G10D": 1.25,
        "F8L": 3.50,
        "K3E:G10A": 4.30,
        "K3E:T9S": 4.02,
        "F8L:G10A": 3.30,
    }
    filled_csv = tmp_path / "completed_assay.csv"
    with open(filled_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for idx, r in enumerate(rows):
            m_str = key_lookup[r["blind_sample_id"]].mutation_string
            if idx == 0 and m_str != "WT":
                # Simulate 1 failed QC well to ensure QC filtering works
                r["measured_value"] = "999.0"
                r["assay_qc_pass"] = "false"
                r["operator_notes"] = "bubble_in_well"
            else:
                r["measured_value"] = f"{true_means[m_str] + float(rng.normal(0.0, 0.03)):.5f}"
                r["assay_qc_pass"] = "true"
                r["operator_notes"] = "ok"
            writer.writerow(r)

    unblinded = ingest_and_unblind_assay_results(filled_csv, manifest=manifest, blinding_key=key)
    assert unblinded.total_expected_wells == len(rows)
    assert unblinded.missing_or_failed_wells in {0, 1}

    report = evaluate_phase93_endpoints(unblinded, alpha=0.05)
    ep1 = report.endpoint_1_prospective_validation[0]
    ep2 = report.endpoint_2_experimental_improvement[0]

    # Endpoint 1 checks only the 3 prospective candidates (excludes 4 control entries)
    assert ep1.n_candidates == 3
    assert ep1.spearman_rho == pytest.approx(1.0, abs=1e-6)
    assert ep1.mae is not None and ep1.mae < 0.2

    # Endpoint 2 checks improvement over WT and single-mutant controls
    assert ep2.n_prospective_evaluated == 3
    assert ep2.wt_mean == pytest.approx(3.55, abs=0.08)
    assert ep2.control_dynamic_range is not None and ep2.control_dynamic_range > 2.0
    assert ep2.n_beating_wt_mean == 2
    assert ep2.n_significantly_beating_wt == 2
    assert ep2.n_beating_best_single_control >= 1

    # Tamper detection check
    tampered_manifest = manifest.model_copy(update={"manifest_version": "tampered"})
    with pytest.raises(ValueError, match="integrity failed"):
        tampered_manifest.verify_integrity()

    # Round-2 dataset versioning & retraining on untouched holdout
    protein = ProteinRecord(id="GFP", name="GFP", wildtype_sequence=WT_SEQ, length=len(WT_SEQ))
    v1_train = [
        VariantRecord(
            variant_id=f"S_{m}",
            protein_id="GFP",
            mutations=parse_mutation_string(m),
            mutated_sequence=apply_mutations(WT_SEQ, parse_mutation_string(m)),
            raw_score=sc,
            num_mutations=1,
        )
        for m, sc in [("K3E", 3.8), ("F8L", 3.5), ("G10A", 3.4), ("T9S", 3.6), ("G10D", 1.2)]
    ]
    holdout_mut = parse_mutation_string("K3E:F8L")
    holdout = [
        VariantRecord(
            variant_id="H_1",
            protein_id="GFP",
            mutations=holdout_mut,
            mutated_sequence=apply_mutations(WT_SEQ, holdout_mut),
            raw_score=3.95,
            num_mutations=2,
        ),
        VariantRecord(
            variant_id="H_2",
            protein_id="GFP",
            mutations=parse_mutation_string("G10D:T9S"),
            mutated_sequence=apply_mutations(WT_SEQ, parse_mutation_string("G10D:T9S")),
            raw_score=1.45,
            num_mutations=2,
        ),
    ]
    r2 = build_round2_versioned_dataset_and_retrain(
        protein=protein,
        v1_train_variants=v1_train[:4],
        v1_val_variants=v1_train[4:],
        unblinded=unblinded,
        untouched_holdout_variants=holdout,
        parent_dataset_id="TEST_GFP",
        parent_version_sha256="abc123",
    )
    assert r2.manifest.n_round1_added_records == 3
    assert r2.manifest.leakage_hash_overlap == 0
    assert r2.manifest.round2_dataset_sha256 != ""


def test_external_target_lock_blocks_touched_datasets_and_replicates_untouched():
    with pytest.raises(ValueError, match="Cannot lock"):
        create_untouched_external_target_lock(dataset_id="GFP_AEQVI_Sarkisyan_2016")
    with pytest.raises(ValueError, match="Cannot lock"):
        create_untouched_external_target_lock(dataset_id="BLAT_ECOLX_Firnberg_2014")

    lock = create_untouched_external_target_lock()
    assert lock.status == "RESERVED_UNTOUCHED"

    protein = ProteinRecord(id="YAP1", name="YAP1", wildtype_sequence=WT_SEQ, length=len(WT_SEQ))
    train_s = [
        VariantRecord(
            variant_id=f"Y_{m}",
            protein_id="YAP1",
            mutations=parse_mutation_string(m),
            mutated_sequence=apply_mutations(WT_SEQ, parse_mutation_string(m)),
            raw_score=sc,
            num_mutations=1,
        )
        for m, sc in [("K3E", 1.2), ("F8L", 0.5), ("G10A", -0.8), ("T9S", 0.9), ("G10D", -1.4)]
    ]
    blind_m = [
        VariantRecord(
            variant_id=f"YM_{m}",
            protein_id="YAP1",
            mutations=parse_mutation_string(m),
            mutated_sequence=apply_mutations(WT_SEQ, parse_mutation_string(m)),
            raw_score=sc,
            num_mutations=2,
        )
        for m, sc in [("K3E:T9S", 1.6), ("K3E:F8L", 1.3), ("F8L:G10A", -0.2), ("F8L:G10D", -1.1)]
    ]
    from evanthea.prospective import compute_canonical_sha256

    rep, updated_lock = evaluate_untouched_external_target(
        lock=lock,
        protein=protein,
        train_singles=train_s[:4],
        val_singles=train_s[4:],
        blind_multis=blind_m,
        dataset_sha256=compute_canonical_sha256("external_csv"),
    )
    assert rep.verified_untouched_prior_to_replication is True
    assert rep.blind_multi_spearman > 0.5
    assert updated_lock.status == "REPLICATED"


def test_frozen_phase93_disk_artifacts_integrity_and_blinding():
    """Verifies the real Phase 9.3 frozen manifest, operator plate CSV, sealed key, and external lock."""
    from pathlib import Path
    from evanthea.prospective import ExternalTargetLock, FrozenProspectiveManifest, SealedBlindingKey

    base = Path("reports/phase9_3")
    manifest = FrozenProspectiveManifest.model_validate_json(
        (base / "frozen_manifests" / "frozen_prospective_manifest.json").read_text(encoding="utf-8")
    )
    manifest.verify_integrity()
    assert len(manifest.entries) == 45

    key = SealedBlindingKey.model_validate_json(
        (base / "sealed_keys" / "blinding_key.json").read_text(encoding="utf-8")
    )
    key.verify_integrity()
    assert key.manifest_sha256 == manifest.manifest_sha256
    assert len(key.mappings) == 141

    op_csv_path = base / "blinded_assay_sheets" / "operator_plate_layout.csv"
    op_csv_text = op_csv_path.read_text(encoding="utf-8")
    with open(op_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert FORBIDDEN_OPERATOR_FIELDS.isdisjoint(set(reader.fieldnames or []))
        assert len(list(reader)) == 141

    for leaked_str in [
        "adaptive_closed_loop",
        "prospective_candidate",
        "wildtype_control",
        "selection_rationale",
        "V163I:S175T",
        "E245K:A250E:E268Q",
    ]:
        assert leaked_str not in op_csv_text

    ext_lock = ExternalTargetLock.model_validate_json(
        (base / "external_replication" / "external_target_lock.json").read_text(encoding="utf-8")
    )
    assert ext_lock.status == "RESERVED_UNTOUCHED"
    assert ext_lock.dataset_id == "YAP1_HUMAN_Araya_2012"
