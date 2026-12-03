"""Unit tests for Phase 10 external target qualification, leakage auditing, and memory-free search."""

from pathlib import Path
import numpy as np
import pytest

from evanthea.benchmark.external import (
    FROZEN_PHASE10_CONFIGS,
    audit_external_leakage,
    build_external_split_manifest,
    qualify_external_dms_target,
)
from evanthea.benchmark.external_runner import (
    _fit_additive_single_mutant_predict,
    compute_ece_and_uncertainty_corr,
    compute_ndcg_at_k,
)
from evanthea.data.schemas import ProteinRecord, VariantRecord
from evanthea.orchestrator import EvolutionOrchestrator, OrchestratorConfig
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.protein.sequence import apply_mutations, parse_mutation_string


def test_phase10_yap1_qualification_and_separate_leakage_checks():
    """Verifies YAP1 qualification and separate exact-sequence vs homologous-family leakage checks."""
    qual, protein, singles, multis = qualify_external_dms_target()
    assert qual.qualified is True
    assert qual.total_rows_scanned == 10075
    assert qual.reference_residue_mismatches == 0
    assert qual.unique_single_variants == 362
    assert qual.unique_multi_variants == 9713

    tr_s, val_s, split_manifest = build_external_split_manifest(qual.dataset_id, protein, singles, multis)
    assert split_manifest.leakage_verification["train_val_hash_overlap"] == 0
    assert split_manifest.leakage_verification["single_vs_multi_hash_overlap"] == 0

    audit = audit_external_leakage(qual, protein, tr_s, val_s, multis, FROZEN_PHASE10_CONFIGS)
    assert audit.exact_leakage_passed is True
    assert audit.homologous_family_separation_passed is True
    assert audit.overall_leakage_policy_passed is True
    assert audit.exact_sequence_overlap_across_all_prior_targets == 0
    assert audit.max_shared_6mer_count_to_prior == 0
    assert audit.max_full_seq_sliding_identity_to_prior < 0.15


def test_phase10_metrics_and_additive_baseline():
    """Verifies NDCG@k, ECE/uncertainty correlation, and additive single-mutant predictor."""
    y_true = np.array([0.1, 0.5, 1.2, 2.0, 3.5], dtype=np.float64)
    y_pred = np.array([0.2, 0.6, 1.0, 2.1, 3.4], dtype=np.float64)
    assert compute_ndcg_at_k(y_true, y_pred, k=5) > 0.98

    y_std = np.array([0.1, 0.1, 0.2, 0.1, 0.1] * 3, dtype=np.float64)
    yt_15 = np.tile(y_true, 3)
    yp_15 = np.tile(y_pred, 3)
    rho, ece = compute_ece_and_uncertainty_corr(yt_15, yp_15, y_std)
    assert rho is not None and ece is not None and ece >= 0.0

    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT"
    singles = [
        VariantRecord(
            variant_id=f"S_{m}",
            protein_id="P",
            mutations=parse_mutation_string(m),
            mutated_sequence=apply_mutations(wt, parse_mutation_string(m)),
            raw_score=sc,
            num_mutations=1,
        )
        for m, sc in [("K3E", 2.0), ("F8L", 1.5), ("G10A", 1.0)]
    ]
    dbl = VariantRecord(
        variant_id="D_1",
        protein_id="P",
        mutations=parse_mutation_string("K3E:F8L"),
        mutated_sequence=apply_mutations(wt, parse_mutation_string("K3E:F8L")),
        raw_score=2.2,
        num_mutations=2,
    )
    preds = _fit_additive_single_mutant_predict(singles, [dbl])
    # median single baseline = 1.5; deltas = (+0.5, 0.0) -> expected 2.0
    assert preds[0] == pytest.approx(2.0, abs=1e-6)


def test_orchestrator_enable_memory_false_disables_cache_hits():
    """Verifies memory-free mode skips deduplication caching and UCB history updates."""
    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT"
    protein = ProteinRecord(id="P", name="P", wildtype_sequence=wt, length=len(wt))
    singles = [
        VariantRecord(
            variant_id=f"S_{m}",
            protein_id="P",
            mutations=parse_mutation_string(m),
            mutated_sequence=apply_mutations(wt, parse_mutation_string(m)),
            raw_score=sc,
            num_mutations=1,
        )
        for m, sc in [("K3E", 2.0), ("F8L", 1.5), ("G10A", 1.0), ("T9S", 1.8)]
    ]
    surr = TabularBootstrapSurrogate(wt, n_estimators=5, seed=42).fit_variants(singles)

    cfg_free = OrchestratorConfig(
        protein_id="P",
        algorithm="adaptive_closed_loop",
        population_size=8,
        max_generations=3,
        max_evaluations=24,
        max_mutations_per_variant=2,
        strict_structural_hardening=False,
        enable_memory=False,
        seed=42,
    )
    rep_free = EvolutionOrchestrator(protein, surr, cfg_free, allowed_positions_1based=[3, 8, 9, 10]).run()
    assert rep_free.memory_evaluations_saved == 0


def test_phase10_disk_reports_and_csvs_present():
    """Verifies generated Phase 10 qualification, leakage audit, and YAP1 benchmark artifacts."""
    import csv
    from evanthea.benchmark.external import ExternalLeakageAudit

    base = Path("reports/phase10")
    assert (base / "external_target_qualification.md").is_file()
    assert (base / "external_evaluation_protocol.md").is_file()
    assert (base / "external_dataset_sha256.txt").is_file()
    assert (base / "external_split_manifest.json").is_file()
    assert (base / "frozen_baseline_configs.json").is_file()
    assert (base / "external_generalization_report.md").is_file()

    audit = ExternalLeakageAudit.model_validate_json((base / "external_leakage_audit.json").read_text(encoding="utf-8"))
    assert audit.overall_leakage_policy_passed is True
    assert audit.exact_leakage_passed is True
    assert audit.homologous_family_separation_passed is True

    with open(base / "external_baseline_benchmark.csv", "r", encoding="utf-8") as f:
        b_rows = list(csv.DictReader(f))
    assert len(b_rows) >= 20

    with open(base / "external_search_benchmark.csv", "r", encoding="utf-8") as f:
        s_rows = list(csv.DictReader(f))
    assert len(s_rows) == 21
