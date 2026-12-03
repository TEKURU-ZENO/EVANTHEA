"""Unit and integration tests for Phases 7 (Hardening), 8 (Orchestrator + Recovery), 9.1 (Blind Exact-Match), and 10 (Platform)."""

from pathlib import Path
import pytest

from evanthea.data.schemas import Mutation, ProteinRecord, VariantRecord
from evanthea.orchestrator import (
    EvolutionOrchestrator,
    OrchestratorConfig,
    verify_checkpoint_recovery_equivalence,
    verify_deterministic_replay,
)
from evanthea.platform.dashboard import generate_research_platform_html
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.protein.sequence import apply_mutations
from evanthea.structure.evaluator import StructuralValidator
from evanthea.structure.predictor import (
    ESMFoldPredictor,
    ExperimentalTemplateStructurePredictor,
    MockStructurePredictor,
)
from evanthea.structure.schema import EvidenceType, StructuralVerdict
from evanthea.verification import (
    ExactMatchExperimentalEvaluator,
    apply_holm_bonferroni,
    audit_and_index_dms_exhaustive,
    audit_surrogate_calibration,
    create_locked_blind_order_partition,
    run_multi_seed_verification_on_target,
)


def _build_blind_test_protein_and_variants():
    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQ"
    protein = ProteinRecord(
        id="GFP_TEST",
        name="Test GFP",
        wildtype_sequence=wt,
        length=len(wt),
    )
    variants = []
    # Single mutants (order == 1)
    for pos in range(1, 20):
        ref_aa = wt[pos - 1]
        for idx, mut_aa in enumerate(["A", "V", "E", "K"]):
            if mut_aa == ref_aa:
                continue
            m = Mutation(position_1based=pos, ref_residue=ref_aa, mut_residue=mut_aa)
            seq = apply_mutations(wt, [m])
            score = 1.8 if pos in {3, 7, 12} else (-0.4 + 0.1 * idx)
            variants.append(
                VariantRecord(
                    variant_id=f"GFP_{ref_aa}{pos}{mut_aa}",
                    protein_id=protein.id,
                    mutations=[m],
                    mutated_sequence=seq,
                    raw_score=score,
                )
            )
    # Blind held-out double mutants (order == 2)
    single_pos = [3, 7, 12, 15, 18]
    for i, p1 in enumerate(single_pos):
        for p2 in single_pos[i + 1 :]:
            for a1 in ["A", "V", "E"]:
                for a2 in ["A", "V", "K"]:
                    if a1 == wt[p1 - 1] or a2 == wt[p2 - 1]:
                        continue
                    m1 = Mutation(position_1based=p1, ref_residue=wt[p1 - 1], mut_residue=a1)
                    m2 = Mutation(position_1based=p2, ref_residue=wt[p2 - 1], mut_residue=a2)
                    seq = apply_mutations(wt, [m1, m2])
                    sc = 2.6 if (p1 in {3, 7, 12} and p2 in {3, 7, 12}) else -0.2
                    variants.append(
                        VariantRecord(
                            variant_id=f"GFP_{m1}:{m2}",
                            protein_id=protein.id,
                            mutations=[m1, m2],
                            mutated_sequence=seq,
                            raw_score=sc,
                        )
                    )
    return protein, variants


def test_phase7_scientific_hardening_rejects_mock_and_flags_unknown():
    """Verifies hardened StructuralValidator rejects mock structures, reports UNKNOWN without ref, and aligns 1PGA."""
    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT"
    mock_pred = MockStructurePredictor()

    validator_strict = StructuralValidator(
        predictor=mock_pred,
        reject_mock_structures=True,
        require_reference_comparison=False,
    )
    assess, _ = validator_strict.validate_candidate(wt, variant_id="TEST_MOCK")
    assert not assess.is_structurally_viable
    assert assess.evidence_type == EvidenceType.SIMULATED
    assert assess.verdict == StructuralVerdict.FAIL
    assert any("Synthetic mock structure rejected" in v for v in assess.violations)

    pdb_1pga = Path("data/raw/pdb/1PGA.pdb")
    if pdb_1pga.exists():
        tmpl_pred = ExperimentalTemplateStructurePredictor(pdb_1pga, pdb_id="1PGA")
        validator_no_ref = StructuralValidator(
            predictor=tmpl_pred,
            reject_mock_structures=True,
            require_reference_comparison=True,
        )
        assess_unk, _ = validator_no_ref.validate_candidate(tmpl_pred.template_seq, variant_id="1PGA_NO_REF")
        assert assess_unk.verdict == StructuralVerdict.UNKNOWN
        assert not assess_unk.is_structurally_viable
        assert assess_unk.evidence_type == EvidenceType.INFERRED

        validator_no_ref.set_reference_from_text(tmpl_pred.canonical_reference_pdb, structure_id="1PGA_WT")
        assess_pass, _ = validator_no_ref.validate_candidate(tmpl_pred.template_seq, variant_id="1PGA_WITH_REF")
        assert assess_pass.verdict == StructuralVerdict.PASS
        assert assess_pass.is_structurally_viable
        # Verify Phase 9.2 removal of pseudo-pLDDT and explicit side-chain limitation propagation
        assert assess_pass.mean_plddt is None
        assert assess_pass.coordinate_atom_scope == "backbone_N_CA_C_O_plus_CB_only"
        assert any("CB" in lim or "side-chain" in lim for lim in assess_pass.limitations)
        assert assess_pass.rmsd_to_reference is not None and assess_pass.rmsd_to_reference < 0.5


def test_esmfold_production_mode_fails_explicitly_without_backend():
    """Verifies that ESMFoldPredictor raises RuntimeError when allow_mock_fallback=False and no backend exists."""
    pred = ESMFoldPredictor(
        model_name="nonexistent/model_path",
        use_api_fallback=False,
        allow_mock_fallback=False,
    )
    with pytest.raises(RuntimeError, match="Production structure prediction failed"):
        pred.predict_structure("MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT")


def test_phase8_no_pseudo_oracle_and_true_checkpoint_recovery(tmp_path):
    """Verifies absence of search-time pseudo-oracle, adaptive learning, deterministic replay, and checkpoint resume."""
    protein, variants = _build_blind_test_protein_and_variants()
    part = create_locked_blind_order_partition(protein.id, variants, seed=42)
    assert all(len(v.mutations) <= 1 for v in part.train_single_variants + part.val_single_variants)
    assert all(len(v.mutations) >= 2 for v in part.withheld_multi_variants)

    surrogate = TabularBootstrapSurrogate(protein.wildtype_sequence, seed=42).fit_variants(part.train_single_variants)
    assert not hasattr(surrogate, "evaluate_true_oracle")

    cfg = OrchestratorConfig(
        protein_id=protein.id,
        algorithm="adaptive_closed_loop",
        population_size=10,
        max_generations=4,
        max_evaluations=40,
        max_mutations_per_variant=2,
        top_k_structural_validation=5,
        seed=42,
    )
    orch = EvolutionOrchestrator(
        protein=protein,
        surrogate=surrogate,
        config=cfg,
        allowed_positions_1based=list(range(1, 20)),
        checkpoint_dir=tmp_path / "ckpts_main",
    )
    frozen_report = orch.run()

    assert frozen_report.total_unique_evaluations <= 40
    assert len(frozen_report.validated_candidate_archive) == 5
    # Verify frozen report contains NO pseudo-oracle numbers and marks all unmeasured before independent evaluation
    for card in frozen_report.validated_candidate_archive:
        assert card.experimental_measurement_status == "UNMEASURED"
        assert card.experimental_measured_fitness is None
        assert card.evidence_tags["experimental_ground_truth"] == EvidenceType.UNKNOWN.value

    assert any(h in {3, 7, 12} for h in frozen_report.learned_hotspot_positions[:5])
    assert verify_deterministic_replay(protein, surrogate, cfg)
    assert verify_checkpoint_recovery_equivalence(
        protein=protein,
        surrogate=surrogate,
        config=cfg,
        interrupt_generation=1,
        checkpoint_dir=tmp_path / "ckpts_resume",
    )


def test_phase9_1_exact_match_evaluator_holm_stats_and_platform(tmp_path):
    """Verifies ExactMatchExperimentalEvaluator (including UNMEASURED handling), Holm correction, and Phase 10 UI."""
    protein, variants = _build_blind_test_protein_and_variants()
    part = create_locked_blind_order_partition(protein.id, variants, seed=42)
    surrogate = TabularBootstrapSurrogate(protein.wildtype_sequence, seed=42).fit_variants(part.train_single_variants)

    audit = audit_surrogate_calibration(
        protein.id,
        surrogate,
        part.val_single_variants,
        part.withheld_multi_variants,
    )
    assert audit.n_blind_multi_test == len(part.withheld_multi_variants)

    # Verify Holm-Bonferroni correction monotonicity & bounds
    adj_p = apply_holm_bonferroni([0.004, 0.02, 0.03, 0.25, 0.60])
    assert len(adj_p) == 5
    assert adj_p[0] == pytest.approx(0.02)
    assert adj_p[1] == pytest.approx(0.08)

    evaluator = ExactMatchExperimentalEvaluator(protein.id, part.withheld_multi_variants)
    validator = StructuralValidator(predictor=MockStructurePredictor(), reject_mock_structures=False)

    # Test de novo search (may yield mix of measured and explicitly UNMEASURED)
    lib_items = [(v.mutated_sequence, v.mutations) for v in part.withheld_multi_variants]
    stats, rep_map = run_multi_seed_verification_on_target(
        protein=protein,
        surrogate=surrogate,
        structural_validator=validator,
        exact_evaluator=evaluator,
        withheld_multi_q95_threshold=part.withheld_multi_q95_threshold,
        best_single_score=part.best_single_experimental_score,
        allowed_positions_1based=list(range(1, 20)),
        seeds=(42, 101, 202),
        budget_evaluations=30,
        population_size=8,
        max_generations=3,
        max_mutations_per_variant=2,
        candidate_library=lib_items,
    )
    assert len(stats) == 6
    adaptive_stat = next(s for s in stats if s.algorithm == "adaptive_closed_loop")
    assert adaptive_stat.exact_measured_archive_fraction == pytest.approx(1.0)
    assert adaptive_stat.measured_top1_mean is not None

    # Test empty-match evaluator: must leave candidates UNMEASURED and omit paired experimental p-values
    empty_eval = ExactMatchExperimentalEvaluator(protein.id, experimental_records=[])
    unmeas_stats, _ = run_multi_seed_verification_on_target(
        protein=protein,
        surrogate=surrogate,
        structural_validator=validator,
        exact_evaluator=empty_eval,
        withheld_multi_q95_threshold=part.withheld_multi_q95_threshold,
        best_single_score=part.best_single_experimental_score,
        allowed_positions_1based=list(range(1, 20)),
        seeds=(42, 101, 202),
        budget_evaluations=20,
        population_size=6,
        max_generations=2,
        max_mutations_per_variant=2,
        algorithms=("random", "adaptive_closed_loop"),
    )
    for st in unmeas_stats:
        assert st.exact_measured_archive_fraction == 0.0
        assert st.measured_top1_mean is None
        if st.algorithm != "adaptive_closed_loop":
            assert st.p_value_holm_corrected is None

    html_out = generate_research_platform_html(
        platform_payload={
            "targets": {
                protein.id: {
                    "name": protein.name,
                    "pdb_id": "1EMA",
                    "wildtype_sequence": protein.wildtype_sequence,
                    "adaptive_report": rep_map["adaptive_closed_loop"].to_dict(),
                    "calibration_audit": audit.__dict__,
                    "benchmark_stats": [s.__dict__ for s in stats],
                    "algorithm_trajectories": {
                        k: [g.best_uncertainty_adjusted_fitness for g in r.generation_telemetry]
                        for k, r in rep_map.items()
                    },
                    "pdb_snippet": "",
                    "ca_preview": [],
                }
            }
        },
        output_path=tmp_path / "platform.html",
    )
    assert html_out.exists()
    html_text = html_out.read_text(encoding="utf-8")
    assert "EVANTHEA" in html_text
    assert "Exact-Match" in html_text


def test_phase9_2_replicate_aware_partition_and_exhaustive_audit():
    """Verifies duplicate replicate grouping, zero hash leakage in SplitManifest, and exhaustive reference check."""
    protein, variants = _build_blind_test_protein_and_variants()
    dup = variants[0].model_copy(update={"variant_id": "GFP_REPLICATE_2", "raw_score": 0.2})
    part = create_locked_blind_order_partition(protein.id, variants + [dup], seed=42)
    assert part.duplicate_single_records_collapsed == 1
    assert part.split_manifest is not None
    assert part.split_manifest.leakage_verification["train_val_hash_overlap"] == 0
    assert part.split_manifest.leakage_verification["single_vs_multi_hash_overlap"] == 0

    wt = protein.wildtype_sequence
    m_strs = [f"{wt[2]}3A", f"{wt[2]}3A:{wt[6]}7V", "Z999X", f"{'A' if wt[0] != 'A' else 'C'}1G"]
    scores = [1.0, 2.0, 0.5, 0.2]
    singles, multis, audit = audit_and_index_dms_exhaustive("TEST_DMS", m_strs, scores, wt)
    assert audit.total_rows_scanned == 4
    assert audit.reference_residue_mismatches == 1
    assert audit.out_of_bounds_errors == 1
    assert audit.unique_single_variants == 1
    assert audit.unique_multi_variants == 1
    assert audit.all_records_sequence_hashed is True
    assert multis[0][1] is not None


def test_esm2_masked_marginal_and_conditional_matches_reference():
    """Verifies batched masked-marginal and masked-conditional ESM-2 scoring match Meier et al. reference."""
    import torch
    from evanthea.protein.language_model import HuggingFaceESM2Model

    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT"
    plm = HuggingFaceESM2Model(checkpoint="facebook/esm2_t6_8M_UR50D", device="cpu", dtype=torch.float32)
    m1 = Mutation(position_1based=3, ref_residue=wt[2], mut_residue="E")
    m2 = Mutation(position_1based=12, ref_residue=wt[11], mut_residue="I")

    ref1 = plm.score_mutations(wt, [m1], method="masked_marginal")[0].log_odds_score
    batch_lp = plm.get_masked_marginal_logprobs_batch(wt, positions_1based=[3, 12], batch_size=2)
    assert batch_lp[3]["E"] - batch_lp[3][wt[2]] == pytest.approx(ref1, abs=1e-4)

    dbl_seq = apply_mutations(wt, [m1, m2])
    cond_dbl = plm.score_masked_conditional_batch([(dbl_seq, [m1, m2])])[0]
    expected_dbl = (
        plm.score_mutations(apply_mutations(wt, [m2]), [m1], method="masked_marginal")[0].log_odds_score
        + plm.score_mutations(apply_mutations(wt, [m1]), [m2], method="masked_marginal")[0].log_odds_score
    )
    assert cond_dbl == pytest.approx(expected_dbl, abs=1e-4)
