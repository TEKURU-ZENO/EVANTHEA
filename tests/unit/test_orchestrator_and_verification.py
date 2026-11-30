"""Unit and integration tests for Phases 7 (Hardening), 8 (EvolutionOrchestrator), 9 (Verification), and 10 (Platform)."""

from pathlib import Path
import pytest

from evanthea.data.schemas import Mutation, ProteinRecord, VariantRecord
from evanthea.orchestrator import (
    EnsembleSurrogateLandscape,
    EvolutionOrchestrator,
    OrchestratorConfig,
    verify_deterministic_replay,
)
from evanthea.platform.dashboard import generate_research_platform_html
from evanthea.structure.evaluator import StructuralValidator
from evanthea.structure.predictor import (
    ESMFoldPredictor,
    ExperimentalTemplateStructurePredictor,
    MockStructurePredictor,
)
from evanthea.structure.schema import EvidenceType, StructuralVerdict
from evanthea.verification import audit_surrogate_calibration, run_multi_seed_verification_on_target


def _build_test_protein_and_variants():
    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDATYGKLTLKFICTTGKLPVPWPTLVTTFSYGVQCFSRYPDHMKQ"
    protein = ProteinRecord(
        id="GFP_TEST",
        name="Test GFP",
        wildtype_sequence=wt,
        length=len(wt),
    )
    variants = []
    for pos in range(1, 25):
        ref_aa = wt[pos - 1]
        for idx, mut_aa in enumerate(["A", "V", "E", "K"]):
            if mut_aa == ref_aa:
                continue
            seq = wt[: pos - 1] + mut_aa + wt[pos:]
            score = 1.5 if pos in {3, 7, 12} else (-0.4 + 0.1 * idx)
            variants.append(
                VariantRecord(
                    variant_id=f"GFP_{ref_aa}{pos}{mut_aa}",
                    protein_id=protein.id,
                    mutations=[Mutation(position_1based=pos, ref_residue=ref_aa, mut_residue=mut_aa)],
                    mutated_sequence=seq,
                    raw_score=score,
                )
            )
    return protein, variants


def test_phase7_scientific_hardening_rejects_mock_and_flags_unknown():
    """Verifies that hardened StructuralValidator rejects mock structures and reports UNKNOWN when reference is missing."""
    wt = "MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT"
    mock_pred = MockStructurePredictor()

    # 1. Reject mock structures when reject_mock_structures=True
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

    # 2. Report UNKNOWN when reference comparison is required but no reference structure was loaded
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

        # 3. Once reference is loaded, real template passes with StructuralVerdict.PASS
        validator_no_ref.set_reference_from_text(tmpl_pred.canonical_reference_pdb, structure_id="1PGA_WT")
        assess_pass, _ = validator_no_ref.validate_candidate(tmpl_pred.template_seq, variant_id="1PGA_WITH_REF")
        assert assess_pass.verdict == StructuralVerdict.PASS
        assert assess_pass.is_structurally_viable
        assert assess_pass.rmsd_to_reference is not None and assess_pass.rmsd_to_reference < 0.5


def test_esmfold_production_mode_fails_explicitly_without_backend():
    """Verifies that ESMFoldPredictor raises RuntimeError when allow_mock_fallback=False and no backend is reachable."""
    pred = ESMFoldPredictor(
        model_name="nonexistent/model_path",
        use_api_fallback=False,
        allow_mock_fallback=False,
    )
    with pytest.raises(RuntimeError, match="Production structure prediction failed"):
        pred.predict_structure("MSKGEELFTGVVPILVELDGDVNGHKFSVSGEGEGDAT")


def test_phase8_closed_loop_orchestrator_and_deterministic_replay(tmp_path):
    """Verifies closed-loop evolution, adaptive hotspot learning, checkpointing, and deterministic replay."""
    protein, variants = _build_test_protein_and_variants()
    surrogate = EnsembleSurrogateLandscape(protein.wildtype_sequence, seed=42).fit_variants(variants)

    cfg = OrchestratorConfig(
        protein_id=protein.id,
        algorithm="adaptive_closed_loop",
        population_size=10,
        max_generations=4,
        max_evaluations=40,
        top_k_structural_validation=5,
        seed=42,
    )
    orch = EvolutionOrchestrator(
        protein=protein,
        surrogate=surrogate,
        config=cfg,
        allowed_positions_1based=list(range(1, 25)),
        checkpoint_dir=tmp_path / "ckpts",
    )
    report = orch.run()

    assert report.total_unique_evaluations <= 40
    assert len(report.generation_telemetry) >= 2
    assert len(report.validated_candidate_archive) == 5
    # Verify hotspot positions 3, 7, 12 were learned by the adaptive UCB operator
    assert any(h in {3, 7, 12} for h in report.learned_hotspot_positions[:5])
    assert (tmp_path / "ckpts" / "checkpoint_gen_0.json").exists()

    # Verify deterministic replay
    assert verify_deterministic_replay(protein, surrogate, cfg)


def test_phase9_and_10_verification_and_platform_generation(tmp_path):
    """Verifies multi-seed algorithm comparison, calibration auditing, and Phase 10 HTML platform generation."""
    protein, variants = _build_test_protein_and_variants()
    surrogate = EnsembleSurrogateLandscape(protein.wildtype_sequence, seed=42).fit_variants(variants)
    audit = audit_surrogate_calibration(protein.id, surrogate, variants)
    assert audit.surrogate_test_spearman > 0.5
    assert audit.exploitation_reduction_pct >= 0.0

    validator = StructuralValidator(
        predictor=MockStructurePredictor(),
        reject_mock_structures=False,
    )
    stats, rep_map = run_multi_seed_verification_on_target(
        protein=protein,
        surrogate=surrogate,
        structural_validator=validator,
        experimental_variants=variants,
        allowed_positions_1based=list(range(1, 25)),
        seeds=(42, 101),
        budget_evaluations=30,
        population_size=8,
        max_generations=3,
    )
    assert len(stats) == 6
    adaptive_stat = next(s for s in stats if s.algorithm == "adaptive_closed_loop")
    random_stat = next(s for s in stats if s.algorithm == "random")
    assert adaptive_stat.top10_oracle_mean >= random_stat.top10_oracle_mean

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
                        k: [g.best_experimental_oracle_fitness for g in r.generation_telemetry]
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
    assert "EVANTHEA" in html_out.read_text(encoding="utf-8")
