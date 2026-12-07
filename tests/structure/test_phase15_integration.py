"""Phase 15.7 & 15.8 integration tests: StructuralObjectiveAdapter, StructuralMemoryBridge, Dossier & B0-B8 matrix."""

from __future__ import annotations

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.data.schemas import Mutation
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
from evanthea.rl.rlae_runner import prepare_target_bundle
from evanthea.structure.benchmarks import (
    evaluate_mutation_prioritization_benchmark,
    run_phase15_evolution_matrix,
    summarize_and_contrast_phase15,
)
from evanthea.structure.integration import (
    StructuralMemoryBridge,
    StructuralObjectiveAdapter,
    build_target_structural_profile,
    build_variant_structural_dossier,
)
from evanthea.structure.schemas import StructuralEvidenceClass


def test_structural_adapter_memory_dossier_and_missingness():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    gb1 = reg.load_dataset("SPG1_STRSG_Olson_2014")
    wt_seq = gb1.protein.wildtype_sequence

    prof = build_target_structural_profile("SPG1_STRSG_Olson_2014", wt_seq, use_openmm_md=False)
    assert prof.is_usable

    # Adapter missingness behavior when mode="none" or position unmapped -> None, NOT 0.0
    none_adp = StructuralObjectiveAdapter(prof, mode="none")
    b_none = none_adp.evaluate_mutations([Mutation(position_1based=1, ref_residue=wt_seq[0], mut_residue="A")])
    assert b_none.structural_plausibility is None
    assert b_none.evidence_class == StructuralEvidenceClass.UNAVAILABLE

    full_adp = StructuralObjectiveAdapter(prof, mode="full_si")
    mapped_pos = next(p for p, env in prof.residue_envs.items() if env.is_mapped)
    mut = Mutation(position_1based=mapped_pos, ref_residue=wt_seq[mapped_pos - 1], mut_residue="A" if wt_seq[mapped_pos - 1] != "A" else "V")
    b_full = full_adp.evaluate_mutations([mut], variant_id="TEST_VAR")
    assert b_full.structural_plausibility is not None
    assert b_full.interaction_preservation is not None

    # Memory bridge & telemetry
    smem = StructuralMemoryBridge(prof, mode="enabled", seed=42)
    smem.observe([mut], b_full)
    tel = smem.extract_rl_telemetry()
    assert tel["struct_coverage"] > 0.05
    assert tel["struct_mem_density"] > 0.0
    assert -0.5 <= smem.score_candidate_prior([mut]) <= 0.5

    # Dossier builder
    dossier = build_variant_structural_dossier(prof, [mut], variant_id="TEST_VAR", adapter=full_adp)
    assert dossier.variant_id == "TEST_VAR"
    assert dossier.provenance.structure_id == prof.record.provenance.structure_id
    assert dossier.mutation_impact.variant_id == "TEST_VAR"


def test_prioritization_and_matched_budget_b0_b6_b7_b8():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    wt_seq = yap1.protein.wildtype_sequence
    lp_yap1 = {m.position_1based: {a: 0.0 for a in "ACDEFGHIKLMNPQRSTVWY"} for v in yap1.records if v.num_mutations <= 1 for m in v.mutations}

    prof = build_target_structural_profile("YAP1_HUMAN_Araya_2012", wt_seq, use_openmm_md=False)
    prio_rows = evaluate_mutation_prioritization_benchmark(
        target_label="YAP1_WW1",
        records=[r for r in yap1.records if r.num_mutations == 1][:160],
        direction="higher_is_better",
        wt_sequence=wt_seq,
        profile=prof,
        split_protocol="position_held_out",
        wt_logprob_table=lp_yap1,
        seed=42,
    )
    assert len(prio_rows) >= 5
    assert any(r["model"] == "zero_shot_full_structural_si" for r in prio_rows)
    assert any(r["model"] == "supervised_full_ensemble_si" for r in prio_rows)

    bundle = prepare_target_bundle(yap1, "confirmatory_frozen", max_library_size=250, wt_logprob_table=lp_yap1)
    rows = run_phase15_evolution_matrix(
        bundles=[bundle],
        profiles={bundle.dataset.dataset_id: prof},
        rlae_policy_builder=lambda: StaticPolicyBaseline("static_moei"),
        seeds=[42, 59],
        tracks=("blind_library_screening",),
        budget_evaluations=40,
        population_size=10,
        max_generations=4,
    )
    assert len(rows) == 18  # 9 conditions x 2 seeds
    conds = {r["condition_name"] for r in rows}
    assert "B0_phase13_moei_seq_only" in conds
    assert "B6_full_structural_intelligence" in conds
    assert "B7_full_si_no_structural_memory" in conds
    assert "B8_full_si_randomized_structural_memory" in conds

    summary, contrasts = summarize_and_contrast_phase15(rows)
    assert len(summary) == 9
    assert len(contrasts) == 8
