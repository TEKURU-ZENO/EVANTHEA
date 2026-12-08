"""Phase 17.10–17.11 tests: Deterministic replay and W0–W5 matched-budget benchmark + statistics pipeline."""

from __future__ import annotations

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
from evanthea.structure.integration import build_target_structural_profile
from evanthea.uncertainty import MultiModelCommitteeUncertainty, UncertaintyCalibrationEngine
from evanthea.workbench.benchmarks import (
    run_workbench_matched_budget_matrix,
    summarize_phase17_statistics,
)
from evanthea.workbench.orchestration.dependency_resolver import build_protocol_aware_target_bundle


def test_w0_to_w5_matched_budget_matrix_and_holm_statistics():
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    tem1 = reg.load_dataset("BLAT_ECOLX_Firnberg_2014")

    b_yap1 = build_protocol_aware_target_bundle(yap1, "mutation_order", "confirmatory_frozen", max_library_size=1500, use_gpu_plm=False)
    b_tem1 = build_protocol_aware_target_bundle(tem1, "position_held_out", "external_evaluation", max_library_size=1500, use_gpu_plm=False)

    bundles = {
        "YAP1_HUMAN_Araya_2012": (b_yap1, "confirmatory_frozen", "mutation_order"),
        "BLAT_ECOLX_Firnberg_2014": (b_tem1, "external_evaluation", "position_held_out"),
    }
    profiles = {
        "YAP1_HUMAN_Araya_2012": build_target_structural_profile("YAP1_HUMAN_Araya_2012", yap1.protein.wildtype_sequence, use_openmm_md=False),
        "BLAT_ECOLX_Firnberg_2014": build_target_structural_profile("BLAT_ECOLX_Firnberg_2014", tem1.protein.wildtype_sequence, use_openmm_md=False),
    }
    committees = {
        "YAP1_HUMAN_Araya_2012": MultiModelCommitteeUncertainty(yap1.protein.wildtype_sequence, wt_logprob_table=b_yap1.wt_logprob_table, seed=42).fit_variants(b_yap1.train_singles),
        "BLAT_ECOLX_Firnberg_2014": MultiModelCommitteeUncertainty(tem1.protein.wildtype_sequence, wt_logprob_table=b_tem1.wt_logprob_table, seed=42).fit_variants(b_tem1.train_singles),
    }
    cal = UncertaintyCalibrationEngine(method="uncalibrated", nominal_coverage=0.90)

    bench_rows, res_rows = run_workbench_matched_budget_matrix(
        bundles=bundles,  # type: ignore[arg-type]
        profiles=profiles,
        committees=committees,
        calibrator=cal,
        policy_factory=lambda: StaticPolicyBaseline("static_moei"),
        seeds=(42, 59),
        tracks=("blind_library_screening",),
        budget_evaluations=40,
    )
    assert len(bench_rows) == 2 * 6 * 2
    assert all(r["completed"] and r["provenance_complete"] and r["unique_evaluations"] == 40 for r in bench_rows)
    assert len(res_rows) == 2 * 6

    summary_rows, stat_rows = summarize_phase17_statistics(bench_rows)
    assert len(summary_rows) == 12
    assert len(stat_rows) == 10
    assert all(0.0 <= r["p_holm_corrected"] <= 1.0 for r in stat_rows)
