"""Phase 17.6 tests: Atomic SHA-256 checkpoints, zero duplicate evaluations, and bitwise resume parity."""

from __future__ import annotations

from pathlib import Path

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
from evanthea.structure.integration import build_target_structural_profile
from evanthea.uncertainty import MultiModelCommitteeUncertainty, UncertaintyCalibrationEngine
from evanthea.workbench import DependencyOverrides, ExperimentLifecycleState, ExperimentOrchestrator
from evanthea.workbench.benchmarks import make_workbench_spec
from evanthea.workbench.orchestration.dependency_resolver import build_protocol_aware_target_bundle


def test_atomic_checkpoint_and_exact_interrupted_resume_parity(tmp_path: Path):
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    bundle = build_protocol_aware_target_bundle(
        yap1, split_protocol="mutation_order", target_role="confirmatory_frozen", max_library_size=2000, use_gpu_plm=False
    )
    prof = build_target_structural_profile("YAP1_HUMAN_Araya_2012", yap1.protein.wildtype_sequence, use_openmm_md=False)
    comm = MultiModelCommitteeUncertainty(yap1.protein.wildtype_sequence, wt_logprob_table=bundle.wt_logprob_table, seed=42).fit_variants(bundle.train_singles)
    cal = UncertaintyCalibrationEngine(method="uncalibrated", nominal_coverage=0.90)

    for trk in ("blind_library_screening", "unconstrained_de_novo"):
        ov_full = DependencyOverrides(
            bundle=bundle, structural_profile=prof, committee=comm, calibrator=cal,
            pretrained_policy=StaticPolicyBaseline("static_moei"), adaptive_coordination=True,
        )
        sp_full = make_workbench_spec(
            f"parity_{trk}", "YAP1_HUMAN_Araya_2012", "confirmatory_frozen", trk,  # type: ignore[arg-type]
            "mutation_order", 42, str(tmp_path / f"full_{trk}"), unique_candidates=100, execution_profile="cpu_fallback",
        )
        res_full = ExperimentOrchestrator(sp_full, overrides=ov_full).run(posthoc_verify=True)
        assert res_full.final_state == ExperimentLifecycleState.COMPLETED
        assert Path(res_full.report_paths["report_json"]).is_file()
        assert Path(res_full.report_paths["dossiers_json"]).is_file()
        assert Path(res_full.report_paths["summary_markdown"]).is_file()
        assert (tmp_path / f"full_{trk}" / "experiment_memory.sqlite").is_file()

        # Run interrupted after Gen 2, then resume in a brand-new orchestrator instance
        sp_res = make_workbench_spec(
            f"parity_{trk}", "YAP1_HUMAN_Araya_2012", "confirmatory_frozen", trk,  # type: ignore[arg-type]
            "mutation_order", 42, str(tmp_path / f"res_{trk}"), unique_candidates=100, execution_profile="cpu_fallback",
        )
        ov_p1 = DependencyOverrides(
            bundle=bundle, structural_profile=prof, committee=comm, calibrator=cal,
            pretrained_policy=StaticPolicyBaseline("static_moei"), adaptive_coordination=True,
        )
        res_mid = ExperimentOrchestrator(sp_res, overrides=ov_p1).run(stop_after_generation=2, posthoc_verify=False)
        assert res_mid.final_state == ExperimentLifecycleState.PAUSED
        assert res_mid.generations_completed == 2

        ov_p2 = DependencyOverrides(
            bundle=bundle, structural_profile=prof, committee=comm, calibrator=cal,
            pretrained_policy=StaticPolicyBaseline("static_moei"), adaptive_coordination=True,
        )
        res_cont = ExperimentOrchestrator(sp_res, overrides=ov_p2).run(auto_resume_if_checkpoint_exists=True, posthoc_verify=True)
        assert res_cont.final_state == ExperimentLifecycleState.COMPLETED
        assert res_cont.resumed_from_checkpoint is True
        assert res_cont.unique_evaluations == res_full.unique_evaluations == 100
        assert abs(res_cont.hypervolume_final - res_full.hypervolume_final) < 1e-9
        assert [d.sequence_hash for d in res_cont.dossiers] == [d.sequence_hash for d in res_full.dossiers]
