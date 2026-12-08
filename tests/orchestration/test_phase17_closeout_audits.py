"""Phase 17 Close-Out Regression Suite Verifying Audits 1–6 End-to-End."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from evanthea.active_learning.benchmarks import build_dev_fitted_calibrators
from evanthea.benchmark.registry import DatasetRegistry
from evanthea.rl.evolution_env.state import MARKOV_OBS_DIM, POMDP_OBS_DIM
from evanthea.rl.policies import StaticPolicyBaseline
from evanthea.structure.integration import build_target_structural_profile
from evanthea.uncertainty import MultiModelCommitteeUncertainty, UncertaintyCalibrationEngine
from evanthea.workbench import (
    ConfigurationValidationError,
    DecisionRouter,
    DependencyOverrides,
    ExperimentConfigValidator,
    ExperimentLifecycleState,
    ExperimentOrchestrator,
    HumanInterventionController,
    PROVENANCE_DIMENSIONS_12,
    RestrictedActionApprovalRequiredError,
    ScientificProvenanceAuditor,
)
from evanthea.workbench.benchmarks import make_workbench_spec
from evanthea.workbench.orchestration.dependency_resolver import build_protocol_aware_target_bundle


@pytest.fixture(scope="module")
def gb1_fast_stack():
    reg = DatasetRegistry.load()
    ds = reg.load_dataset("SPG1_STRSG_Olson_2014")
    bundle = build_protocol_aware_target_bundle(
        ds,
        split_protocol="mutation_order",
        target_role="development",
        max_library_size=1200,
        use_gpu_plm=False,
    )
    prof = build_target_structural_profile(
        ds.dataset_id,
        ds.protein.wildtype_sequence,
        use_openmm_md=False,
    )
    comm = MultiModelCommitteeUncertainty(
        ds.protein.wildtype_sequence,
        wt_logprob_table=bundle.wt_logprob_table,
        seed=42,
    ).fit_variants(bundle.train_singles)

    cals = build_dev_fitted_calibrators([(ds, bundle.wt_logprob_table)], seed=42)
    cal_fitted = cals["split_conformal"]
    cal_fitted.calibration_dataset_id = ds.dataset_id

    return bundle, prof, comm, cal_fitted


def test_audit1_canonical_9_hashes_and_ledger_events(tmp_path: Path, gb1_fast_stack) -> None:
    bundle, prof, comm, cal_fitted = gb1_fast_stack

    spec_full = make_workbench_spec(
        "audit1_recovery",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "full"),
        rlae_controller="static_moei",
        unique_candidates=80,
    )
    spec_full.optimization.max_generations = 4
    ov_full = DependencyOverrides(
        bundle=bundle,
        structural_profile=prof,
        committee=comm,
        calibrator=cal_fitted,
        pretrained_policy=StaticPolicyBaseline("static_moei"),
    )
    orch_full = ExperimentOrchestrator(spec_full, overrides=ov_full)
    res_full = orch_full.run(posthoc_verify=True)

    # Interrupted at generation 2, then resumed in a fresh orchestrator instance
    spec_res = make_workbench_spec(
        "audit1_recovery",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "resumed"),
        rlae_controller="static_moei",
        unique_candidates=80,
    )
    spec_res.optimization.max_generations = 4
    ov_part = DependencyOverrides(
        bundle=bundle,
        structural_profile=prof,
        committee=comm,
        calibrator=cal_fitted,
        pretrained_policy=StaticPolicyBaseline("static_moei"),
    )
    res_paused = ExperimentOrchestrator(spec_res, overrides=ov_part).run(stop_after_generation=2, posthoc_verify=False)
    assert res_paused.final_state == ExperimentLifecycleState.PAUSED

    ov_cont = DependencyOverrides(
        bundle=bundle,
        structural_profile=prof,
        committee=comm,
        calibrator=cal_fitted,
        pretrained_policy=StaticPolicyBaseline("static_moei"),
    )
    orch_cont = ExperimentOrchestrator(spec_res, overrides=ov_cont)
    res_cont = orch_cont.run(auto_resume_if_checkpoint_exists=True, posthoc_verify=True)
    assert res_cont.final_state == ExperimentLifecycleState.COMPLETED

    # Verify all 9 SHA-256 component & full-state checksums match bit-for-bit
    assert len(res_full.state_hashes) == 9
    assert res_full.state_hashes == res_cont.state_hashes

    # Verify explicit duplicate submission & intra-batch duplicate request ledger statuses
    assert orch_cont.stack is not None
    sample_ind = next(iter(orch_cont.stack.engine.env.discovered.values()))
    from evanthea.evolution.individual import Individual

    unseen_var = next(
        v
        for v in bundle.train_singles
        if Individual(variant=v).sequence_hash not in orch_cont.compute_manager.scheduler.evaluated_hashes
    )
    novel_ind = Individual(variant=unseen_var, generation=4)
    novel, dups = orch_cont.stack.pipeline.submit_and_deduplicate([sample_ind, novel_ind, novel_ind], generation=4)
    assert len(novel) == 1 and len(dups) == 2
    counts = orch_cont.compute_manager.ledger_status_counts()
    assert counts["EVALUATED_NOVEL"] == res_cont.unique_evaluations
    assert counts["DUPLICATE_SUBMISSION"] >= 1
    assert counts["DUPLICATE_EVALUATION_REQUEST"] >= 1


def test_audit2_router_triggers_overlap_disappearance_and_modes() -> None:
    pol = StaticPolicyBaseline("static_moei")

    class _ExploitPolicy(StaticPolicyBaseline):
        def select_action(self, pomdp_obs, markov_obs=None, info=None, deterministic=True):  # type: ignore[override]
            return 1, {}

    class _AggressiveExplorePolicy(StaticPolicyBaseline):
        def select_action(self, pomdp_obs, markov_obs=None, info=None, deterministic=True):  # type: ignore[override]
            return 4, {}

    exp_pol = _ExploitPolicy("static_moei")
    agg_pol = _AggressiveExplorePolicy("static_moei")
    router = DecisionRouter(router_mode="enabled", seed=42)
    p_obs = np.zeros(POMDP_OBS_DIM, dtype=np.float32)
    m_obs = np.zeros(MARKOV_OBS_DIM, dtype=np.float32)

    # 1. OOD > 0.65 trigger
    d_ood = router.route_generation_decision(
        generation=1,
        policy=exp_pol,
        pomdp_obs=p_obs,
        markov_obs=m_obs,
        env_info={"active_learning_telemetry": {"al_ood_fraction": 0.80, "al_calibration_drift_z": 0.5, "al_remaining_budget_frac": 0.7}},
        default_acquisition_strategy="greedy",
        ucal_enabled=True,
    )
    assert "TRIGGER_OOD_HIGH" in d_ood.triggers_detected
    assert d_ood.final_action_index == 0
    assert d_ood.active_acquisition_strategy == "pareto_acquisition"

    # 2. Calibration drift z > 2.2 trigger
    d_cal = router.route_generation_decision(
        generation=2,
        policy=exp_pol,
        pomdp_obs=p_obs,
        markov_obs=m_obs,
        env_info={"active_learning_telemetry": {"al_ood_fraction": 0.10, "al_calibration_drift_z": 2.9, "al_remaining_budget_frac": 0.7}},
        default_acquisition_strategy="expected_improvement",
        ucal_enabled=True,
    )
    assert "TRIGGER_CALIBRATION_DRIFT" in d_cal.triggers_detected
    assert d_cal.final_action_index == 0
    assert d_cal.active_acquisition_strategy == "pareto_acquisition"

    # 3. Structural disruption > 0.50 trigger
    d_st = router.route_generation_decision(
        generation=3,
        policy=agg_pol,
        pomdp_obs=p_obs,
        markov_obs=m_obs,
        env_info={"structural_telemetry": {"si_disruption_hotspot_frac": 0.75}, "active_learning_telemetry": {"al_remaining_budget_frac": 0.6}},
        default_acquisition_strategy="hybrid_ucal",
        ucal_enabled=True,
    )
    assert "TRIGGER_STRUCTURAL_DISRUPTION" in d_st.triggers_detected
    assert d_st.final_action_index == 3

    # 4. Terminal budget <= 0.20 trigger
    d_term = router.route_generation_decision(
        generation=4,
        policy=agg_pol,
        pomdp_obs=p_obs,
        markov_obs=m_obs,
        env_info={"active_learning_telemetry": {"al_ood_fraction": 0.10, "al_calibration_drift_z": 0.5, "al_remaining_budget_frac": 0.15}},
        default_acquisition_strategy="uncertainty_sampling",
        ucal_enabled=True,
    )
    assert "TRIGGER_TERMINAL_BUDGET" in d_term.triggers_detected
    assert d_term.final_action_index == 0
    assert d_term.active_acquisition_strategy == "hybrid_ucal"

    # 5. Overlapping triggers (structural disruption + OOD + drift + terminal budget): OOD safety precedence wins
    d_overlap = router.route_generation_decision(
        generation=5,
        policy=agg_pol,
        pomdp_obs=p_obs,
        markov_obs=m_obs,
        env_info={
            "structural_telemetry": {"si_disruption_hotspot_frac": 0.85},
            "active_learning_telemetry": {"al_ood_fraction": 0.80, "al_calibration_drift_z": 2.8, "al_remaining_budget_frac": 0.10},
        },
        default_acquisition_strategy="greedy",
        ucal_enabled=True,
    )
    assert len(d_overlap.triggers_detected) == 4
    assert d_overlap.final_action_index == 0
    assert d_overlap.active_acquisition_strategy == "pareto_acquisition"

    # 6. Trigger disappearance restores default acquisition strategy cleanly
    d_clear = router.route_generation_decision(
        generation=6,
        policy=pol,
        pomdp_obs=p_obs,
        markov_obs=m_obs,
        env_info={"structural_telemetry": {"si_disruption_hotspot_frac": 0.05}, "active_learning_telemetry": {"al_ood_fraction": 0.05, "al_calibration_drift_z": 0.4, "al_remaining_budget_frac": 0.5}},
        default_acquisition_strategy="hybrid_ucal",
        ucal_enabled=True,
    )
    assert d_clear.triggers_detected == []
    assert d_clear.active_acquisition_strategy == "hybrid_ucal"

    # 7. Disabled mode suppresses overrides even under high OOD/disruption
    d_dis = DecisionRouter(router_mode="disabled").route_generation_decision(
        generation=1,
        policy=exp_pol,
        pomdp_obs=p_obs,
        markov_obs=m_obs,
        env_info={"structural_telemetry": {"si_disruption_hotspot_frac": 0.90}, "active_learning_telemetry": {"al_ood_fraction": 0.90, "al_remaining_budget_frac": 0.1}},
        default_acquisition_strategy="greedy",
        ucal_enabled=True,
    )
    assert d_dis.triggers_detected == []
    assert d_dis.final_action_index == 1


def test_audit3_and_audit5_provenance_and_dossier_semantics(tmp_path: Path, gb1_fast_stack) -> None:
    bundle, prof, comm, cal_fitted = gb1_fast_stack

    # Case A: Calibrated full run -> CALIBRATED status, 0 provenance defects, 6 distinct rankings
    spec_cal = make_workbench_spec(
        "audit3_5_cal",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "cal"),
        rlae_controller="static_moei",
        unique_candidates=40,
    )
    spec_cal.optimization.max_generations = 2
    res_cal = ExperimentOrchestrator(
        spec_cal,
        overrides=DependencyOverrides(
            bundle=bundle,
            structural_profile=prof,
            committee=comm,
            calibrator=cal_fitted,
            pretrained_policy=StaticPolicyBaseline("static_moei"),
        ),
    ).run(posthoc_verify=True)
    assert res_cal.provenance_audit_summary["passed"] is True
    assert res_cal.provenance_audit_summary["total_defects"] == 0
    assert set(res_cal.provenance_audit_summary["valid_counts"].keys()) == set(PROVENANCE_DIMENSIONS_12)
    assert all(d.prediction_interval.calibration_status == "CALIBRATED" for d in res_cal.dossiers)
    assert res_cal.dossiers[0].portfolio_role == "pareto_anchor_function"
    assert res_cal.dossiers[0].rankings.pareto_front_rank == 1

    # Negative provenance check: tampering a dossier to claim CALIBRATED when method="uncalibrated" is caught as INVALID_DEFECT
    tampered = res_cal.dossiers[0].model_copy(
        update={
            "prediction_interval": res_cal.dossiers[0].prediction_interval.model_copy(
                update={"calibration_method": "uncalibrated"}
            )
        }
    )
    neg_rec = ScientificProvenanceAuditor.audit_candidate(tampered, spec_cal, {d.variant_id for d in res_cal.dossiers})
    assert neg_rec.dimension_status["calibration"] == "INVALID_DEFECT"
    assert neg_rec.has_defects is True

    # Case B: Uncalibrated / SI disabled -> UNCALIBRATED interval + LEGITIMATE_UNAVAILABLE structure (0 defects!)
    spec_uncal = make_workbench_spec(
        "audit3_5_uncal",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "uncal"),
        rlae_controller="static_moei",
        si_mode="none",
        ucal_enabled=False,
        unique_candidates=40,
    )
    spec_uncal.optimization.max_generations = 2
    res_uncal = ExperimentOrchestrator(
        spec_uncal,
        overrides=DependencyOverrides(
            bundle=bundle,
            pretrained_policy=StaticPolicyBaseline("static_moei"),
        ),
    ).run(posthoc_verify=False)
    assert res_uncal.provenance_audit_summary["passed"] is True
    assert res_uncal.provenance_audit_summary["legitimate_unavailable_counts"]["structure"] == len(res_uncal.dossiers)
    assert all(d.prediction_interval.calibration_status == "UNCALIBRATED" for d in res_uncal.dossiers)

    # Case C: Insufficient calibration samples (<10) -> INSUFFICIENT_DATA status (never falsely CALIBRATED!)
    cal_small = UncertaintyCalibrationEngine(method="split_conformal", nominal_coverage=0.90).fit(
        [0.1, 0.2, 0.3], [0.12, 0.18, 0.29], [0.05, 0.05, 0.05], split_role="development"
    )
    assert cal_small.is_fitted is False
    spec_insuff = make_workbench_spec(
        "audit5_insuff",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "insuff"),
        rlae_controller="static_moei",
        unique_candidates=40,
    )
    spec_insuff.optimization.max_generations = 1
    res_insuff = ExperimentOrchestrator(
        spec_insuff,
        overrides=DependencyOverrides(
            bundle=bundle,
            structural_profile=prof,
            committee=comm,
            calibrator=cal_small,
            pretrained_policy=StaticPolicyBaseline("static_moei"),
        ),
    ).run(posthoc_verify=False)
    assert all(d.prediction_interval.calibration_status == "INSUFFICIENT_DATA" for d in res_insuff.dossiers)


def test_audit4_governance_role_authorization_and_revocation(tmp_path: Path) -> None:
    validator = ExperimentConfigValidator()

    # 1. Unrestricted autonomy rejected across confirmatory_frozen, external_evaluation, reproduction, final_validation
    for forbidden_role, ds_id, split_p in (
        ("confirmatory_frozen", "YAP1_HUMAN_Araya_2012", "mutation_order"),
        ("external_evaluation", "BLAT_ECOLX_Firnberg_2014", "position_held_out"),
        ("reproduction", "SPG1_STRSG_Olson_2014", "mutation_order"),
        ("final_validation", "SPG1_STRSG_Olson_2014", "mutation_order"),
    ):
        sp = make_workbench_spec(
            f"gov_{forbidden_role}",
            ds_id,
            forbidden_role,  # type: ignore[arg-type]
            "blind_library_screening",
            split_p,  # type: ignore[arg-type]
            42,
            str(tmp_path / forbidden_role),
        )
        sp.execution.human_approval_mode = "autonomous_unrestricted_dev_only"
        with pytest.raises(ConfigurationValidationError):
            validator.validate(sp, strict_raise=True)

    # 2. Cross-experiment approval reuse, spec tampering after approval, and resume after revoked approval are blocked
    ctrl_a = HumanInterventionController(
        approval_mode="required_for_restricted_actions",
        experiment_id="exp_A",
        spec_sha256="a" * 64,
        target_role="development",
    )
    appr_a = ctrl_a.preapprove("disable_hard_biological_constraints", actor="lead_scientist", reason="dev_ablation")

    ctrl_b = HumanInterventionController(
        approval_mode="required_for_restricted_actions",
        experiment_id="exp_B",
        spec_sha256="b" * 64,
        target_role="development",
    )
    with pytest.raises(RestrictedActionApprovalRequiredError):
        ctrl_b.import_external_approval(appr_a)

    # Spec hash modified after approval
    sp_a = make_workbench_spec("exp_A", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_path / "a"))
    with pytest.raises(RestrictedActionApprovalRequiredError):
        ctrl_a.authorize_runtime_policy(sp_a, current_spec_sha256="c" * 64)

    # Revoking approval blocks resume and runtime authorization
    ctrl_a.revoke_approval(appr_a.request_id, actor="safety_officer", reason="constraint_waiver_withdrawn")
    with pytest.raises(RestrictedActionApprovalRequiredError):
        ctrl_a.request_resume(reason="attempted_resume_after_revocation")
    with pytest.raises(RestrictedActionApprovalRequiredError):
        ctrl_a.authorize_runtime_policy(sp_a, current_spec_sha256="a" * 64)


def test_audit6_complete_resource_accounting_and_explicit_limits(tmp_path: Path, gb1_fast_stack) -> None:
    bundle, prof, comm, cal_fitted = gb1_fast_stack
    validator = ExperimentConfigValidator()

    # Missing explicit resource limits when require_explicit_resource_limits=True fails validation
    sp_bad = make_workbench_spec(
        "res_missing_limits",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "bad_res"),
    )
    sp_bad.budget.require_explicit_resource_limits = True
    with pytest.raises(ConfigurationValidationError):
        validator.validate(sp_bad, strict_raise=True)

    sp_ok = make_workbench_spec(
        "res_complete",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "ok_res"),
        rlae_controller="static_moei",
        unique_candidates=40,
    )
    sp_ok.optimization.max_generations = 2
    sp_ok.budget.require_explicit_resource_limits = True
    sp_ok.budget.max_compute_units = 1000.0
    sp_ok.budget.max_wall_time_sec = 120.0
    sp_ok.budget.max_memory_gb = 24.0
    res = ExperimentOrchestrator(
        sp_ok,
        overrides=DependencyOverrides(
            bundle=bundle,
            structural_profile=prof,
            committee=comm,
            calibrator=cal_fitted,
            pretrained_policy=StaticPolicyBaseline("static_moei"),
        ),
    ).run(posthoc_verify=False)
    required_keys = {
        "peak_ram_used_gb",
        "peak_gpu_vram_mb",
        "cpu_time_sec",
        "gpu_time_sec",
        "wall_time_sec",
        "model_loading_time_sec",
        "structural_eval_time_sec",
        "embedding_time_sec",
        "cache_hits",
        "unique_candidates",
        "disk_consumed_mb",
        "cpu_fallback_events",
        "compute_units_total",
    }
    assert required_keys.issubset(set(res.compute_summary.keys()))
    assert res.compute_summary["wall_time_sec"] > 0.0
    assert res.compute_summary["disk_consumed_mb"] > 0.0
