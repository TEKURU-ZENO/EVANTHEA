"""Phase 17.1–17.3 & 17.8–17.9 tests: ExperimentSpec, validation, FSM, coordination, approvals & dossiers."""

from __future__ import annotations

from pathlib import Path
import pytest

from evanthea.workbench import (
    ConfigurationValidationError,
    DecisionRouter,
    ExperimentConfigLoader,
    ExperimentConfigValidator,
    ExperimentLifecycleManager,
    ExperimentLifecycleState,
    ExperimentOrchestrator,
    InvalidLifecycleTransitionError,
)
from evanthea.workbench.benchmarks import make_workbench_spec
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
import numpy as np


def test_config_loading_validation_and_restricted_boundaries(tmp_path: Path):
    spec, sha = ExperimentConfigLoader.load_file("configs/workbench/default_experiment.yaml")
    assert spec.experiment_name == "evanthea_aew_reference_gfp_blind"
    assert len(sha) == 64

    validator = ExperimentConfigValidator()
    rep = validator.validate(spec)
    assert rep.is_valid

    # Confirmatory frozen YAP1 cannot be reclassified as development
    bad_yap1 = make_workbench_spec(
        "bad_yap1", "YAP1_HUMAN_Araya_2012", "development", "blind_library_screening",
        "mutation_order", 42, str(tmp_path / "bad_yap1"), unique_candidates=40,
    )
    with pytest.raises(ConfigurationValidationError):
        validator.validate(bad_yap1, strict_raise=True)

    # TEM-1 rejects mutation_order (single-mutant-only DMS) and accepts position_held_out
    bad_tem1 = make_workbench_spec(
        "bad_tem1", "BLAT_ECOLX_Firnberg_2014", "external_evaluation", "blind_library_screening",
        "mutation_order", 42, str(tmp_path / "bad_tem1"), unique_candidates=40,
    )
    with pytest.raises(ConfigurationValidationError):
        validator.validate(bad_tem1, strict_raise=True)

    ok_tem1 = make_workbench_spec(
        "ok_tem1", "BLAT_ECOLX_Firnberg_2014", "external_evaluation", "blind_library_screening",
        "position_held_out", 42, str(tmp_path / "ok_tem1"), unique_candidates=40,
    )
    assert validator.validate(ok_tem1).is_valid


def test_lifecycle_fsm_and_human_approval_gate(tmp_path: Path):
    fsm = ExperimentLifecycleManager()
    fsm.transition(ExperimentLifecycleState.VALIDATED, "ok")
    fsm.transition(ExperimentLifecycleState.INITIALIZING, "init")
    fsm.transition(ExperimentLifecycleState.READY, "ready")
    fsm.transition(ExperimentLifecycleState.RUNNING, "run")
    fsm.transition(ExperimentLifecycleState.COMPLETED, "done")
    with pytest.raises(InvalidLifecycleTransitionError):
        fsm.transition(ExperimentLifecycleState.RUNNING, "illegal_restart_from_completed")

    # Restricted operation pauses until approved by human operator
    sp = make_workbench_spec(
        "restricted_test", "YAP1_HUMAN_Araya_2012", "confirmatory_frozen", "unconstrained_de_novo",
        "mutation_order", 42, str(tmp_path / "restricted"),
        rlae_controller="static_moei", si_mode="none", ucal_enabled=False,
        unique_candidates=40, execution_profile="cpu_fallback",
    )
    sp.optimization.disable_hard_biological_constraints = True

    orch = ExperimentOrchestrator(sp)
    paused_res = orch.run(posthoc_verify=False)
    assert paused_res.final_state == ExperimentLifecycleState.PAUSED
    assert len(paused_res.approval_requests) == 1
    req_id = paused_res.approval_requests[0].request_id
    assert paused_res.approval_requests[0].status == "PENDING"

    # Approve and resume cleanly; verify computational dossiers remain UNMEASURED when posthoc_verify=False
    orch.intervention_ctrl.approve_request(req_id, actor="lead_scientist", reason="approved_constraint_ablation")
    orch.intervention_ctrl.request_resume(reason="continue_after_approval", actor="lead_scientist")
    done_res = orch.run(posthoc_verify=False)
    assert done_res.final_state == ExperimentLifecycleState.COMPLETED
    assert done_res.unique_evaluations == 40
    assert all(d.experimental_verification_status == "UNMEASURED" and d.posthoc_experimental_score is None for d in done_res.dossiers)


def test_decision_router_conflict_resolution():
    router = DecisionRouter(adaptive_coordination=True)
    greedy_pol = StaticPolicyBaseline("static_greedy")  # let's test action 1 conflict resolution via custom stub

    class _Action1Stub(StaticPolicyBaseline):
        def select_action(self, pomdp_obs, markov_obs, info=None, deterministic=True):
            return 1, {}

    dec = router.route_generation_decision(
        generation=3,
        policy=_Action1Stub("static_moei"),
        pomdp_obs=np.zeros(84, dtype=np.float32),
        markov_obs=np.zeros(28, dtype=np.float32),
        env_info={
            "active_learning_telemetry": {
                "al_ood_fraction": 0.80,
                "al_calibration_drift_z": 2.6,
                "al_remaining_budget_frac": 0.15,
            },
            "structural_telemetry": {"si_disruption_hotspot_frac": 0.1},
        },
        default_acquisition_strategy="uncertainty_sampling",
        ucal_enabled=True,
    )
    assert dec.final_action_index == 0
    assert dec.active_acquisition_strategy == "hybrid_ucal"
    assert len(dec.conflict_resolutions) == 2


def test_decision_router_reads_live_phase15_16_telemetry_keys():
    router = DecisionRouter(adaptive_coordination=True)

    class _Action4Stub(StaticPolicyBaseline):
        def select_action(self, pomdp_obs, markov_obs, info=None, deterministic=True):
            return 4, {}

    dec = router.route_generation_decision(
        generation=8,
        policy=_Action4Stub("static_moei"),
        pomdp_obs=np.zeros(84, dtype=np.float32),
        markov_obs=np.zeros(28, dtype=np.float32),
        env_info={
            "active_learning_telemetry": {
                "al_ood_rate": 0.72,
                "al_cal_drift": 2.4,
                "al_budget_rem_frac": 0.12,
            },
            "structural_telemetry": {"struct_disruption_rate": 0.65},
        },
        default_acquisition_strategy="hybrid_ucal",
        ucal_enabled=True,
    )
    assert set(dec.triggers_detected) == {
        "TRIGGER_OOD_HIGH",
        "TRIGGER_CALIBRATION_DRIFT",
        "TRIGGER_STRUCTURAL_DISRUPTION",
        "TRIGGER_TERMINAL_BUDGET",
    }
    assert dec.final_action_index == 0
    assert dec.active_acquisition_strategy == "hybrid_ucal"
    assert dec.trigger_telemetry_observed["remaining_budget_fraction"] == 0.12
    assert dec.trigger_telemetry_observed["ood_fraction"] == 0.72
