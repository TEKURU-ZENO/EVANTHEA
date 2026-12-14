"""Phase 18 Robustness Tests: Spec Tampering, Revoked Approval & Calibration Insufficiency Guards."""

from __future__ import annotations

from pathlib import Path
import pytest

from evanthea.uncertainty import UncertaintyCalibrationEngine
from evanthea.workbench import (
    ExperimentLifecycleState,
    HumanInterventionController,
    RestrictedActionApprovalRequiredError,
)
from evanthea.workbench.benchmarks import make_workbench_spec


def test_spec_tamper_revocation_and_insufficient_calibration_guards(tmp_path: Path) -> None:
    sp = make_workbench_spec(
        "rob_guard",
        "SPG1_STRSG_Olson_2014",
        "development",
        "blind_library_screening",
        "mutation_order",
        42,
        str(tmp_path / "rob"),
    )
    sha0 = sp.compute_spec_sha256()
    ctrl = HumanInterventionController(
        approval_mode="required_for_restricted_actions",
        experiment_id="rob_guard__s42",
        spec_sha256=sha0,
        target_role="development",
    )
    appr = ctrl.preapprove("disable_hard_biological_constraints", actor="lead")
    sp.budget.unique_candidates = 240
    with pytest.raises(RestrictedActionApprovalRequiredError):
        ctrl.authorize_runtime_policy(sp, sp.compute_spec_sha256())

    # Restore original spec & revoke approval -> blocks resume
    sp.budget.unique_candidates = 180
    ctrl.revoke_approval(appr.request_id, reason="safety_hold")
    with pytest.raises(RestrictedActionApprovalRequiredError):
        ctrl.request_resume(reason="illegal_resume")

    # Calibrator with n=5 samples must stay unfitted -> triggers INSUFFICIENT_DATA cleanly
    cal = UncertaintyCalibrationEngine(method="split_conformal", min_calibration_samples=10).fit(
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.11, 0.19, 0.29, 0.42, 0.48],
        [0.05] * 5,
        split_role="development",
    )
    assert cal.is_fitted is False
    assert cal.calibration_sample_count == 5
