"""Phase 17.8 Close-Out Hardened Unified Execution Authorization & Audited Human Intervention Controller."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from evanthea.workbench.schemas.execution_state import (
    ApprovalRequest,
    HumanInterventionEvent,
    InterventionActionType,
)
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec, HumanApprovalMode, TargetRoleType


class RestrictedActionApprovalRequiredError(PermissionError):
    """Raised when a restricted operation lacks valid, unrevoked, experiment- and spec-bound approval."""


UNRESTRICTED_AUTONOMY_PERMITTED_ROLES: set[TargetRoleType] = {"development"}


class HumanInterventionController:
    """Enforces role-based authorization, experiment/spec-hash-bound approvals, revocation & intervention logs."""

    def __init__(
        self,
        approval_mode: HumanApprovalMode = "required_for_restricted_actions",
        experiment_id: str = "",
        spec_sha256: str = "",
        target_role: TargetRoleType = "development",
    ) -> None:
        self.approval_mode: HumanApprovalMode = approval_mode
        self.experiment_id = experiment_id
        self.spec_sha256 = spec_sha256
        self.target_role: TargetRoleType = target_role
        self.events: List[HumanInterventionEvent] = []
        self.approval_requests: List[ApprovalRequest] = []
        self.pause_requested: bool = False
        self.abort_requested: bool = False
        self.forced_action_index: Optional[int] = None
        self._counter: int = 0

    def bind_experiment(self, experiment_id: str, spec_sha256: str, target_role: TargetRoleType) -> None:
        self.experiment_id = experiment_id
        self.spec_sha256 = spec_sha256
        self.target_role = target_role

    def authorize_runtime_policy(self, spec: ExperimentSpec, current_spec_sha256: str) -> None:
        """Runtime defense-in-depth enforcing target-role boundaries independently of config validation."""
        if current_spec_sha256 != self.spec_sha256:
            raise RestrictedActionApprovalRequiredError(
                f"ExperimentSpec modified after authorization (bound={self.spec_sha256[:12]}, current={current_spec_sha256[:12]})."
            )
        if spec.target.target_role != self.target_role:
            raise RestrictedActionApprovalRequiredError(
                f"Target role tampering blocked (bound='{self.target_role}' vs active='{spec.target.target_role}')."
            )
        if (
            self.approval_mode == "autonomous_unrestricted_dev_only"
            and spec.target.target_role not in UNRESTRICTED_AUTONOMY_PERMITTED_ROLES
        ):
            raise RestrictedActionApprovalRequiredError(
                f"Unrestricted autonomous mode is prohibited at runtime for role '{spec.target.target_role}'."
            )
        # Verify no previously required approval was revoked or invalidated by spec hash mismatch
        for req in self.approval_requests:
            if req.status == "REVOKED":
                raise RestrictedActionApprovalRequiredError(
                    f"Cannot execute/resume: approval '{req.request_id}' for '{req.restricted_operation}' was REVOKED ({req.revoked_reason})."
                )
            if req.status == "APPROVED" and (
                req.experiment_id != self.experiment_id or req.bound_spec_sha256 != current_spec_sha256
            ):
                raise RestrictedActionApprovalRequiredError(
                    f"Cross-experiment or modified-spec approval reuse blocked for '{req.request_id}'."
                )

    def _next_id(self, prefix: str) -> str:
        self._counter += 1
        return f"{prefix}_{self._counter:04d}"

    def _append_event(
        self,
        action: InterventionActionType,
        reason: str,
        actor: str = "human_operator",
        generation: int = 0,
        parameters: Optional[Dict[str, Any]] = None,
    ) -> HumanInterventionEvent:
        ev = HumanInterventionEvent(
            event_id=self._next_id("intv"),
            action=action,
            actor=actor,
            generation=generation,
            reason=reason,
            parameters=parameters or {},
        )
        self.events.append(ev)
        return ev

    def _has_valid_bound_approval(self, restricted_operation: str) -> Optional[ApprovalRequest]:
        for req in self.approval_requests:
            if (
                req.restricted_operation == restricted_operation
                and req.status == "APPROVED"
                and req.experiment_id == self.experiment_id
                and req.bound_spec_sha256 == self.spec_sha256
            ):
                return req
        return None

    def preapprove(
        self,
        restricted_operation: str,
        actor: str = "human_operator",
        reason: str = "preapproved",
        approval_scope: str = "experiment_bound",
    ) -> ApprovalRequest:
        req = ApprovalRequest(
            request_id=self._next_id("appr"),
            experiment_id=self.experiment_id,
            bound_spec_sha256=self.spec_sha256,
            approval_scope=approval_scope,
            restricted_operation=restricted_operation,
            reason=reason,
            generation=0,
            status="APPROVED",
            approved_by=actor,
            decided_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.approval_requests.append(req)
        self._append_event(
            "APPROVE",
            reason=reason,
            actor=actor,
            generation=0,
            parameters={
                "request_id": req.request_id,
                "operation": restricted_operation,
                "experiment_id": self.experiment_id,
                "bound_spec_sha256": self.spec_sha256,
            },
        )
        return req

    def require_approval(
        self,
        restricted_operation: str,
        reason: str,
        generation: int = 0,
        approval_scope: str = "single_operation",
    ) -> ApprovalRequest:
        """Checks whether a restricted action has a valid experiment- & spec-bound approval."""
        if (
            self.approval_mode == "autonomous_unrestricted_dev_only"
            and self.target_role in UNRESTRICTED_AUTONOMY_PERMITTED_ROLES
        ):
            req = ApprovalRequest(
                request_id=self._next_id("appr"),
                experiment_id=self.experiment_id,
                bound_spec_sha256=self.spec_sha256,
                approval_scope="dev_policy_auto",
                restricted_operation=restricted_operation,
                reason=reason,
                generation=generation,
                status="APPROVED",
                approved_by="dev_autonomy_policy",
                decided_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            self.approval_requests.append(req)
            return req

        valid = self._has_valid_bound_approval(restricted_operation)
        if valid is not None:
            return valid

        req = ApprovalRequest(
            request_id=self._next_id("appr"),
            experiment_id=self.experiment_id,
            bound_spec_sha256=self.spec_sha256,
            approval_scope=approval_scope,
            restricted_operation=restricted_operation,
            reason=reason,
            generation=generation,
            status="PENDING",
        )
        self.approval_requests.append(req)
        self.pause_requested = True
        return req

    def import_external_approval(self, foreign_req: ApprovalRequest) -> None:
        """Validates an externally supplied ApprovalRequest against current experiment_id and spec_sha256."""
        if foreign_req.experiment_id != self.experiment_id or foreign_req.bound_spec_sha256 != self.spec_sha256:
            raise RestrictedActionApprovalRequiredError(
                f"Rejected foreign approval '{foreign_req.request_id}': bound to "
                f"({foreign_req.experiment_id}, {foreign_req.bound_spec_sha256[:12]}) != "
                f"({self.experiment_id}, {self.spec_sha256[:12]})."
            )
        if foreign_req.status != "APPROVED":
            raise RestrictedActionApprovalRequiredError(
                f"Rejected non-approved request '{foreign_req.request_id}' (status={foreign_req.status})."
            )
        self.approval_requests.append(foreign_req)

    def approve_request(self, request_id: str, actor: str = "human_operator", reason: str = "approved") -> ApprovalRequest:
        for req in self.approval_requests:
            if req.request_id == request_id:
                if req.experiment_id and req.experiment_id != self.experiment_id:
                    raise RestrictedActionApprovalRequiredError("Cannot approve request belonging to another experiment_id.")
                if req.bound_spec_sha256 and req.bound_spec_sha256 != self.spec_sha256:
                    raise RestrictedActionApprovalRequiredError("Cannot approve request: ExperimentSpec hash changed.")
                req.status = "APPROVED"
                req.approved_by = actor
                req.decided_at_utc = datetime.now(timezone.utc).isoformat()
                self._append_event(
                    "APPROVE",
                    reason=reason,
                    actor=actor,
                    generation=req.generation,
                    parameters={"request_id": request_id, "operation": req.restricted_operation},
                )
                return req
        raise KeyError(f"ApprovalRequest '{request_id}' not found.")

    def revoke_approval(self, request_id: str, actor: str = "human_operator", reason: str = "revoked") -> ApprovalRequest:
        for req in self.approval_requests:
            if req.request_id == request_id:
                req.status = "REVOKED"
                req.revoked_reason = reason
                req.decided_at_utc = datetime.now(timezone.utc).isoformat()
                self.pause_requested = True
                self._append_event(
                    "REVOKE",
                    reason=reason,
                    actor=actor,
                    generation=req.generation,
                    parameters={"request_id": request_id, "operation": req.restricted_operation},
                )
                return req
        raise KeyError(f"ApprovalRequest '{request_id}' not found.")

    def request_pause(self, reason: str, actor: str = "human_operator", generation: int = 0) -> HumanInterventionEvent:
        self.pause_requested = True
        return self._append_event("PAUSE", reason=reason, actor=actor, generation=generation)

    def request_resume(self, reason: str, actor: str = "human_operator", generation: int = 0) -> HumanInterventionEvent:
        for req in self.approval_requests:
            if req.status == "REVOKED":
                raise RestrictedActionApprovalRequiredError(
                    f"Cannot resume experiment after revoked approval '{req.request_id}' ({req.revoked_reason})."
                )
        self.pause_requested = False
        return self._append_event("RESUME", reason=reason, actor=actor, generation=generation)

    def request_abort(self, reason: str, actor: str = "human_operator", generation: int = 0) -> HumanInterventionEvent:
        self.abort_requested = True
        return self._append_event("ABORT", reason=reason, actor=actor, generation=generation)

    def override_strategy(
        self,
        forced_action_index: Optional[int],
        reason: str,
        actor: str = "human_operator",
        generation: int = 0,
    ) -> HumanInterventionEvent:
        self.forced_action_index = forced_action_index
        return self._append_event(
            "OVERRIDE_STRATEGY",
            reason=reason,
            actor=actor,
            generation=generation,
            parameters={"forced_action_index": forced_action_index},
        )
