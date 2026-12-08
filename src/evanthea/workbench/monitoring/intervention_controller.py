"""Phase 17.8 Human Oversight, Approval Checkpoints & Audited Intervention Controller."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from evanthea.workbench.schemas.execution_state import (
    ApprovalRequest,
    HumanInterventionEvent,
    InterventionActionType,
)
from evanthea.workbench.schemas.experiment_spec import HumanApprovalMode


class RestrictedActionApprovalRequiredError(PermissionError):
    """Raised when a restricted operation lacks required human approval."""


class HumanInterventionController:
    """Enforces human approval boundaries and records every manual intervention as an immutable audit event."""

    def __init__(self, approval_mode: HumanApprovalMode = "required_for_restricted_actions") -> None:
        self.approval_mode: HumanApprovalMode = approval_mode
        self.events: List[HumanInterventionEvent] = []
        self.approval_requests: List[ApprovalRequest] = []
        self.preapproved_operations: set[str] = set()
        self.pause_requested: bool = False
        self.abort_requested: bool = False
        self.forced_action_index: Optional[int] = None
        self._counter: int = 0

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

    def preapprove(self, restricted_operation: str, actor: str = "human_operator", reason: str = "preapproved") -> None:
        self.preapproved_operations.add(restricted_operation)
        req = ApprovalRequest(
            request_id=self._next_id("appr"),
            restricted_operation=restricted_operation,
            reason=reason,
            generation=0,
            status="APPROVED",
            approved_by=actor,
            decided_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        self.approval_requests.append(req)
        self._append_event("APPROVE", reason=reason, actor=actor, generation=0, parameters={"operation": restricted_operation})

    def require_approval(self, restricted_operation: str, reason: str, generation: int = 0) -> ApprovalRequest:
        """Checks whether a restricted action is approved; creates PENDING request if not."""
        if self.approval_mode == "autonomous_unrestricted_dev_only" or restricted_operation in self.preapproved_operations:
            req = ApprovalRequest(
                request_id=self._next_id("appr"),
                restricted_operation=restricted_operation,
                reason=reason,
                generation=generation,
                status="APPROVED",
                approved_by="policy_or_preapproval",
                decided_at_utc=datetime.now(timezone.utc).isoformat(),
            )
            self.approval_requests.append(req)
            return req

        for existing in self.approval_requests:
            if existing.restricted_operation == restricted_operation and existing.status == "APPROVED":
                return existing

        req = ApprovalRequest(
            request_id=self._next_id("appr"),
            restricted_operation=restricted_operation,
            reason=reason,
            generation=generation,
            status="PENDING",
        )
        self.approval_requests.append(req)
        self.pause_requested = True
        return req

    def approve_request(self, request_id: str, actor: str = "human_operator", reason: str = "approved") -> ApprovalRequest:
        for req in self.approval_requests:
            if req.request_id == request_id:
                req.status = "APPROVED"
                req.approved_by = actor
                req.decided_at_utc = datetime.now(timezone.utc).isoformat()
                self.preapproved_operations.add(req.restricted_operation)
                self._append_event(
                    "APPROVE",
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
