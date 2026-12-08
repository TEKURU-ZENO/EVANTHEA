"""Phase 17.2 Experiment Lifecycle Finite-State Machine Controller."""

from __future__ import annotations

from typing import List

from evanthea.workbench.schemas.lifecycle import (
    ALLOWED_LIFECYCLE_TRANSITIONS,
    ExperimentLifecycleState,
    LifecycleTransitionEvent,
)


class InvalidLifecycleTransitionError(RuntimeError):
    """Raised when attempting an illegal transition in ExperimentLifecycleState."""


class ExperimentLifecycleManager:
    """Enforces allowed state transitions and maintains an immutable transition audit log."""

    def __init__(self, initial_state: ExperimentLifecycleState = ExperimentLifecycleState.CREATED) -> None:
        self.state: ExperimentLifecycleState = initial_state
        self.events: List[LifecycleTransitionEvent] = []

    def transition(
        self,
        to_state: ExperimentLifecycleState,
        reason: str,
        generation: int = 0,
        unique_evaluations: int = 0,
    ) -> LifecycleTransitionEvent:
        if to_state == self.state:
            ev = LifecycleTransitionEvent(
                from_state=self.state,
                to_state=to_state,
                reason=reason,
                generation=generation,
                unique_evaluations=unique_evaluations,
            )
            self.events.append(ev)
            return ev

        allowed = ALLOWED_LIFECYCLE_TRANSITIONS.get(self.state, set())
        if to_state not in allowed:
            raise InvalidLifecycleTransitionError(
                f"Illegal lifecycle transition: {self.state.value} -> {to_state.value} (reason='{reason}')."
            )
        ev = LifecycleTransitionEvent(
            from_state=self.state,
            to_state=to_state,
            reason=reason,
            generation=generation,
            unique_evaluations=unique_evaluations,
        )
        self.state = to_state
        self.events.append(ev)
        return ev
