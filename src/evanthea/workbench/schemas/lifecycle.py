"""Phase 17.2 Experiment Lifecycle Finite-State Machine Schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pydantic import BaseModel, Field


class ExperimentLifecycleState(str, Enum):
    """Canonical 10-state finite-state machine for autonomous EVANTHEA experiments."""

    CREATED = "CREATED"
    VALIDATED = "VALIDATED"
    INITIALIZING = "INITIALIZING"
    READY = "READY"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    RESUMING = "RESUMING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


ALLOWED_LIFECYCLE_TRANSITIONS: dict[ExperimentLifecycleState, set[ExperimentLifecycleState]] = {
    ExperimentLifecycleState.CREATED: {
        ExperimentLifecycleState.VALIDATED,
        ExperimentLifecycleState.FAILED,
        ExperimentLifecycleState.CANCELLED,
    },
    ExperimentLifecycleState.VALIDATED: {
        ExperimentLifecycleState.INITIALIZING,
        ExperimentLifecycleState.RESUMING,
        ExperimentLifecycleState.FAILED,
        ExperimentLifecycleState.CANCELLED,
    },
    ExperimentLifecycleState.INITIALIZING: {
        ExperimentLifecycleState.READY,
        ExperimentLifecycleState.PAUSED,
        ExperimentLifecycleState.FAILED,
        ExperimentLifecycleState.CANCELLED,
    },
    ExperimentLifecycleState.READY: {
        ExperimentLifecycleState.RUNNING,
        ExperimentLifecycleState.PAUSED,
        ExperimentLifecycleState.FAILED,
        ExperimentLifecycleState.CANCELLED,
    },
    ExperimentLifecycleState.RUNNING: {
        ExperimentLifecycleState.PAUSED,
        ExperimentLifecycleState.COMPLETED,
        ExperimentLifecycleState.FAILED,
        ExperimentLifecycleState.CANCELLED,
    },
    ExperimentLifecycleState.PAUSED: {
        ExperimentLifecycleState.RESUMING,
        ExperimentLifecycleState.RUNNING,
        ExperimentLifecycleState.COMPLETED,
        ExperimentLifecycleState.FAILED,
        ExperimentLifecycleState.CANCELLED,
    },
    ExperimentLifecycleState.RESUMING: {
        ExperimentLifecycleState.RUNNING,
        ExperimentLifecycleState.PAUSED,
        ExperimentLifecycleState.COMPLETED,
        ExperimentLifecycleState.FAILED,
        ExperimentLifecycleState.CANCELLED,
    },
    ExperimentLifecycleState.COMPLETED: set(),
    ExperimentLifecycleState.FAILED: {
        ExperimentLifecycleState.RESUMING,
    },
    ExperimentLifecycleState.CANCELLED: set(),
}


class LifecycleTransitionEvent(BaseModel):
    """Immutable audit record of every state transition in an experiment's lifecycle."""

    from_state: ExperimentLifecycleState
    to_state: ExperimentLifecycleState
    reason: str = Field(..., min_length=1)
    generation: int = Field(0, ge=0)
    unique_evaluations: int = Field(0, ge=0)
    timestamp_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    model_config = {"frozen": True, "extra": "forbid"}
