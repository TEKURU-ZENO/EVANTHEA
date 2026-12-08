"""Phase 17.8 Experiment Progress, Uncertainty Drift & Structural Coverage Monitor."""

from __future__ import annotations

from typing import Dict, List

from evanthea.workbench.schemas.execution_state import GenerationTelemetrySnapshot, ResourceSnapshot


class ExperimentMonitor:
    """Collects per-generation telemetry, detects OOD/calibration drift, and emits structured alerts."""

    def __init__(
        self,
        ood_drift_warn_threshold: float = 0.50,
        min_structural_coverage_warn: float = 0.25,
    ) -> None:
        self.ood_drift_warn_threshold = float(ood_drift_warn_threshold)
        self.min_structural_coverage_warn = float(min_structural_coverage_warn)
        self.telemetry: List[GenerationTelemetrySnapshot] = []
        self.resource_history: List[ResourceSnapshot] = []
        self.alerts: List[str] = []
        self.failure_notifications: List[str] = []

    def record_generation(
        self,
        snap: GenerationTelemetrySnapshot,
        resource_snap: ResourceSnapshot,
        structural_enabled: bool = False,
    ) -> None:
        self.telemetry.append(snap)
        self.resource_history.append(resource_snap)

        if snap.ood_candidate_fraction >= self.ood_drift_warn_threshold:
            self.alerts.append(
                f"gen={snap.generation}: high_ood_drift fraction={snap.ood_candidate_fraction:.2f}"
            )
        if structural_enabled and snap.structural_coverage_fraction < self.min_structural_coverage_warn:
            self.alerts.append(
                f"gen={snap.generation}: low_structural_coverage={snap.structural_coverage_fraction:.2f}"
            )
        for w in resource_snap.warnings:
            self.alerts.append(f"gen={snap.generation}: resource_warning={w}")

    def notify_failure(self, stage: str, message: str) -> None:
        self.failure_notifications.append(f"[{stage}] {message}")

    def summary(self) -> Dict[str, object]:
        return {
            "generations_recorded": len(self.telemetry),
            "alert_count": len(self.alerts),
            "failure_count": len(self.failure_notifications),
            "latest_hv": self.telemetry[-1].hypervolume if self.telemetry else 0.0,
            "best_hv": max((t.best_hypervolume for t in self.telemetry), default=0.0),
            "alerts": list(self.alerts),
            "failures": list(self.failure_notifications),
        }
