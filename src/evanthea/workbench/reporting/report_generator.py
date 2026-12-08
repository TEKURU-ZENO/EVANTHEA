"""Phase 17.9 Close-Out Hardened Reproducible Scientific Experiment Report Generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from evanthea.workbench.coordination.decision_router import CoordinationDecision
from evanthea.workbench.schemas.execution_state import (
    ApprovalRequest,
    CandidateDossierRecord,
    GenerationTelemetrySnapshot,
    HumanInterventionEvent,
)
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec
from evanthea.workbench.schemas.lifecycle import ExperimentLifecycleState, LifecycleTransitionEvent


class AutonomousExperimentResult(BaseModel):
    """Complete reproducible record of a completed, paused, cancelled, or failed AEW experiment."""

    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    experiment_name: str
    spec_sha256: str
    dataset_id: str
    target_role: str
    evaluation_track: str
    seed: int
    final_state: ExperimentLifecycleState
    stopping_reason: str
    generations_completed: int
    unique_evaluations: int
    cache_hits: int
    duplicate_submissions_prevented: int
    compute_units_total: float
    wall_time_sec: float
    hypervolume_final: float
    hypervolume_4d_core: float
    archive_size: int
    hamming_diversity: float
    hard_feasible_rate: float
    soft_feasible_rate: float
    measured_coverage_posthoc: Optional[float] = None
    measured_function_mean_posthoc: Optional[float] = None
    measured_function_top1_posthoc: Optional[float] = None
    resumed_from_checkpoint: bool = False
    used_backup_checkpoint: bool = False
    compute_summary: Dict[str, float] = Field(default_factory=dict)
    evaluation_ledger_counts: Dict[str, int] = Field(default_factory=dict)
    state_hashes: Dict[str, str] = Field(default_factory=dict)
    provenance_audit_summary: Dict[str, Any] = Field(default_factory=dict)
    dossiers: List[CandidateDossierRecord] = Field(default_factory=list)
    coordination_decisions: List[CoordinationDecision] = Field(default_factory=list)
    telemetry: List[GenerationTelemetrySnapshot] = Field(default_factory=list)
    lifecycle_events: List[LifecycleTransitionEvent] = Field(default_factory=list)
    interventions: List[HumanInterventionEvent] = Field(default_factory=list)
    approval_requests: List[ApprovalRequest] = Field(default_factory=list)
    alerts: List[str] = Field(default_factory=list)
    failures: List[str] = Field(default_factory=list)
    degraded_events: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    report_paths: Dict[str, str] = Field(default_factory=dict)


class ScientificReportGenerator:
    """Serializes JSON, candidate dossier, and Markdown scientific reports for every AEW execution."""

    @staticmethod
    def write_reports(spec: ExperimentSpec, result: AutonomousExperimentResult) -> AutonomousExperimentResult:
        out_dir = Path(spec.execution.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        json_path = out_dir / "experiment_report.json"
        dossiers_path = out_dir / "candidate_dossiers.json"
        md_path = out_dir / "experiment_summary.md"

        paths = {
            "report_json": str(json_path),
            "dossiers_json": str(dossiers_path),
            "summary_markdown": str(md_path),
        }
        updated = result.model_copy(update={"report_paths": paths})

        json_path.write_text(
            json.dumps(updated.model_dump(mode="json"), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        dossiers_path.write_text(
            json.dumps([d.model_dump(mode="json") for d in updated.dossiers], indent=2, sort_keys=True),
            encoding="utf-8",
        )

        lines: List[str] = [
            f"# EVANTHEA Autonomous Experiment Report: `{updated.experiment_name}`",
            "",
            f"- **Experiment ID**: `{updated.experiment_id}` | **Spec SHA-256**: `{updated.spec_sha256[:16]}...`",
            f"- **Target**: `{updated.dataset_id}` (`{updated.target_role}`) | **Track**: `{updated.evaluation_track}` | **Seed**: `{updated.seed}`",
            f"- **Final Lifecycle State**: `{updated.final_state.value}` (`{updated.stopping_reason}`)",
            f"- **Evaluations**: `{updated.unique_evaluations}` unique | `{updated.cache_hits}` cache hits | `{updated.duplicate_submissions_prevented}` duplicates prevented",
            f"- **Compute**: `{updated.compute_units_total:.2f}` units | `{updated.wall_time_sec:.2f}s` wall time",
            f"- **Optimization**: Final HV = `{updated.hypervolume_final:.4f}` | 4D Core HV = `{updated.hypervolume_4d_core:.4f}` | Archive = `{updated.archive_size}` | Diversity = `{updated.hamming_diversity:.4f}` | Hard Feasible = `{updated.hard_feasible_rate:.3f}`",
        ]
        if updated.state_hashes:
            lines.append(
                f"- **Final Canonical State SHA-256**: `{updated.state_hashes.get('final_experiment_state_sha256', '')[:16]}...` | "
                f"**Complete Dossier SHA-256**: `{updated.state_hashes.get('complete_candidate_dossier_sha256', '')[:16]}...`"
            )
        if updated.measured_coverage_posthoc is not None:
            lines.append(
                f"- **Post-Hoc Assay Audit (Strict Exact-Match)**: Coverage = `{updated.measured_coverage_posthoc:.3f}` | Mean = `{updated.measured_function_mean_posthoc}` | Top-1 = `{updated.measured_function_top1_posthoc}`"
            )
        lines.extend(["", "## Pareto Candidate Portfolio (Computational Predictions vs Post-Hoc Assay Status)", ""])
        lines.append(
            "| Portfolio # | Role | Pareto Tier | Fn Rank | Variant | Mutations | Pred Function | Struct Class | Prediction Interval (Status) | Post-Hoc Assay Status |"
        )
        lines.append("|---:|---|---:|---:|---|---|---:|---|---|---|")
        for d in updated.dossiers[:10]:
            fn = d.computational_objectives.get("predicted_function", 0.0)
            pi = d.prediction_interval
            if pi.lower_bound is not None and pi.upper_bound is not None:
                iv_str = f"[{pi.lower_bound:.3f}, {pi.upper_bound:.3f}] ({pi.calibration_status})"
            else:
                iv_str = f"N/A ({pi.calibration_status})"
            ver = (
                f"{d.experimental_verification_status} ({d.posthoc_experimental_score:.3f})"
                if d.posthoc_experimental_score is not None
                else d.experimental_verification_status
            )
            lines.append(
                f"| {d.portfolio_index} | `{d.portfolio_role}` | {d.rankings.pareto_front_rank} | {d.rankings.predicted_function_rank} | "
                f"`{d.variant_id}` | `{d.canonical_mutations}` | `{fn:.4f}` | `{d.structural_evidence_class}` | `{iv_str}` | `{ver}` |"
            )

        if updated.interventions:
            lines.extend(["", "## Human Oversight & Intervention Audit Log", ""])
            for ev in updated.interventions:
                lines.append(f"- `{ev.timestamp_utc}` [`{ev.action}`] gen={ev.generation} actor=`{ev.actor}`: {ev.reason}")

        if updated.limitations or updated.degraded_events or updated.failures:
            lines.extend(["", "## Limitations, Degradations & Failure Notices", ""])
            for lim in updated.limitations:
                lines.append(f"- Limitation: {lim}")
            for deg in updated.degraded_events:
                lines.append(f"- Degraded Event: {deg}")
            for fail in updated.failures:
                lines.append(f"- Failure Notice: {fail}")

        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return updated
