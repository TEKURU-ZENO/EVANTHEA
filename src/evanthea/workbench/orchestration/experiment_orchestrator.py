"""Phase 17.2 Central Autonomous Experiment Orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

from evanthea.evolution.individual import Individual
from evanthea.optimization.pareto.indicators import compute_safe_hypervolume
from evanthea.workbench.configuration.config_loader import ExperimentConfigLoader
from evanthea.workbench.configuration.config_validator import ExperimentConfigValidator
from evanthea.workbench.monitoring.experiment_monitor import ExperimentMonitor
from evanthea.workbench.monitoring.intervention_controller import HumanInterventionController
from evanthea.workbench.orchestration.dependency_resolver import (
    DependencyOverrides,
    DependencyResolver,
    ResolvedWorkbenchStack,
)
from evanthea.workbench.orchestration.lifecycle_manager import ExperimentLifecycleManager
from evanthea.workbench.reporting.provenance_auditor import ScientificProvenanceAuditor
from evanthea.workbench.reporting.report_generator import (
    AutonomousExperimentResult,
    ScientificReportGenerator,
)
from evanthea.workbench.resources.compute_manager import ComputeResourceManager
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec
from evanthea.workbench.schemas.lifecycle import ExperimentLifecycleState
from evanthea.workbench.state.canonical_state import build_canonical_experiment_state
from evanthea.workbench.state.state_manager import ExperimentStateManager


class ExperimentOrchestrator:
    """Autonomous control plane managing configuration, initialization, execution, checkpoints, oversight & reporting."""

    def __init__(
        self,
        spec: ExperimentSpec,
        overrides: Optional[DependencyOverrides] = None,
    ) -> None:
        self.spec = spec
        self.spec_sha256 = spec.compute_spec_sha256()
        self.experiment_id = f"{spec.experiment_name}__s{spec.seed}__{self.spec_sha256[:10]}"
        self.overrides = overrides or DependencyOverrides()

        self.lifecycle = ExperimentLifecycleManager(ExperimentLifecycleState.CREATED)
        self.monitor = ExperimentMonitor()
        self.intervention_ctrl = HumanInterventionController(
            approval_mode=spec.execution.human_approval_mode,
            experiment_id=self.experiment_id,
            spec_sha256=self.spec_sha256,
            target_role=spec.target.target_role,
        )
        self.compute_manager = ComputeResourceManager(
            max_unique_candidates=spec.budget.unique_candidates,
            max_compute_units=spec.budget.max_compute_units,
            max_wall_time_sec=spec.budget.max_wall_time_sec,
            max_memory_gb=spec.budget.max_memory_gb,
            max_gpu_memory_gb=spec.budget.max_gpu_memory_gb,
            execution_profile=spec.execution.execution_profile,
        )
        self.state_manager = ExperimentStateManager(
            output_dir=spec.execution.output_dir,
            persist_sqlite=spec.execution.persist_sqlite_memory,
            strict_persistence=spec.execution.strict_persistence,
            resume_policy=spec.execution.resume_policy,
            sqlite_store_factory=self.overrides.sqlite_store_factory,
        )
        self.stack: Optional[ResolvedWorkbenchStack] = None
        self._resumed: bool = False
        self._used_backup_ckpt: bool = False

    @classmethod
    def from_file(
        cls,
        config_path: Union[Path, str],
        overrides: Optional[DependencyOverrides] = None,
    ) -> "ExperimentOrchestrator":
        spec, _ = ExperimentConfigLoader.load_file(config_path)
        return cls(spec=spec, overrides=overrides)

    def validate(self) -> bool:
        validator = ExperimentConfigValidator(registry_path=self.overrides.registry_path)
        try:
            rep = validator.validate(self.spec, strict_raise=True)
        except Exception as exc:
            self.monitor.notify_failure("config_validation", str(exc))
            self.lifecycle.transition(ExperimentLifecycleState.FAILED, reason=f"validation_failed: {exc}")
            return False

        self.lifecycle.transition(ExperimentLifecycleState.VALIDATED, reason="spec_validated")
        for op in rep.restricted_operations_detected:
            self.intervention_ctrl.require_approval(
                restricted_operation=op,
                reason=f"Restricted configuration setting '{op}' detected during validation.",
                generation=0,
            )
        return True

    def initialize(self) -> bool:
        if self.lifecycle.state == ExperimentLifecycleState.CREATED:
            if not self.validate():
                return False

        if self.lifecycle.state not in {ExperimentLifecycleState.VALIDATED, ExperimentLifecycleState.RESUMING}:
            return False

        if self.lifecycle.state == ExperimentLifecycleState.VALIDATED:
            self.lifecycle.transition(ExperimentLifecycleState.INITIALIZING, reason="resolving_dependencies")

        if self.intervention_ctrl.pause_requested:
            self.lifecycle.transition(ExperimentLifecycleState.PAUSED, reason="awaiting_human_approval_before_init")
            return False

        try:
            self.intervention_ctrl.authorize_runtime_policy(self.spec, self.spec.compute_spec_sha256())
            self.stack = DependencyResolver.resolve(
                experiment_id=self.experiment_id,
                spec=self.spec,
                spec_sha256=self.spec_sha256,
                compute_manager=self.compute_manager,
                state_manager=self.state_manager,
                monitor=self.monitor,
                intervention_ctrl=self.intervention_ctrl,
                overrides=self.overrides,
            )
            if self.lifecycle.state == ExperimentLifecycleState.INITIALIZING:
                self.lifecycle.transition(ExperimentLifecycleState.READY, reason="dependencies_initialized")
            return True
        except Exception as exc:
            self.monitor.notify_failure("dependency_initialization", str(exc))
            self.lifecycle.transition(ExperimentLifecycleState.FAILED, reason=f"init_failed: {exc}")
            return False

    def resume_from_checkpoint(self, checkpoint_path: Optional[Union[Path, str]] = None) -> bool:
        """Restores experiment state from an atomic SHA-256 checkpoint without duplicating evaluations."""
        if self.lifecycle.state == ExperimentLifecycleState.CREATED:
            if not self.validate():
                return False

        self.lifecycle.transition(ExperimentLifecycleState.RESUMING, reason="loading_checkpoint_for_resume")
        try:
            self.intervention_ctrl.authorize_runtime_policy(self.spec, self.spec.compute_spec_sha256())
            envelope, used_backup = self.state_manager.load_for_resume(
                expected_spec_sha256=self.spec_sha256,
                explicit_checkpoint=checkpoint_path,
            )
            if self.stack is None:
                if not self.initialize():
                    return False
            assert self.stack is not None
            self.stack.engine.restore_from_checkpoint_envelope(envelope)
            # Re-verify restored approvals have not been revoked or tampered
            self.intervention_ctrl.authorize_runtime_policy(self.spec, self.spec.compute_spec_sha256())
            self._resumed = True
            self._used_backup_ckpt = used_backup
            self.intervention_ctrl.pause_requested = False
            return True
        except Exception as exc:
            self.monitor.notify_failure("checkpoint_recovery", str(exc))
            self.lifecycle.transition(ExperimentLifecycleState.FAILED, reason=f"recovery_failed: {exc}")
            return False

    def run(
        self,
        stop_after_generation: Optional[int] = None,
        auto_resume_if_checkpoint_exists: bool = False,
        posthoc_verify: bool = False,
    ) -> AutonomousExperimentResult:
        """Executes (or resumes) the autonomous experiment lifecycle and writes reproducible reports."""
        try:
            if auto_resume_if_checkpoint_exists and self.state_manager.has_checkpoint() and not self._resumed:
                if not self.resume_from_checkpoint():
                    return self._finalize_report(stopping_reason="recovery_failed", posthoc_verify=False)

            if self.lifecycle.state == ExperimentLifecycleState.CREATED:
                if not self.validate():
                    return self._finalize_report(stopping_reason="validation_failed", posthoc_verify=False)

            if self.lifecycle.state == ExperimentLifecycleState.PAUSED and not self.intervention_ctrl.pause_requested:
                self.lifecycle.transition(ExperimentLifecycleState.RESUMING, reason="operator_resumed")

            if self.stack is None and self.lifecycle.state in {ExperimentLifecycleState.VALIDATED, ExperimentLifecycleState.RESUMING}:
                if not self.initialize():
                    reason = "awaiting_human_approval" if self.lifecycle.state == ExperimentLifecycleState.PAUSED else "initialization_failed"
                    return self._finalize_report(stopping_reason=reason, posthoc_verify=False)

            if self.lifecycle.state == ExperimentLifecycleState.PAUSED:
                return self._finalize_report(stopping_reason="paused_pending_approval", posthoc_verify=False)

            assert self.stack is not None
            eng = self.stack.engine

            if self.lifecycle.state == ExperimentLifecycleState.READY:
                self.lifecycle.transition(ExperimentLifecycleState.RUNNING, reason="starting_generation_zero")
                eng.initialize_generation_zero(seed=self.spec.seed)
                if self.spec.execution.checkpointing_enabled:
                    self._save_current_checkpoint()
            elif self.lifecycle.state == ExperimentLifecycleState.RESUMING:
                if eng.env.population is None:
                    self.lifecycle.transition(ExperimentLifecycleState.RUNNING, reason="starting_generation_zero_after_approval")
                    eng.initialize_generation_zero(seed=self.spec.seed)
                    if self.spec.execution.checkpointing_enabled:
                        self._save_current_checkpoint()
                else:
                    self.lifecycle.transition(
                        ExperimentLifecycleState.RUNNING,
                        reason=f"resumed_at_generation_{eng.env.generation}",
                        generation=eng.env.generation,
                        unique_evaluations=eng.env.budget_used,
                    )

            # Check immediate budget / early stop right after Gen 0 or resume
            stop_now, mgr_reason = self.compute_manager.should_stop()
            if stop_now or eng.env.generation >= self.spec.optimization.max_generations:
                final_reason = mgr_reason or "max_generations_reached"
                self.lifecycle.transition(
                    ExperimentLifecycleState.COMPLETED,
                    reason=final_reason,
                    generation=eng.env.generation,
                    unique_evaluations=eng.env.budget_used,
                )
                if self.spec.execution.checkpointing_enabled:
                    self._save_current_checkpoint()
                return self._finalize_report(stopping_reason=final_reason, posthoc_verify=posthoc_verify)

            while self.lifecycle.state == ExperimentLifecycleState.RUNNING:
                self.intervention_ctrl.authorize_runtime_policy(self.spec, self.spec.compute_spec_sha256())
                if self.intervention_ctrl.abort_requested:
                    self.lifecycle.transition(
                        ExperimentLifecycleState.CANCELLED,
                        reason="human_abort_requested",
                        generation=eng.env.generation,
                        unique_evaluations=eng.env.budget_used,
                    )
                    if self.spec.execution.checkpointing_enabled:
                        self._save_current_checkpoint()
                    return self._finalize_report(stopping_reason="cancelled_by_human", posthoc_verify=posthoc_verify)

                if self.spec.execution.human_approval_mode == "always_require_generation_approval":
                    req = self.intervention_ctrl.require_approval(
                        restricted_operation=f"advance_to_gen_{eng.env.generation + 1}",
                        reason="Per-generation approval required by policy.",
                        generation=eng.env.generation,
                    )
                    if req.status != "APPROVED":
                        self.lifecycle.transition(
                            ExperimentLifecycleState.PAUSED,
                            reason=f"awaiting_generation_approval_{req.request_id}",
                            generation=eng.env.generation,
                            unique_evaluations=eng.env.budget_used,
                        )
                        if self.spec.execution.checkpointing_enabled:
                            self._save_current_checkpoint()
                        return self._finalize_report(stopping_reason="paused_for_generation_approval", posthoc_verify=False)

                if self.intervention_ctrl.pause_requested:
                    self.lifecycle.transition(
                        ExperimentLifecycleState.PAUSED,
                        reason="human_pause_requested",
                        generation=eng.env.generation,
                        unique_evaluations=eng.env.budget_used,
                    )
                    if self.spec.execution.checkpointing_enabled:
                        self._save_current_checkpoint()
                    return self._finalize_report(stopping_reason="paused_by_human", posthoc_verify=False)

                if stop_after_generation is not None and eng.env.generation >= stop_after_generation:
                    self.lifecycle.transition(
                        ExperimentLifecycleState.PAUSED,
                        reason=f"stopped_at_requested_generation_{stop_after_generation}",
                        generation=eng.env.generation,
                        unique_evaluations=eng.env.budget_used,
                    )
                    if self.spec.execution.checkpointing_enabled:
                        self._save_current_checkpoint()
                    return self._finalize_report(
                        stopping_reason=f"paused_at_generation_{stop_after_generation}",
                        posthoc_verify=False,
                    )

                done, step_reason = eng.step_one_generation()

                if (
                    self.spec.budget.stagnation_patience is not None
                    and eng.env.stagnant_gens >= self.spec.budget.stagnation_patience
                ):
                    done = True
                    step_reason = "stagnation_patience_reached"

                if self.spec.execution.checkpointing_enabled and (
                    done or (eng.env.generation % self.spec.execution.checkpoint_every_n_gens == 0)
                ):
                    self._save_current_checkpoint()

                if done:
                    is_resource_limit = step_reason in {
                        "compute_budget_exhausted",
                        "wall_time_timeout_exhausted",
                        "gpu_memory_limit_exhausted",
                    }
                    terminal_state = (
                        ExperimentLifecycleState.FAILED
                        if (is_resource_limit and self.spec.budget.on_budget_exhaustion == "fail_hard")
                        else ExperimentLifecycleState.COMPLETED
                    )
                    self.lifecycle.transition(
                        terminal_state,
                        reason=step_reason,
                        generation=eng.env.generation,
                        unique_evaluations=eng.env.budget_used,
                    )
                    if self.spec.execution.checkpointing_enabled:
                        self._save_current_checkpoint()
                    return self._finalize_report(stopping_reason=step_reason, posthoc_verify=posthoc_verify)

            return self._finalize_report(stopping_reason=eng.stopping_reason or "stopped", posthoc_verify=posthoc_verify)
        except Exception as exc:
            self.monitor.notify_failure("runtime_execution", str(exc))
            if self.lifecycle.state not in {ExperimentLifecycleState.FAILED, ExperimentLifecycleState.CANCELLED}:
                gen = self.stack.engine.env.generation if self.stack else 0
                evals = self.stack.engine.env.budget_used if self.stack else 0
                self.lifecycle.transition(
                    ExperimentLifecycleState.FAILED,
                    reason=f"runtime_exception: {exc}",
                    generation=gen,
                    unique_evaluations=evals,
                )
            return self._finalize_report(stopping_reason=f"failed: {exc}", posthoc_verify=False)
        finally:
            self.state_manager.close()

    def _save_current_checkpoint(self) -> None:
        if self.stack is None:
            return
        envelope = self.stack.engine.export_checkpoint_envelope(
            lifecycle_state=self.lifecycle.state,
            lifecycle_events=self.lifecycle.events,
        )
        self.state_manager.save_checkpoint(envelope)

    def _finalize_report(self, stopping_reason: str, posthoc_verify: bool) -> AutonomousExperimentResult:
        limitations = [
            "Computational scores represent model/structural inferences; wet-lab validation remains Phase 19+."
        ]
        if self.lifecycle.state != ExperimentLifecycleState.COMPLETED:
            limitations.append(f"Experiment ended in non-completed state '{self.lifecycle.state.value}' ({stopping_reason}).")
        if stopping_reason in {"compute_budget_exhausted", "wall_time_timeout_exhausted"}:
            limitations.append(f"Execution stopped gracefully under resource limit ({stopping_reason}) prior to full candidate budget.")

        full_res_report = self.compute_manager.complete_resource_report(self.state_manager.output_dir)
        ledger_counts = self.compute_manager.ledger_status_counts()

        if self.stack is None or self.stack.engine.env.archive_mgr is None:
            empty_res = AutonomousExperimentResult(
                experiment_id=self.experiment_id,
                experiment_name=self.spec.experiment_name,
                spec_sha256=self.spec_sha256,
                dataset_id=self.spec.target.dataset_id,
                target_role=self.spec.target.target_role,
                evaluation_track=self.spec.target.evaluation_track,
                seed=self.spec.seed,
                final_state=self.lifecycle.state,
                stopping_reason=stopping_reason,
                generations_completed=0,
                unique_evaluations=0,
                cache_hits=0,
                duplicate_submissions_prevented=self.compute_manager.duplicate_submissions_prevented,
                compute_units_total=round(self.compute_manager.tracker.compute_units_total, 4),
                wall_time_sec=round(self.compute_manager.elapsed_sec(), 4),
                hypervolume_final=0.0,
                hypervolume_4d_core=0.0,
                archive_size=0,
                hamming_diversity=0.0,
                hard_feasible_rate=0.0,
                soft_feasible_rate=0.0,
                resumed_from_checkpoint=self._resumed,
                used_backup_checkpoint=self._used_backup_ckpt,
                compute_summary=full_res_report,
                evaluation_ledger_counts=ledger_counts,
                lifecycle_events=list(self.lifecycle.events),
                interventions=list(self.intervention_ctrl.events),
                approval_requests=list(self.intervention_ctrl.approval_requests),
                alerts=list(self.monitor.alerts),
                failures=list(self.monitor.failure_notifications),
                degraded_events=list(
                    dict.fromkeys(
                        self.compute_manager.degraded_events
                        + self.state_manager.degraded_events
                        + self.state_manager.recovery_mgr.recovery_notes
                    )
                ),
                limitations=limitations,
            )
            return ScientificReportGenerator.write_reports(self.spec, empty_res)

        eng = self.stack.engine
        mo_rec, front = eng.env.finalize_episode_record(
            condition_name=self.spec.experiment_name,
            experiment_family="algorithm_benchmark",
        )
        core_inds = [
            Individual(variant=ind.variant, is_feasible=True, objectives_vector=list(ind.objectives_vector[:4]))
            for ind in front
            if ind.is_feasible and ind.objectives_vector is not None
        ]
        hv_4d = compute_safe_hypervolume(core_inds, reference_point=[-0.5] * 4, n_mc_samples=4000, seed=self.spec.seed)

        acq_decs = list(eng.env.acquisition_engine.decisions) if eng.env.acquisition_engine is not None else []
        dossiers = self.stack.dossier_engine.build_dossiers(
            candidates=front,
            acquisition_decisions=acq_decs,
            exact_evaluator=self.stack.bundle.exact_eval if posthoc_verify else None,
            posthoc_verify=posthoc_verify,
        )

        final_env = eng.export_checkpoint_envelope(
            lifecycle_state=self.lifecycle.state,
            lifecycle_events=self.lifecycle.events,
        )
        canon_state = build_canonical_experiment_state(
            spec=self.spec,
            envelope=final_env,
            dossiers=dossiers,
            complete_resource_report=full_res_report,
        )
        state_hashes = canon_state.compute_hashes().model_dump(mode="json")
        prov_summary = ScientificProvenanceAuditor.audit_experiment(
            experiment_id=self.experiment_id,
            spec=self.spec,
            dossiers=dossiers,
            known_variant_ids=set(eng.env.by_id.keys()),
        ).model_dump(mode="json")

        res = AutonomousExperimentResult(
            experiment_id=self.experiment_id,
            experiment_name=self.spec.experiment_name,
            spec_sha256=self.spec_sha256,
            dataset_id=self.spec.target.dataset_id,
            target_role=self.spec.target.target_role,
            evaluation_track=self.spec.target.evaluation_track,
            seed=self.spec.seed,
            final_state=self.lifecycle.state,
            stopping_reason=stopping_reason,
            generations_completed=eng.env.generation,
            unique_evaluations=eng.env.budget_used,
            cache_hits=self.compute_manager.tracker.exact_cache_hits,
            duplicate_submissions_prevented=self.compute_manager.duplicate_submissions_prevented,
            compute_units_total=round(self.compute_manager.tracker.compute_units_total, 4),
            wall_time_sec=round(self.compute_manager.elapsed_sec(), 4),
            hypervolume_final=round(mo_rec.hypervolume, 6),
            hypervolume_4d_core=round(hv_4d, 6),
            archive_size=mo_rec.archive_size,
            hamming_diversity=round(mo_rec.hamming_diversity, 6),
            hard_feasible_rate=round(mo_rec.feasible_candidate_rate, 6),
            soft_feasible_rate=round(mo_rec.soft_feasible_rate, 6),
            measured_coverage_posthoc=round(mo_rec.measured_coverage, 6) if posthoc_verify else None,
            measured_function_mean_posthoc=(
                round(mo_rec.measured_function_mean, 6)
                if (posthoc_verify and mo_rec.measured_function_mean is not None)
                else None
            ),
            measured_function_top1_posthoc=(
                round(mo_rec.measured_function_top1, 6)
                if (posthoc_verify and mo_rec.measured_function_top1 is not None)
                else None
            ),
            resumed_from_checkpoint=self._resumed,
            used_backup_checkpoint=self._used_backup_ckpt,
            compute_summary=full_res_report,
            evaluation_ledger_counts=ledger_counts,
            state_hashes=state_hashes,
            provenance_audit_summary=prov_summary,
            dossiers=dossiers,
            coordination_decisions=list(self.stack.coordinator.decisions),
            telemetry=list(self.monitor.telemetry),
            lifecycle_events=list(self.lifecycle.events),
            interventions=list(self.intervention_ctrl.events),
            approval_requests=list(self.intervention_ctrl.approval_requests),
            alerts=list(self.monitor.alerts),
            failures=list(self.monitor.failure_notifications),
            degraded_events=list(
                dict.fromkeys(
                    self.compute_manager.degraded_events
                    + self.state_manager.degraded_events
                    + self.state_manager.recovery_mgr.recovery_notes
                )
            ),
            limitations=limitations,
        )
        return ScientificReportGenerator.write_reports(self.spec, res)
