"""Phase 17.10 End-to-End AEW Integration, Recovery, Fault-Injection & Matched-Budget Benchmark Engine."""

from __future__ import annotations

import logging
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import spearmanr, ttest_rel, wilcoxon

from evanthea.active_learning.benchmarks import build_dev_fitted_calibrators
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.memory.storage import PersistentMemoryStore
from evanthea.rl.evolution_env.state import POMDP_OBS_DIM
from evanthea.rl.policies import BaseStrategyPolicy, DQNStrategyPolicy
from evanthea.rl.rlae_runner import PreparedTargetBundle, train_rlae_policy
from evanthea.structure.integration import TargetStructuralProfile, build_target_structural_profile
from evanthea.uncertainty import MultiModelCommitteeUncertainty, UncertaintyCalibrationEngine
from evanthea.verification import apply_holm_bonferroni
from evanthea.workbench.orchestration.dependency_resolver import (
    DependencyOverrides,
    build_protocol_aware_target_bundle,
)
from evanthea.workbench.orchestration.experiment_orchestrator import ExperimentOrchestrator
from evanthea.workbench.schemas.experiment_spec import (
    BudgetAndStoppingSpec,
    EvaluationTrackType,
    ExecutionAndOversightSpec,
    ExperimentSpec,
    OptimizationSubsystemSpec,
    RLControllerName,
    SemanticMemoryModeType,
    SplitProtocolType,
    StructuralModeType,
    TargetDatasetSpec,
    TargetRoleType,
)
from evanthea.workbench.schemas.lifecycle import ExperimentLifecycleState

logger = logging.getLogger(__name__)


def make_workbench_spec(
    experiment_name: str,
    dataset_id: str,
    target_role: TargetRoleType,
    track: EvaluationTrackType,
    split_protocol: SplitProtocolType,
    seed: int,
    output_dir: str,
    rlae_controller: RLControllerName = "dqn",
    sem_mode: SemanticMemoryModeType = "enabled",
    si_mode: StructuralModeType = "full_si",
    ucal_enabled: bool = True,
    acq_strategy: str = "hybrid_ucal",
    unique_candidates: int = 180,
    max_compute_units: Optional[float] = None,
    checkpointing_enabled: bool = True,
    persist_sqlite: bool = True,
    resume_policy: str = "strict",
    allow_surrogate_fallback: bool = True,
    execution_profile: str = "gpu_full",
) -> ExperimentSpec:
    return ExperimentSpec(
        experiment_name=experiment_name,
        seed=seed,
        target=TargetDatasetSpec(
            dataset_id=dataset_id,
            target_role=target_role,
            evaluation_track=track,
            split_protocol=split_protocol,
        ),
        optimization=OptimizationSubsystemSpec(
            moei_enabled=True,
            rlae_controller=rlae_controller,
            semantic_memory_mode=sem_mode,
            structural_intelligence_mode=si_mode,
            ucal_enabled=ucal_enabled,
            acquisition_strategy=acq_strategy,  # type: ignore[arg-type]
            calibration_method="split_conformal" if ucal_enabled else "uncalibrated",
            diversity_weight=0.25 if ucal_enabled else 0.0,
            population_size=20,
            max_generations=9,
        ),
        budget=BudgetAndStoppingSpec(
            unique_candidates=unique_candidates,
            max_compute_units=max_compute_units,
            enforce_exact_cache=True,
        ),
        execution=ExecutionAndOversightSpec(
            execution_profile=execution_profile,  # type: ignore[arg-type]
            checkpointing_enabled=checkpointing_enabled,
            checkpoint_every_n_gens=1,
            resume_policy=resume_policy,  # type: ignore[arg-type]
            strict_persistence=False,
            allow_surrogate_fallback=allow_surrogate_fallback,
            human_approval_mode="required_for_restricted_actions",
            persist_sqlite_memory=persist_sqlite,
            output_dir=output_dir,
        ),
    )


def run_recovery_and_fault_injection_suite(
    bundles: Dict[str, PreparedTargetBundle],
    profiles: Dict[str, TargetStructuralProfile],
    committees: Dict[str, MultiModelCommitteeUncertainty],
    calibrator: UncertaintyCalibrationEngine,
    policy_factory: Callable[[], BaseStrategyPolicy],
    work_root: Path,
    recovery_seeds: Sequence[int] = (42, 59, 76),
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Executes paired checkpoint-interruption parity audits (H4) + FI-01..FI-11 fault suite (H1, H5, H6, H7)."""
    work_root.mkdir(parents=True, exist_ok=True)
    recovery_rows: List[Dict[str, Any]] = []
    exec_rows: List[Dict[str, Any]] = []

    # Part A: Paired Interrupted-Resume Equivalence across GFP, GB1, and frozen YAP1
    for tid, role in (
        ("GFP_AEQVI_Sarkisyan_2016", "development"),
        ("SPG1_STRSG_Olson_2014", "development"),
        ("YAP1_HUMAN_Araya_2012", "confirmatory_frozen"),
    ):
        b = bundles[tid]
        prof = profiles[tid]
        comm = committees[tid]
        for trk in ("blind_library_screening", "unconstrained_de_novo"):
            for s in recovery_seeds:
                ov_full = DependencyOverrides(
                    bundle=b,
                    structural_profile=prof,
                    committee=comm,
                    calibrator=calibrator,
                    pretrained_policy=policy_factory(),
                    adaptive_coordination=True,
                )
                dir_full = work_root / f"full_{tid}_{trk}_s{s}"
                spec_full = make_workbench_spec(
                    f"full_{tid}_{trk}", tid, role, trk, "mutation_order", s, str(dir_full)  # type: ignore[arg-type]
                )
                t0 = time.perf_counter()
                res_full = ExperimentOrchestrator(spec_full, overrides=ov_full).run(posthoc_verify=True)
                dt_full = time.perf_counter() - t0

                # Interrupted at generation 4, then resumed in a fresh ExperimentOrchestrator instance
                dir_res = work_root / f"resumed_{tid}_{trk}_s{s}"
                spec_res = make_workbench_spec(
                    f"full_{tid}_{trk}", tid, role, trk, "mutation_order", s, str(dir_res)  # type: ignore[arg-type]
                )
                ov_part = DependencyOverrides(
                    bundle=b,
                    structural_profile=prof,
                    committee=comm,
                    calibrator=calibrator,
                    pretrained_policy=policy_factory(),
                    adaptive_coordination=True,
                )
                orch_part = ExperimentOrchestrator(spec_res, overrides=ov_part)
                res_paused = orch_part.run(stop_after_generation=4, posthoc_verify=False)

                ov_cont = DependencyOverrides(
                    bundle=b,
                    structural_profile=prof,
                    committee=comm,
                    calibrator=calibrator,
                    pretrained_policy=policy_factory(),
                    adaptive_coordination=True,
                )
                t_r0 = time.perf_counter()
                orch_cont = ExperimentOrchestrator(spec_res, overrides=ov_cont)
                res_cont = orch_cont.run(auto_resume_if_checkpoint_exists=True, posthoc_verify=True)
                dt_res = time.perf_counter() - t_r0

                hv_diff = abs(res_full.hypervolume_final - res_cont.hypervolume_final)
                hv4_diff = abs(res_full.hypervolume_4d_core - res_cont.hypervolume_4d_core)
                hashes_full = [d.sequence_hash for d in res_full.dossiers]
                hashes_cont = [d.sequence_hash for d in res_cont.dossiers]
                dup_evals = max(0, res_cont.unique_evaluations - res_full.unique_evaluations)

                sh_full = res_full.state_hashes
                sh_cont = res_cont.state_hashes
                all_9_hashes_match = bool(sh_full and sh_full == sh_cont)

                recovery_rows.append({
                    "dataset_id": tid,
                    "target_role": role,
                    "track": trk,
                    "seed": s,
                    "paused_state": res_paused.final_state.value,
                    "paused_gen": res_paused.generations_completed,
                    "resumed_final_state": res_cont.final_state.value,
                    "unique_evals_full": res_full.unique_evaluations,
                    "unique_evals_resumed": res_cont.unique_evaluations,
                    "duplicate_evaluations": dup_evals,
                    "hv_full": res_full.hypervolume_final,
                    "hv_resumed": res_cont.hypervolume_final,
                    "hv_abs_diff": round(hv_diff, 9),
                    "hv_4d_abs_diff": round(hv4_diff, 9),
                    "dossier_hashes_exact_match": hashes_full == hashes_cont,
                    "canonical_9_hashes_exact_match": all_9_hashes_match,
                    "full_final_state_sha256": sh_full.get("final_experiment_state_sha256", ""),
                    "resumed_final_state_sha256": sh_cont.get("final_experiment_state_sha256", ""),
                    "full_dossier_sha256": sh_full.get("complete_candidate_dossier_sha256", ""),
                    "resumed_dossier_sha256": sh_cont.get("complete_candidate_dossier_sha256", ""),
                    "full_population_sha256": sh_full.get("population_sha256", ""),
                    "resumed_population_sha256": sh_cont.get("population_sha256", ""),
                    "full_pareto_archive_sha256": sh_full.get("pareto_archive_sha256", ""),
                    "resumed_pareto_archive_sha256": sh_cont.get("pareto_archive_sha256", ""),
                    "full_lineage_sha256": sh_full.get("lineage_sha256", ""),
                    "resumed_lineage_sha256": sh_cont.get("lineage_sha256", ""),
                    "full_memory_state_sha256": sh_full.get("memory_state_sha256", ""),
                    "resumed_memory_state_sha256": sh_cont.get("memory_state_sha256", ""),
                    "full_evaluation_ledger_sha256": sh_full.get("evaluation_ledger_sha256", ""),
                    "resumed_evaluation_ledger_sha256": sh_cont.get("evaluation_ledger_sha256", ""),
                    "full_acquisition_history_sha256": sh_full.get("acquisition_history_sha256", ""),
                    "resumed_acquisition_history_sha256": sh_cont.get("acquisition_history_sha256", ""),
                    "full_checkpoint_envelope_sha256": sh_full.get("checkpoint_envelope_sha256", ""),
                    "resumed_checkpoint_envelope_sha256": sh_cont.get("checkpoint_envelope_sha256", ""),
                    "full_time_sec": round(dt_full, 4),
                    "resume_time_sec": round(dt_res, 4),
                })

    # Part B: 11 Fault-Injection & Human Oversight Scenarios (FI-01..FI-11)
    b_gb1 = bundles["SPG1_STRSG_Olson_2014"]
    p_gb1 = profiles["SPG1_STRSG_Olson_2014"]
    c_gb1 = committees["SPG1_STRSG_Olson_2014"]

    def _rec_fi(fid: str, cat: str, res_state: str, passed: bool, detail: str, dup: int = 0) -> None:
        exec_rows.append({
            "scenario_id": fid,
            "category": cat,
            "final_state": res_state,
            "duplicate_evaluations": dup,
            "invariant_passed": passed,
            "detail": detail,
        })

    # FI-01: Model init failure (allow_surrogate_fallback=False) -> FAILED cleanly
    sp1 = make_workbench_spec(
        "fi01", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi01"), unique_candidates=40, allow_surrogate_fallback=False,
    )
    ov1 = DependencyOverrides(
        bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator,
        pretrained_policy=policy_factory(),
        fault_hooks={"model_init": lambda: (_ for _ in ()).throw(RuntimeError("injected_model_init_failure"))},
    )
    r1 = ExperimentOrchestrator(sp1, overrides=ov1).run()
    _rec_fi("FI-01", "init_failure", r1.final_state.value, r1.final_state == ExperimentLifecycleState.FAILED and len(r1.failures) > 0, r1.stopping_reason)

    # FI-02: Invalid / corrupt dataset -> FAILED before generation 0
    sp2 = make_workbench_spec(
        "fi02", "NONEXISTENT_DATASET_XYZ", "development", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi02"), unique_candidates=40,
    )
    r2 = ExperimentOrchestrator(sp2).run()
    _rec_fi("FI-02", "data_failure", r2.final_state.value, r2.final_state == ExperimentLifecycleState.FAILED and r2.unique_evaluations == 0, r2.stopping_reason)

    # FI-03: Structural evaluator exception -> degrades cleanly to UNAVAILABLE/None (never zero-filled)
    sp3 = make_workbench_spec(
        "fi03", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi03"), unique_candidates=40,
    )
    ov3 = DependencyOverrides(
        bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator,
        pretrained_policy=policy_factory(),
        fault_hooks={"structural_eval": lambda: (_ for _ in ()).throw(RuntimeError("injected_struct_crash"))},
    )
    r3 = ExperimentOrchestrator(sp3, overrides=ov3).run()
    all_unavail = all(
        d.structural_evidence_class == "UNAVAILABLE" and d.structural_metrics.get("structural_plausibility") is None
        for d in r3.dossiers
    )
    _rec_fi("FI-03", "structural_failure", r3.final_state.value, r3.final_state == ExperimentLifecycleState.COMPLETED and all_unavail, f"dossiers={len(r3.dossiers)},all_unavail={all_unavail}")

    # FI-04: SQLite memory store I/O error -> degrades cleanly when strict_persistence=False
    def _bad_sqlite(_p: Path) -> PersistentMemoryStore:
        raise OSError("injected_sqlite_readonly_io_error")

    sp4 = make_workbench_spec(
        "fi04", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi04"), unique_candidates=40,
    )
    ov4 = DependencyOverrides(
        bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator,
        pretrained_policy=policy_factory(), sqlite_store_factory=_bad_sqlite,
    )
    r4 = ExperimentOrchestrator(sp4, overrides=ov4).run()
    _rec_fi("FI-04", "memory_failure", r4.final_state.value, r4.final_state == ExperimentLifecycleState.COMPLETED and any("SQLITE" in e for e in r4.degraded_events), ";".join(r4.degraded_events))

    # FI-05: Simulated CUDA OOM -> automatic GPU-to-CPU fallback recovery
    sp5 = make_workbench_spec(
        "fi05", "YAP1_HUMAN_Araya_2012", "confirmatory_frozen", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi05"), unique_candidates=40, ucal_enabled=False, si_mode="none",
        rlae_controller="static_moei", execution_profile="gpu_full",
    )
    ov5 = DependencyOverrides(
        fault_hooks={"gpu_init": lambda: (_ for _ in ()).throw(RuntimeError("CUDA out of memory simulated"))},
    )
    r5 = ExperimentOrchestrator(sp5, overrides=ov5).run()
    _rec_fi("FI-05", "gpu_oom", r5.final_state.value, r5.final_state == ExperimentLifecycleState.COMPLETED and any("GPU_OOM_CPU_FALLBACK" in e for e in r5.degraded_events), ";".join(r5.degraded_events))

    # FI-06: Interruption & resume exact parity summary check
    ok_fi6 = all(row["duplicate_evaluations"] == 0 and row["hv_abs_diff"] < 1e-9 for row in recovery_rows)
    _rec_fi("FI-06", "interruption_resume", "COMPLETED", ok_fi6, f"verified_{len(recovery_rows)}_paired_runs")

    # FI-07: Uncommitted process crash + corrupt latest with allow_fallback -> restores checkpoint_prev.json cleanly
    dir7 = work_root / "fi07"
    sp7 = make_workbench_spec(
        "fi07", "SPG1_STRSG_Olson_2014", "development", "unconstrained_de_novo", "mutation_order",
        42, str(dir7), unique_candidates=80, resume_policy="allow_fallback",
    )
    ov7a = DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator, pretrained_policy=policy_factory())
    _ = ExperimentOrchestrator(sp7, overrides=ov7a).run(stop_after_generation=2)
    # Truncate checkpoint_latest.json to simulate power loss mid-write while checkpoint_prev.json holds gen 1
    (dir7 / "checkpoints" / "checkpoint_latest.json").write_text("{truncated_crash", encoding="utf-8")
    ov7b = DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator, pretrained_policy=policy_factory())
    r7 = ExperimentOrchestrator(sp7, overrides=ov7b).run(auto_resume_if_checkpoint_exists=True)
    _rec_fi("FI-07", "process_crash_fallback", r7.final_state.value, r7.final_state == ExperimentLifecycleState.COMPLETED and r7.used_backup_checkpoint, "fallback_to_checkpoint_prev_verified")

    # FI-08: Corrupted primary checkpoint under strict resume_policy -> rejects with FAILED (no silent reset)
    dir8 = work_root / "fi08"
    sp8 = make_workbench_spec(
        "fi08", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order",
        42, str(dir8), unique_candidates=60, resume_policy="strict",
    )
    ov8a = DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator, pretrained_policy=policy_factory())
    _ = ExperimentOrchestrator(sp8, overrides=ov8a).run(stop_after_generation=1)
    (dir8 / "checkpoints" / "checkpoint_latest.json").write_text('{"corrupted": true}', encoding="utf-8")
    ov8b = DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator, pretrained_policy=policy_factory())
    r8 = ExperimentOrchestrator(sp8, overrides=ov8b).run(auto_resume_if_checkpoint_exists=True)
    _rec_fi("FI-08", "corrupt_checkpoint", r8.final_state.value, r8.final_state == ExperimentLifecycleState.FAILED, r8.stopping_reason)

    # FI-09: Duplicate candidate submission prevention via EvaluationPipeline
    sp9 = make_workbench_spec(
        "fi09", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi09"), unique_candidates=40,
    )
    orch9 = ExperimentOrchestrator(
        sp9,
        overrides=DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator, pretrained_policy=policy_factory()),
    )
    orch9.initialize()
    assert orch9.stack is not None
    orch9.stack.engine.initialize_generation_zero(42)
    u_before = orch9.compute_manager.tracker.unique_candidates_evaluated
    existing_inds = list(orch9.stack.engine.env.discovered.values())[:5]
    novel, dups = orch9.stack.pipeline.submit_and_deduplicate(existing_inds + existing_inds)
    u_after = orch9.compute_manager.tracker.unique_candidates_evaluated
    orch9.state_manager.close()
    _rec_fi("FI-09", "duplicate_submission", "COMPLETED", len(novel) == 0 and len(dups) == 10 and u_before == u_after, f"dups_caught={len(dups)},u_delta={u_after - u_before}", dup=u_after - u_before)

    # FI-10: Compute budget cap reached -> graceful early stop with documented limitation
    sp10 = make_workbench_spec(
        "fi10", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi10"), unique_candidates=180, max_compute_units=250.0,
    )
    ov10 = DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator, pretrained_policy=policy_factory())
    r10 = ExperimentOrchestrator(sp10, overrides=ov10).run()
    _rec_fi("FI-10", "budget_timeout", r10.final_state.value, r10.final_state == ExperimentLifecycleState.COMPLETED and r10.stopping_reason == "compute_budget_exhausted" and r10.unique_evaluations < 180, f"stopped_at_evals={r10.unique_evaluations},units={r10.compute_units_total:.1f}")

    # FI-11: Human oversight pause -> strategy override -> resume -> abort audit log
    sp11 = make_workbench_spec(
        "fi11", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order",
        42, str(work_root / "fi11"), unique_candidates=100,
    )
    orch11 = ExperimentOrchestrator(
        sp11,
        overrides=DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=calibrator, pretrained_policy=policy_factory()),
    )
    _ = orch11.run(stop_after_generation=1)
    orch11.intervention_ctrl.override_strategy(0, reason="force_conservative_pareto", actor="pi_reviewer", generation=1)
    orch11.intervention_ctrl.request_resume(reason="approved_continue", actor="pi_reviewer", generation=1)
    _ = orch11.run(stop_after_generation=2)
    orch11.intervention_ctrl.request_abort(reason="operator_terminated_test", actor="pi_reviewer", generation=2)
    orch11.intervention_ctrl.request_resume(reason="enter_loop_to_process_abort", actor="pi_reviewer", generation=2)
    r11 = orch11.run()
    has_override = any(d.overridden_by_human for d in r11.coordination_decisions)
    _rec_fi("FI-11", "human_oversight", r11.final_state.value, r11.final_state == ExperimentLifecycleState.CANCELLED and has_override and len(r11.interventions) >= 3, f"interventions={len(r11.interventions)},override={has_override}")

    return recovery_rows, exec_rows


def run_workbench_matched_budget_matrix(
    bundles: Dict[str, Tuple[PreparedTargetBundle, TargetRoleType, SplitProtocolType]],
    profiles: Dict[str, TargetStructuralProfile],
    committees: Dict[str, MultiModelCommitteeUncertainty],
    calibrator: UncertaintyCalibrationEngine,
    policy_factory: Callable[[], BaseStrategyPolicy],
    seeds: Sequence[int] = tuple(42 + 17 * i for i in range(20)),
    tracks: Sequence[EvaluationTrackType] = ("blind_library_screening", "unconstrained_de_novo"),
    budget_evaluations: int = 180,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Executes W0–W5 matched-budget integration benchmark across GFP, GB1, frozen YAP1, and TEM-1."""
    # (cond_name, controller, sem_mode, si_mode, ucal_on, acq_strat, adaptive_coord)
    conditions: List[Tuple[str, RLControllerName, SemanticMemoryModeType, StructuralModeType, bool, str, bool]] = [
        ("W0_isolated_phase13_moei", "static_moei", "disabled", "none", False, "greedy", False),
        ("W1_phase14_rlae", "dqn", "enabled", "none", False, "greedy", False),
        ("W2_phase15_structural_intelligence", "dqn", "enabled", "full_si", False, "greedy", False),
        ("W3_phase16_ucal", "dqn", "enabled", "full_si", True, "hybrid_ucal", False),
        ("W4_simplified_orchestrator_no_adaptive_coord", "heuristic", "enabled", "wt_context", False, "greedy", False),
        ("W5_full_integrated_evanthea_aew", "dqn", "enabled", "full_si", True, "hybrid_ucal", True),
    ]

    bench_rows: List[Dict[str, Any]] = []
    resource_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="evanthea_p17_matrix_", ignore_cleanup_errors=True) as tmp_root:
        for tid, (bundle, role, split_proto) in bundles.items():
            prof = profiles[tid]
            comm = committees[tid]
            t_target = time.perf_counter()
            for trk in tracks:
                for cname, ctrl, sem_m, si_m, ucal_on, acq_s, adapt_c in conditions:
                    c_times: List[float] = []
                    c_units: List[float] = []
                    c_surr: List[float] = []
                    c_struct: List[float] = []
                    c_cache: List[float] = []

                    for s in seeds:
                        out_d = str(Path(tmp_root) / f"{tid}_{trk}_{cname}_s{s}")
                        spec = make_workbench_spec(
                            experiment_name=cname,
                            dataset_id=tid,
                            target_role=role,
                            track=trk,
                            split_protocol=split_proto,
                            seed=s,
                            output_dir=out_d,
                            rlae_controller=ctrl,
                            sem_mode=sem_m,
                            si_mode=si_m,
                            ucal_enabled=ucal_on,
                            acq_strategy=acq_s,
                            unique_candidates=budget_evaluations,
                            checkpointing_enabled=False,
                            persist_sqlite=False,
                        )
                        ov = DependencyOverrides(
                            bundle=bundle,
                            structural_profile=prof,
                            committee=comm,
                            calibrator=calibrator,
                            pretrained_policy=(policy_factory() if ctrl == "dqn" else None),
                            adaptive_coordination=adapt_c,
                        )
                        res = ExperimentOrchestrator(spec, overrides=ov).run(posthoc_verify=True)
                        conflicts_n = sum(len(d.conflict_resolutions) for d in res.coordination_decisions)
                        prov_complete = all(
                            bool(d.spec_sha256) and bool(d.sequence_hash) and d.experimental_verification_status in {"UNMEASURED", "EXACT_MATCH_POSTHOC_VERIFIED"}
                            for d in res.dossiers
                        )
                        bench_rows.append({
                            "dataset_id": tid,
                            "target_role": role,
                            "track": trk,
                            "condition_name": cname,
                            "seed": s,
                            "completed": res.final_state == ExperimentLifecycleState.COMPLETED,
                            "unique_evaluations": res.unique_evaluations,
                            "cache_hits": res.cache_hits,
                            "compute_units": res.compute_units_total,
                            "wall_time_sec": res.wall_time_sec,
                            "hv_full": res.hypervolume_final,
                            "hv_4d_core": res.hypervolume_4d_core,
                            "hv_4d_per_100_units": round(100.0 * res.hypervolume_4d_core / max(res.compute_units_total, 1.0), 6),
                            "archive_size": res.archive_size,
                            "hamming_diversity": res.hamming_diversity,
                            "hard_feasible_rate": res.hard_feasible_rate,
                            "soft_feasible_rate": res.soft_feasible_rate,
                            "measured_coverage": res.measured_coverage_posthoc or 0.0,
                            "measured_function_mean": res.measured_function_mean_posthoc,
                            "measured_function_top1": res.measured_function_top1_posthoc,
                            "coordination_conflicts_resolved": conflicts_n,
                            "provenance_complete": prov_complete,
                        })
                        c_times.append(res.wall_time_sec)
                        c_units.append(res.compute_units_total)
                        c_surr.append(float(res.compute_summary.get("surrogate_calls", 0.0)))
                        c_struct.append(float(res.compute_summary.get("structural_calls", 0.0)))
                        c_cache.append(float(res.cache_hits))

                    resource_rows.append({
                        "dataset_id": tid,
                        "target_role": role,
                        "track": trk,
                        "condition_name": cname,
                        "n_seeds": len(seeds),
                        "mean_wall_time_sec": round(float(np.mean(c_times)), 4),
                        "mean_compute_units": round(float(np.mean(c_units)), 2),
                        "mean_surrogate_calls": round(float(np.mean(c_surr)), 1),
                        "mean_structural_calls": round(float(np.mean(c_struct)), 1),
                        "mean_cache_hits": round(float(np.mean(c_cache)), 2),
                    })
            logger.info(f"[Phase 17] Completed W0–W5 matrix for {tid} in {time.perf_counter() - t_target:.1f}s")

    return bench_rows, resource_rows


def summarize_phase17_statistics(
    bench_rows: Sequence[Dict[str, Any]],
    reference_condition: str = "W5_full_integrated_evanthea_aew",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Aggregates condition means/CIs and Holm-Bonferroni corrected paired tests vs W5."""
    grouped: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in bench_rows:
        key = (str(r["dataset_id"]), str(r["track"]), str(r["condition_name"]))
        grouped.setdefault(key, []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (tid, trk, cname), items in sorted(grouped.items()):
        items_s = sorted(items, key=lambda x: int(x["seed"]))
        n = len(items_s)
        hv4 = np.asarray([float(x["hv_4d_core"]) for x in items_s], dtype=np.float64)
        hvf = np.asarray([float(x["hv_full"]) for x in items_s], dtype=np.float64)
        eff = np.asarray([float(x["hv_4d_per_100_units"]) for x in items_s], dtype=np.float64)
        div = np.asarray([float(x["hamming_diversity"]) for x in items_s], dtype=np.float64)
        feas = np.asarray([float(x["hard_feasible_rate"]) for x in items_s], dtype=np.float64)
        units = np.asarray([float(x["compute_units"]) for x in items_s], dtype=np.float64)
        cov = np.asarray([float(x["measured_coverage"]) for x in items_s], dtype=np.float64)
        m_vals = [float(x["measured_function_mean"]) for x in items_s if x["measured_function_mean"] is not None]
        t1_vals = [float(x["measured_function_top1"]) for x in items_s if x["measured_function_top1"] is not None]
        ci95 = float(1.96 * np.std(hv4, ddof=1) / math.sqrt(max(n, 1))) if n > 1 else 0.0

        summary_rows.append({
            "dataset_id": tid,
            "target_role": items_s[0]["target_role"],
            "track": trk,
            "condition_name": cname,
            "n_seeds": n,
            "completion_rate": float(np.mean([1.0 if x["completed"] else 0.0 for x in items_s])),
            "provenance_completeness_rate": float(np.mean([1.0 if x["provenance_complete"] else 0.0 for x in items_s])),
            "hv_4d_mean": round(float(np.mean(hv4)), 4),
            "hv_4d_ci95": round(ci95, 4),
            "hv_full_mean": round(float(np.mean(hvf)), 4),
            "hv_4d_per_100_units": round(float(np.mean(eff)), 4),
            "hamming_diversity_mean": round(float(np.mean(div)), 4),
            "hard_feasible_rate_mean": round(float(np.mean(feas)), 4),
            "compute_units_mean": round(float(np.mean(units)), 2),
            "measured_coverage_mean": round(float(np.mean(cov)), 4),
            "measured_function_mean": round(float(np.mean(m_vals)), 4) if m_vals else None,
            "measured_function_top1_mean": round(float(np.mean(t1_vals)), 4) if t1_vals else None,
            "conflicts_resolved_total": int(sum(int(x["coordination_conflicts_resolved"]) for x in items_s)),
        })

    # Paired statistical contrasts per (dataset_id, track) comparing W5 vs W0..W4
    stat_rows: List[Dict[str, Any]] = []
    cells = sorted({(str(r["dataset_id"]), str(r["track"])) for r in bench_rows})
    for tid, trk in cells:
        ref_items = sorted(grouped.get((tid, trk, reference_condition), []), key=lambda x: int(x["seed"]))
        if not ref_items:
            continue
        ref_hv = np.asarray([float(x["hv_4d_core"]) for x in ref_items], dtype=np.float64)
        cell_pvals: List[float] = []
        cell_records: List[Dict[str, Any]] = []

        for (g_tid, g_trk, cname), items in sorted(grouped.items()):
            if g_tid != tid or g_trk != trk or cname == reference_condition:
                continue
            cmp_items = sorted(items, key=lambda x: int(x["seed"]))
            cmp_hv = np.asarray([float(x["hv_4d_core"]) for x in cmp_items], dtype=np.float64)
            diff = ref_hv - cmp_hv
            mean_diff = float(np.mean(diff))
            sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
            dz = float(mean_diff / sd_diff) if sd_diff > 1e-12 else 0.0

            if sd_diff <= 1e-12:
                p_t = 1.0
                p_w = 1.0
            else:
                t_res = ttest_rel(ref_hv, cmp_hv)
                p_t = float(t_res.pvalue) if not math.isnan(float(t_res.pvalue)) else 1.0
                try:
                    w_res = wilcoxon(diff)
                    p_w = float(w_res.pvalue) if not math.isnan(float(w_res.pvalue)) else 1.0
                except Exception:
                    p_w = 1.0

            cell_pvals.append(p_t)
            cell_records.append({
                "dataset_id": tid,
                "target_role": ref_items[0]["target_role"],
                "track": trk,
                "reference_condition": reference_condition,
                "comparator_condition": cname,
                "n_seeds": len(ref_hv),
                "ref_hv_4d_mean": round(float(np.mean(ref_hv)), 4),
                "cmp_hv_4d_mean": round(float(np.mean(cmp_hv)), 4),
                "delta_hv_4d": round(mean_diff, 4),
                "paired_cohens_dz": round(dz, 4),
                "p_ttest_raw": p_t,
                "p_wilcoxon_raw": p_w,
            })

        holm = apply_holm_bonferroni(cell_pvals)
        for rec, p_h in zip(cell_records, holm):
            rec["p_holm_corrected"] = p_h
            rec["significant_holm_0_05"] = bool(p_h < 0.05)
            stat_rows.append(rec)

    return summary_rows, stat_rows
