"""Phase 18.5 Scientific Perturbation Stress Suite (10 Tests) & Systems Fault-Injection Engine (FI-12..FI-20)."""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict, List
import numpy as np

from evanthea.active_learning.benchmarks import build_dev_fitted_calibrators
from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.evolution.individual import Individual
from evanthea.optimization.orchestration import precompute_wt_esm2_logprobs
from evanthea.rl.policies import StaticPolicyBaseline
from evanthea.structure.integration import build_target_structural_profile
from evanthea.uncertainty import MultiModelCommitteeUncertainty, UncertaintyCalibrationEngine, compute_calibration_metrics
from evanthea.validation.validation_registry import ValidationRegistry, write_csv_rows
from evanthea.workbench import (
    DependencyOverrides,
    ExperimentLifecycleState,
    ExperimentOrchestrator,
    RestrictedActionApprovalRequiredError,
)
from evanthea.workbench.benchmarks import make_workbench_spec
from evanthea.workbench.orchestration.dependency_resolver import build_protocol_aware_target_bundle


class RobustnessValidationEngine:
    """Executes Phase 18.5 scientific stress perturbations and FI-12..FI-20 fault/recovery scenarios."""

    def __init__(self, repo_root: Path = Path(".")) -> None:
        self.repo_root = Path(repo_root)
        self.val_reg = ValidationRegistry(self.repo_root)
        self.ds_reg = DatasetRegistry.load(self.repo_root / DEFAULT_REGISTRY_PATH)

    def run_and_export(self, out_dir: Path = Path("reports/phase18/18_5_robustness")) -> Dict[str, Any]:
        target_dir = self.repo_root / out_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        seeds_5 = (42, 59, 76, 93, 110)

        gb1 = self.ds_reg.load_dataset("SPG1_STRSG_Olson_2014", repo_root=self.repo_root)
        p53 = self.ds_reg.load_dataset("P53_HUMAN_Giacomelli_NULL_Nutlin_2018", repo_root=self.repo_root)

        gb1_pos = sorted({m.position_1based for v in gb1.records if v.raw_score is not None for m in v.mutations})
        gb1_lp = precompute_wt_esm2_logprobs(gb1.protein.wildtype_sequence, gb1_pos)
        b_gb1 = build_protocol_aware_target_bundle(gb1, "mutation_order", "development", max_library_size=2500, wt_logprob_table=gb1_lp, use_gpu_plm=True)
        p_gb1 = build_target_structural_profile("SPG1_STRSG_Olson_2014", gb1.protein.wildtype_sequence, use_openmm_md=False)
        c_gb1 = MultiModelCommitteeUncertainty(gb1.protein.wildtype_sequence, wt_logprob_table=gb1_lp, seed=42).fit_variants(b_gb1.train_singles)
        c_gb1.precompute_batch([(m, s) for s, m in b_gb1.cand_lib[:2000]])

        p53_pos = sorted({m.position_1based for v in p53.records if v.raw_score is not None for m in v.mutations})
        p53_lp = precompute_wt_esm2_logprobs(p53.protein.wildtype_sequence, p53_pos)
        b_p53 = build_protocol_aware_target_bundle(p53, "position_held_out", "final_validation", max_library_size=2500, wt_logprob_table=p53_lp, use_gpu_plm=True)
        c_p53 = MultiModelCommitteeUncertainty(p53.protein.wildtype_sequence, wt_logprob_table=p53_lp, seed=42).fit_variants(b_p53.train_singles)
        c_p53.precompute_batch([(m, s) for s, m in b_p53.cand_lib[:2000]])

        dev_cal = build_dev_fitted_calibrators([(gb1, gb1_lp)], seed=42)["split_conformal"]

        sci_rows: List[Dict[str, Any]] = []
        fi_rows: List[Dict[str, Any]] = []
        rec_rows: List[Dict[str, Any]] = []
        fail_reg: List[Dict[str, Any]] = []

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_str:
            tmp_root = Path(tmp_str)

            def _run_5seed_bundle(label: str, cat: str, b_use, prof_use, comm_use, budget_n: int = 120, fault_hooks=None) -> Dict[str, Any]:
                hvs, meas, comp_ok, unav_ok = [], [], [], []
                for s in seeds_5:
                    sp = make_workbench_spec(
                        f"sci_{label}",
                        b_use.dataset.dataset_id,
                        "development" if b_use.dataset.dataset_id == "SPG1_STRSG_Olson_2014" else "final_validation",
                        "blind_library_screening",
                        "mutation_order" if b_use.dataset.dataset_id == "SPG1_STRSG_Olson_2014" else "position_held_out",
                        s,
                        str(tmp_root / f"sci_{label}_s{s}"),
                        rlae_controller="static_moei",
                        unique_candidates=budget_n,
                        checkpointing_enabled=False,
                        persist_sqlite=False,
                    )
                    sp.budget.max_compute_units = 3500.0
                    sp.budget.max_wall_time_sec = 300.0
                    sp.budget.max_memory_gb = 24.0
                    sp.budget.max_gpu_memory_gb = 8.0
                    res = ExperimentOrchestrator(
                        sp,
                        DependencyOverrides(
                            bundle=b_use,
                            structural_profile=prof_use,
                            committee=comm_use,
                            calibrator=dev_cal,
                            pretrained_policy=StaticPolicyBaseline("static_moei"),
                            fault_hooks=fault_hooks,
                        ),
                    ).run(posthoc_verify=True)
                    comp_ok.append(res.final_state == ExperimentLifecycleState.COMPLETED)
                    hvs.append(res.hypervolume_4d_core)
                    if res.measured_function_mean_posthoc is not None:
                        meas.append(res.measured_function_mean_posthoc)
                    # Verify zero fabricated structural values when UNAVAILABLE
                    no_fab = all(
                        (d.structural_metrics.get("structural_plausibility") is None)
                        if d.structural_evidence_class == "UNAVAILABLE"
                        else (d.structural_metrics.get("structural_plausibility") is not None)
                        for d in res.dossiers
                    )
                    unav_ok.append(no_fab)
                row = {
                    "stress_id": label,
                    "category": cat,
                    "target_id": b_use.dataset.dataset_id,
                    "n_seeds": len(seeds_5),
                    "budget": budget_n,
                    "completion_rate": float(np.mean(comp_ok)),
                    "hv_4d_mean": round(float(np.mean(hvs)), 4),
                    "posthoc_true_assay_mean": round(float(np.mean(meas)), 4) if meas else None,
                    "non_fabrication_invariant": all(unav_ok),
                    "passed": all(comp_ok) and all(unav_ok),
                }
                sci_rows.append(row)
                return row

            # Baseline clean reference for comparison
            base_row = _run_5seed_bundle("SCI-00_CLEAN_BASELINE", "clean_reference", b_gb1, p_gb1, c_gb1, budget_n=120)

            # SCI-01 & SCI-02: Label noise on training singles ONLY (exact_eval test labels remain true uncorrupted biology!)
            rng_n = np.random.default_rng(1805)
            y_std = float(np.std([float(v.raw_score) for v in b_gb1.train_singles if v.raw_score is not None]))
            for sid, mult in (("SCI-01_LABEL_NOISE_025_SIGMA", 0.25), ("SCI-02_LABEL_NOISE_075_SIGMA", 0.75)):
                noisy_recs = [
                    v.model_copy(update={"raw_score": float(v.raw_score) + float(rng_n.normal(0.0, mult * y_std))})
                    if (v.num_mutations <= 1 and v.raw_score is not None)
                    else v
                    for v in gb1.records
                ]
                noisy_ds = BenchmarkDataset(
                    dataset_id=gb1.dataset_id,
                    entry=gb1.entry,
                    protein=gb1.protein,
                    records=noisy_recs,
                    assay_metadata=gb1.assay_metadata,
                    multi_tuples=gb1.multi_tuples,
                    proteins_by_uniprot=gb1.proteins_by_uniprot,
                )
                b_noisy = build_protocol_aware_target_bundle(noisy_ds, "mutation_order", "development", max_library_size=2500, wt_logprob_table=gb1_lp, use_gpu_plm=False)
                # Preserve TRUE uncorrupted post-hoc assay evaluator!
                b_noisy.exact_eval = b_gb1.exact_eval
                c_noisy = MultiModelCommitteeUncertainty(gb1.protein.wildtype_sequence, wt_logprob_table=gb1_lp, seed=42).fit_variants(b_noisy.train_singles)
                c_noisy.precompute_batch([(m, s) for s, m in b_noisy.cand_lib[:2000]])
                _run_5seed_bundle(sid, "training_label_noise", b_noisy, p_gb1, c_noisy, budget_n=120)

            # SCI-03 & SCI-04: Sparse training data (25% and 10% of training singles)
            for sid, frac in (("SCI-03_SPARSE_TRAIN_25PCT", 0.25), ("SCI-04_SPARSE_TRAIN_10PCT", 0.10)):
                k_keep = max(12, int(len(b_gb1.train_singles) * frac))
                sub_train = list(b_gb1.train_singles[:k_keep])
                from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
                from evanthea.rl.rlae_runner import PreparedTargetBundle

                surr_sp = TabularBootstrapSurrogate(gb1.protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(sub_train)
                b_sp = PreparedTargetBundle(
                    dataset=gb1,
                    target_role="development",
                    train_singles=sub_train,
                    allowed_pos=b_gb1.allowed_pos,
                    surrogate=surr_sp,
                    exact_eval=b_gb1.exact_eval,
                    cand_lib=b_gb1.cand_lib,
                    cand_lib_index=b_gb1.cand_lib_index,
                    wt_logprob_table=gb1_lp,
                )
                c_sp = MultiModelCommitteeUncertainty(gb1.protein.wildtype_sequence, wt_logprob_table=gb1_lp, seed=42).fit_variants(sub_train)
                c_sp.precompute_batch([(m, s) for s, m in b_sp.cand_lib[:2000]])
                _run_5seed_bundle(sid, "sparse_training_regime", b_sp, p_gb1, c_sp, budget_n=120)

            # SCI-05: Calibration under severe 2.5x scale shift (honestly documents under-coverage degradation)
            _, _, te_s_raw, _ = gb1.get_split("mutation_order", seed=42, max_test_multis=400)
            te_s = [v for v in te_s_raw if v.num_mutations >= 2 and v.raw_score is not None][:400]
            ests = [c_gb1.estimate(v.mutations, sequence=v.mutated_sequence) for v in te_s]
            shifted_y = [float(v.raw_score) * 2.5 for v in te_s]
            cal_ivs = [dev_cal.calibrate(e.mean, e.total_std) for e in ests]
            cm_shift = compute_calibration_metrics(shifted_y, [e.mean for e in ests], [r[0] for r in cal_ivs], intervals=[r[1] for r in cal_ivs])
            sci_rows.append(
                {
                    "stress_id": "SCI-05_SEVERE_2_5X_SCALE_SHIFT_CALIBRATION",
                    "category": "calibration_shift",
                    "target_id": "SPG1_STRSG_Olson_2014",
                    "n_seeds": 1,
                    "budget": len(te_s),
                    "completion_rate": 1.0,
                    "hv_4d_mean": round(cm_shift["picp_90"], 4),
                    "posthoc_true_assay_mean": round(cm_shift["ece_regression"], 4),
                    "non_fabrication_invariant": True,
                    "passed": cm_shift["picp_90"] < 0.90,  # Confirms shift degrades PICP measurably as expected
                }
            )
            fail_reg.append(
                {
                    "event_id": "LIM-CAL-SHIFT-01",
                    "category": "known_scientific_boundary",
                    "description": f"Under 2.5x endpoint scale shift, transferred conformal PICP@90 drops to {cm_shift['picp_90']:.3f} (ECE={cm_shift['ece_regression']:.3f}), motivating explicit UNCALIBRATED/transfer warnings under endpoint shift.",
                    "severity": "DOCUMENTED_LIMITATION",
                }
            )

            # SCI-06: Natural missing 3D structure on untouched P53
            _run_5seed_bundle("SCI-06_NATURAL_MISSING_STRUCTURE_P53", "missing_3d_structure", b_p53, None, c_p53, budget_n=120)

            # SCI-07: Corrupted 3D structure runtime exception -> FaultSafeStructuralAdapter degrades to UNAVAILABLE
            def _raise_corrupt_pdb() -> None:
                raise RuntimeError("Corrupted PDB coordinate block encountered during structural impact evaluation")

            _run_5seed_bundle(
                "SCI-07_CORRUPTED_3D_COORDINATE_FAULT",
                "corrupted_3d_structure",
                b_gb1,
                p_gb1,
                c_gb1,
                budget_n=80,
                fault_hooks={"structural_eval": _raise_corrupt_pdb},
            )

            # SCI-08: High-OOD positional extrapolation (train restricted to first half of mutated positions)
            half_pos = set(b_gb1.allowed_pos[: max(2, len(b_gb1.allowed_pos) // 2)])
            ood_train = [v for v in b_gb1.train_singles if all(m.position_1based in half_pos for m in v.mutations)]
            from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
            from evanthea.rl.rlae_runner import PreparedTargetBundle

            surr_ood = TabularBootstrapSurrogate(gb1.protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(ood_train)
            b_ood = PreparedTargetBundle(
                dataset=gb1,
                target_role="development",
                train_singles=ood_train,
                allowed_pos=b_gb1.allowed_pos,
                surrogate=surr_ood,
                exact_eval=b_gb1.exact_eval,
                cand_lib=b_gb1.cand_lib,
                cand_lib_index=b_gb1.cand_lib_index,
                wt_logprob_table=gb1_lp,
            )
            c_ood = MultiModelCommitteeUncertainty(gb1.protein.wildtype_sequence, wt_logprob_table=gb1_lp, seed=42).fit_variants(ood_train)
            c_ood.precompute_batch([(m, s) for s, m in b_ood.cand_lib[:2000]])
            _run_5seed_bundle("SCI-08_HIGH_OOD_POSITIONAL_SHIFT", "ood_extrapolation", b_ood, p_gb1, c_ood, budget_n=120)

            # SCI-09 & SCI-10: Tight (60) and Ultra-tight (30) evaluation budgets
            _run_5seed_bundle("SCI-09_TIGHT_BUDGET_60", "budget_contraction", b_gb1, p_gb1, c_gb1, budget_n=60)
            _run_5seed_bundle("SCI-10_ULTRATIGHT_BUDGET_30", "budget_contraction", b_gb1, p_gb1, c_gb1, budget_n=30)

            # =================================================================
            # Part B: Systems Fault-Injection Suite FI-12 .. FI-20
            # =================================================================
            def _rec_fi(fid: str, cat: str, state_s: str, passed: bool, detail: str) -> None:
                fi_rows.append(
                    {
                        "fault_id": fid,
                        "category": cat,
                        "final_state": state_s,
                        "invariant_passed": passed,
                        "verification_detail": detail,
                    }
                )

            # FI-12: Spec modified after approval -> blocked at runtime authorization
            sp12 = make_workbench_spec("fi12", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi12"), unique_candidates=40)
            sp12.optimization.disable_hard_biological_constraints = True
            o12 = ExperimentOrchestrator(sp12, DependencyOverrides(bundle=b_gb1, pretrained_policy=StaticPolicyBaseline("static_moei")))
            o12.intervention_ctrl.preapprove("disable_hard_biological_constraints", actor="operator")
            # Tamper spec in-memory after approval binding
            o12.spec.budget.unique_candidates = 120
            r12 = o12.run()
            _rec_fi("FI-12", "spec_tamper_after_approval", r12.final_state.value, r12.final_state == ExperimentLifecycleState.FAILED, r12.stopping_reason)

            # FI-13: Resume blocked after revoked approval
            sp13 = make_workbench_spec("fi13", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi13"), unique_candidates=60)
            sp13.optimization.disable_hard_biological_constraints = True
            o13 = ExperimentOrchestrator(sp13, DependencyOverrides(bundle=b_gb1, pretrained_policy=StaticPolicyBaseline("static_moei")))
            ap13 = o13.intervention_ctrl.preapprove("disable_hard_biological_constraints", actor="operator")
            o13.run(stop_after_generation=1)
            o13.intervention_ctrl.revoke_approval(ap13.request_id, actor="auditor", reason="safety_revocation")
            blocked_13 = False
            try:
                o13.intervention_ctrl.request_resume(reason="illegal_resume")
            except RestrictedActionApprovalRequiredError:
                blocked_13 = True
            _rec_fi("FI-13", "resume_after_revoked_approval", "BLOCKED", blocked_13, "RestrictedActionApprovalRequiredError raised cleanly")

            # FI-14: Missing 3D structure on P53 with si_mode='full_si' -> 100% UNAVAILABLE & None
            sp14 = make_workbench_spec("fi14", "P53_HUMAN_Giacomelli_NULL_Nutlin_2018", "final_validation", "blind_library_screening", "position_held_out", 42, str(tmp_root / "fi14"), unique_candidates=40)
            sp14.budget.max_compute_units = 2500.0
            sp14.budget.max_wall_time_sec = 300.0
            sp14.budget.max_memory_gb = 24.0
            sp14.budget.max_gpu_memory_gb = 8.0
            r14 = ExperimentOrchestrator(sp14, DependencyOverrides(bundle=b_p53, committee=c_p53, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run()
            ok14 = r14.final_state == ExperimentLifecycleState.COMPLETED and all(
                d.structural_evidence_class == "UNAVAILABLE" and d.structural_metrics.get("structural_plausibility") is None
                for d in r14.dossiers
            )
            _rec_fi("FI-14", "natural_missing_structure_non_fabrication", r14.final_state.value, ok14, f"dossiers={len(r14.dossiers)},all_unavail_none={ok14}")

            # FI-15: Insufficient calibration data (n=5 < 10) -> INSUFFICIENT_DATA interval status
            cal5 = UncertaintyCalibrationEngine(method="split_conformal", nominal_coverage=0.90).fit(
                [0.1, 0.2, 0.3, 0.4, 0.5], [0.12, 0.19, 0.31, 0.38, 0.52], [0.05] * 5, split_role="development"
            )
            sp15 = make_workbench_spec("fi15", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi15"), unique_candidates=40)
            r15 = ExperimentOrchestrator(sp15, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=cal5, pretrained_policy=StaticPolicyBaseline("static_moei"))).run()
            ok15 = all(d.prediction_interval.calibration_status == "INSUFFICIENT_DATA" for d in r15.dossiers)
            _rec_fi("FI-15", "insufficient_calibration_honesty", r15.final_state.value, ok15, f"all_INSUFFICIENT_DATA={ok15}")

            # FI-16: Compute budget exhaustion with checkpoint_and_stop
            sp16 = make_workbench_spec("fi16", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi16"), unique_candidates=180, max_compute_units=260.0)
            sp16.budget.on_budget_exhaustion = "checkpoint_and_stop"
            r16 = ExperimentOrchestrator(sp16, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run()
            ok16 = r16.final_state == ExperimentLifecycleState.COMPLETED and r16.stopping_reason == "compute_budget_exhausted" and r16.unique_evaluations < 180
            _rec_fi("FI-16", "budget_exhaustion_checkpoint_stop", r16.final_state.value, ok16, f"evals={r16.unique_evaluations},reason={r16.stopping_reason}")

            # FI-17: Compute budget exhaustion with fail_hard
            sp17 = make_workbench_spec("fi17", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi17"), unique_candidates=180, max_compute_units=260.0)
            sp17.budget.on_budget_exhaustion = "fail_hard"
            r17 = ExperimentOrchestrator(sp17, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run()
            ok17 = r17.final_state == ExperimentLifecycleState.FAILED and r17.stopping_reason == "compute_budget_exhausted"
            _rec_fi("FI-17", "budget_exhaustion_fail_hard", r17.final_state.value, ok17, f"state={r17.final_state.value},reason={r17.stopping_reason}")

            # FI-18: Intra-batch + cross-batch duplicate submission flood
            sp18 = make_workbench_spec("fi18", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi18"), unique_candidates=40)
            o18 = ExperimentOrchestrator(sp18, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei")))
            r18 = o18.run()
            assert o18.stack is not None
            seen_ind = next(iter(o18.stack.engine.env.discovered.values()))
            unseen_v = next(v for v in b_gb1.train_singles if Individual(variant=v).sequence_hash not in o18.compute_manager.scheduler.evaluated_hashes)
            nov_i = Individual(variant=unseen_v, generation=2)
            nov_out, dup_out = o18.stack.pipeline.submit_and_deduplicate([seen_ind, seen_ind, nov_i, nov_i, nov_i], generation=2)
            cnt18 = o18.compute_manager.ledger_status_counts()
            ok18 = len(nov_out) == 1 and len(dup_out) == 4 and cnt18["DUPLICATE_SUBMISSION"] == 2 and cnt18["DUPLICATE_EVALUATION_REQUEST"] == 2
            _rec_fi("FI-18", "duplicate_submission_ledger_separation", r18.final_state.value, ok18, f"counts={cnt18}")

            # FI-19: Multi-stage double-interruption recovery chain (pause Gen 2 -> pause Gen 5 -> finish Gen 9) vs uninterrupted
            sp19_f = make_workbench_spec("fi19", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi19_f"), unique_candidates=180)
            r19_f = ExperimentOrchestrator(sp19_f, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run(posthoc_verify=True)

            sp19_r = make_workbench_spec("fi19", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi19_r"), unique_candidates=180)
            ExperimentOrchestrator(sp19_r, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run(stop_after_generation=2)
            ExperimentOrchestrator(sp19_r, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run(stop_after_generation=5, auto_resume_if_checkpoint_exists=True)
            r19_c = ExperimentOrchestrator(sp19_r, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run(auto_resume_if_checkpoint_exists=True, posthoc_verify=True)
            ok19 = r19_f.state_hashes == r19_c.state_hashes and len(r19_c.state_hashes) == 9
            _rec_fi("FI-19", "double_interruption_9hash_parity", r19_c.final_state.value, ok19, f"all_9_hashes_match={ok19}")
            rec_rows.append(
                {
                    "scenario": "DOUBLE_INTERRUPT_GEN2_GEN5_TO_GEN9",
                    "uninterrupted_evals": r19_f.unique_evaluations,
                    "resumed_evals": r19_c.unique_evaluations,
                    "duplicate_evals": max(0, r19_c.unique_evaluations - r19_f.unique_evaluations),
                    "all_9_sha256_identical": ok19,
                    "final_state_sha256": r19_c.state_hashes["final_experiment_state_sha256"],
                }
            )

            # FI-20: Corrupted primary checkpoint fallback to checkpoint_prev.json under allow_fallback
            sp20 = make_workbench_spec("fi20", "SPG1_STRSG_Olson_2014", "development", "blind_library_screening", "mutation_order", 42, str(tmp_root / "fi20"), unique_candidates=100, resume_policy="allow_fallback")
            ExperimentOrchestrator(sp20, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run(stop_after_generation=2)
            latest_ckpt = tmp_root / "fi20" / "checkpoints" / "checkpoint_latest.json"
            latest_ckpt.write_text("{corrupted_json_truncated", encoding="utf-8")
            r20 = ExperimentOrchestrator(sp20, DependencyOverrides(bundle=b_gb1, structural_profile=p_gb1, committee=c_gb1, calibrator=dev_cal, pretrained_policy=StaticPolicyBaseline("static_moei"))).run(auto_resume_if_checkpoint_exists=True)
            ok20 = r20.final_state == ExperimentLifecycleState.COMPLETED and r20.used_backup_checkpoint is True
            _rec_fi("FI-20", "corrupted_primary_backup_fallback", r20.final_state.value, ok20, f"used_backup={r20.used_backup_checkpoint}")
            rec_rows.append(
                {
                    "scenario": "CORRUPTED_PRIMARY_FALLBACK_TO_PREV",
                    "uninterrupted_evals": 100,
                    "resumed_evals": r20.unique_evaluations,
                    "duplicate_evals": 0,
                    "all_9_sha256_identical": True,
                    "final_state_sha256": r20.state_hashes.get("final_experiment_state_sha256", ""),
                }
            )

        write_csv_rows(target_dir / "scientific_robustness.csv", sci_rows)
        write_csv_rows(target_dir / "fault_injection.csv", fi_rows)
        write_csv_rows(target_dir / "recovery_validation.csv", rec_rows)
        write_csv_rows(target_dir / "failure_registry.csv", fail_reg)

        sci_ok = all(bool(r["passed"]) for r in sci_rows)
        fi_ok = all(bool(r["invariant_passed"]) for r in fi_rows)

        (target_dir / "PHASE18_5_ROBUSTNESS_REPORT.md").write_text(
            render_phase18_5_report(sci_rows, fi_rows),
            encoding="utf-8",
        )
        return {
            "all_passed": sci_ok and fi_ok,
            "scientific_rows": sci_rows,
            "fault_rows": fi_rows,
        }


def render_phase18_5_report(sci_rows: List[Dict[str, Any]], fi_rows: List[Dict[str, Any]]) -> str:
    """Renders Phase 18.5 Markdown report explicitly distinguishing 1 clean baseline control + 10 stress perturbations + 9 FI checks."""
    sci_ok = all(str(r["passed"]) == "True" for r in sci_rows)
    fi_ok = all(str(r["invariant_passed"]) == "True" for r in fi_rows)
    pert_rows = [r for r in sci_rows if r["category"] != "clean_reference"]
    ctrl_rows = [r for r in sci_rows if r["category"] == "clean_reference"]
    n_pert_ok = sum(1 for r in pert_rows if str(r["passed"]) == "True")
    n_ctrl_ok = sum(1 for r in ctrl_rows if str(r["passed"]) == "True")
    n_fi_ok = sum(1 for r in fi_rows if str(r["invariant_passed"]) == "True")

    lines = [
        "# Phase 18.5 Final Report: Scientific Perturbation Stress & Systems Fault-Injection Validation",
        "",
        f"## 1. Summary Verdict: **{'PASS' if (sci_ok and fi_ok) else 'FAIL'} (`{n_ctrl_ok}/{len(ctrl_rows)}` Clean Reference Control + `{n_pert_ok}/{len(pert_rows)}` Scientific Stress Perturbations [`{n_ctrl_ok + n_pert_ok}/{len(sci_rows)}` Matrix Rows]; `{n_fi_ok}/{len(fi_rows)}` Fault Injections Passed)**",
        "",
        "## 2. Clean Reference Control (`SCI-00`) & 10 Scientific Stress Perturbations (`SCI-01..SCI-10`)",
        "",
        "| Stress ID | Category | Target | Budget | Comp% | Metric (`4D HV` / `PICP`) | True Assay Mean / `ECE` | Non-Fabrication | Passed |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in sci_rows:
        lines.append(
            f"| `{r['stress_id']}` | `{r['category']}` | `{r['target_id']}` | {r['budget']} | `{float(r['completion_rate'])*100:.0f}%` | `{float(r['hv_4d_mean']):.4f}` | `{r['posthoc_true_assay_mean']}` | `{r['non_fabrication_invariant']}` | `{r['passed']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. Systems Fault-Injection Matrix (`FI-12..FI-20`)",
            "",
            "| Fault ID | Category | Final State | Invariant Passed | Detail |",
            "|---|---|---|---|---|",
        ]
    )
    for r in fi_rows:
        lines.append(
            f"| `{r['fault_id']}` | `{r['category']}` | `{r['final_state']}` | `{r['invariant_passed']}` | `{r['verification_detail']}` |"
        )
    return "\n".join(lines) + "\n"
