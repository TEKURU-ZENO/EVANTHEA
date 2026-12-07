"""Phase 16.8 Active Learning, Calibration & Closed-Loop UCAL Benchmarking Suite."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import spearmanr, ttest_rel, wilcoxon

from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.optimization.pareto.indicators import compute_safe_hypervolume
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.protein.sequence import compute_sequence_hash
from evanthea.rl.evolution_env.env import EvolutionaryStrategyEnv, SearchTrack
from evanthea.rl.policies.base import BaseStrategyPolicy
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
from evanthea.rl.rlae_runner import PreparedTargetBundle, evaluate_policy_episode
from evanthea.structure.benchmarks import _ndcg_at_k, _top_k_enrichment
from evanthea.structure.integration import (
    StructuralMemoryBridge,
    StructuralObjectiveAdapter,
    TargetStructuralProfile,
)
from evanthea.uncertainty.aggregation import MultiSourceUncertaintyAggregator
from evanthea.uncertainty.calibration import (
    CalibrationMethod,
    UncertaintyCalibrationEngine,
    compute_calibration_metrics,
)
from evanthea.uncertainty.sequence import (
    BootstrapUncertaintyEstimator,
    MultiModelCommitteeUncertainty,
)
from evanthea.uncertainty.structural import StructuralUncertaintyEngine
from evanthea.active_learning.acquisition import ACQUISITION_STRATEGIES, AcquisitionStrategyName
from evanthea.active_learning.acquisition_engine import ActiveLearningAcquisitionEngine
from evanthea.active_learning.integration import ActiveLearningMemoryBridge
from evanthea.active_learning.scheduler import AdaptiveEvaluationScheduler
from evanthea.verification import apply_holm_bonferroni

logger = logging.getLogger(__name__)


def _aligned_score(rec: VariantRecord, direction: str) -> float:
    val = float(rec.raw_score)
    return -val if direction == "lower_is_better" else val


def build_dev_fitted_calibrators(
    dev_datasets: Sequence[Tuple[BenchmarkDataset, Optional[Dict[int, Dict[str, float]]]]],
    seed: int = 42,
) -> Dict[CalibrationMethod, UncertaintyCalibrationEngine]:
    """Fits calibrators STRICTLY on development out-of-fold splits (GFP + GB1, zero confirmatory labels)."""
    y_cal_all: List[float] = []
    yp_cal_all: List[float] = []
    sd_cal_all: List[float] = []

    for ds, lp_tab in dev_datasets:
        valid = [r for r in ds.records if r.raw_score is not None and r.num_mutations == 1]
        if len(valid) < 40:
            continue
        rng = np.random.default_rng(seed)
        idx = np.arange(len(valid))
        rng.shuffle(idx)
        cut = int(0.70 * len(valid))
        tr = [valid[int(i)] for i in idx[:cut]]
        cal = [valid[int(i)] for i in idx[cut : cut + min(300, len(valid) - cut)]]
        comm = MultiModelCommitteeUncertainty(ds.protein.wildtype_sequence, wt_logprob_table=lp_tab, seed=seed)
        comm.fit_variants(tr)
        # Normalize standardized calibration residuals by target std for cross-target transfer
        scale = max(comm.tabular.score_std, 1e-4)
        base = comm.tabular.wt_baseline
        for r in cal:
            est = comm.estimate(r.mutations, sequence=r.mutated_sequence)
            y_cal_all.append((float(r.raw_score) - base) / scale)
            yp_cal_all.append((est.mean - base) / scale)
            sd_cal_all.append(est.total_std / scale)

    calibrators: Dict[CalibrationMethod, UncertaintyCalibrationEngine] = {}
    for m in ("uncalibrated", "split_conformal", "isotonic_variance_scaling", "temperature_scaling", "quantile_residual"):
        eng = UncertaintyCalibrationEngine(method=m, nominal_coverage=0.90)  # type: ignore[arg-type]
        if m != "uncalibrated":
            eng.fit(y_cal_all, yp_cal_all, sd_cal_all, split_role="development")
        calibrators[m] = eng  # type: ignore[index]
    return calibrators


def run_calibration_audit_benchmark(
    tasks: Sequence[Tuple[str, str, BenchmarkDataset, Optional[TargetStructuralProfile], Optional[Dict[int, Dict[str, float]]]]],
    calibrators: Dict[CalibrationMethod, UncertaintyCalibrationEngine],
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Experiment 16.8A: Evaluates calibration, OOD shift, & structural uncertainty complementarity."""
    cal_rows: List[Dict[str, Any]] = []
    struct_rows: List[Dict[str, Any]] = []

    for label, role, ds, prof, lp_tab in tasks:
        direction = ds.entry.score_semantics.direction
        valid = [r for r in ds.records if r.raw_score is not None and r.num_mutations == 1]
        if len(valid) < 50:
            continue

        if prof is not None:
            al_audit = StructuralUncertaintyEngine.audit_structural_uncertainty_vs_discrepancy(prof)
            struct_rows.append({"target": label, "role": role, **al_audit})

        for sp_proto in ("random", "position_held_out"):
            rng = np.random.default_rng(seed)
            if sp_proto == "position_held_out":
                pos = sorted({r.mutations[0].position_1based for r in valid})
                rng.shuffle(pos)
                tr_p = set(pos[: max(1, int(0.65 * len(pos)))])
                tr = [r for r in valid if r.mutations[0].position_1based in tr_p]
                te = [r for r in valid if r.mutations[0].position_1based not in tr_p]
            else:
                idx = np.arange(len(valid))
                rng.shuffle(idx)
                cut = int(0.65 * len(valid))
                tr = [valid[int(i)] for i in idx[:cut]]
                te = [valid[int(i)] for i in idx[cut:]]
            if len(tr) < 25 or len(te) < 20:
                continue
            te = te[: min(500, len(te))]

            boot_surr = TabularBootstrapSurrogate(ds.protein.wildtype_sequence, n_estimators=7, seed=seed).fit_variants(tr)
            boot_est = BootstrapUncertaintyEstimator(boot_surr)
            comm = MultiModelCommitteeUncertainty(ds.protein.wildtype_sequence, wt_logprob_table=lp_tab, seed=seed).fit_variants(tr)
            s_eng = StructuralUncertaintyEngine(prof) if prof is not None else None
            agg_seq = MultiSourceUncertaintyAggregator(comm, structural_engine=None, target_score_std=comm.tabular.score_std)
            agg_full = MultiSourceUncertaintyAggregator(comm, structural_engine=s_eng, target_score_std=comm.tabular.score_std)

            y_true = np.asarray([_aligned_score(r, direction) for r in te], dtype=np.float64)
            # Raw bootstrap uncertainty baseline
            b_means, b_stds = [], []
            for r in te:
                be = boot_est.estimate(r.mutations, sequence=r.mutated_sequence)
                b_means.append(-be.mean if direction == "lower_is_better" else be.mean)
                b_stds.append(be.total_std)
            bm = compute_calibration_metrics(y_true, b_means, b_stds)
            cal_rows.append({"target": label, "role": role, "split_protocol": sp_proto, "estimator": "bootstrap_raw", "calibrator": "uncalibrated", "n_test": len(te), **bm})

            # Committee across calibrators (applied strictly in standardized space, then rescaled!)
            c_means, c_stds, epi_seq, epi_full = [], [], [], []
            scale = max(comm.tabular.score_std, 1e-4)
            for r in te:
                ce = comm.estimate(r.mutations, sequence=r.mutated_sequence)
                c_means.append(-ce.mean if direction == "lower_is_better" else ce.mean)
                c_stds.append(ce.total_std)
                r_s = agg_seq.assess(r.mutations, sequence=r.mutated_sequence, variant_id=r.variant_id)
                r_f = agg_full.assess(r.mutations, sequence=r.mutated_sequence, variant_id=r.variant_id)
                epi_seq.append(r_s.overall_epistemic_score * scale)
                epi_full.append(r_f.overall_epistemic_score * scale)

            for cname, cal_eng in calibrators.items():
                cal_s_list, cal_ivs = [], []
                for ym, ys in zip(c_means, c_stds):
                    cs_z, iv_z = cal_eng.calibrate(ym / scale, ys / scale)
                    cal_s = cs_z * scale
                    cal_s_list.append(cal_s)
                    from evanthea.uncertainty.schemas import PredictionInterval
                    cal_ivs.append(PredictionInterval(lower=iv_z.lower * scale, upper=iv_z.upper * scale, nominal_coverage=iv_z.nominal_coverage, method=iv_z.method))
                cm = compute_calibration_metrics(y_true, c_means, cal_s_list, intervals=cal_ivs)
                cal_rows.append({"target": label, "role": role, "split_protocol": sp_proto, "estimator": "committee", "calibrator": cname, "n_test": len(te), **cm})

            # Structural complementarity check (seq-only vs seq+structural uncertainty alignment)
            ms_f = compute_calibration_metrics(y_true, c_means, epi_full)
            cal_rows.append({"target": label, "role": role, "split_protocol": sp_proto, "estimator": "multisource_seq_plus_struct", "calibrator": "uncalibrated", "n_test": len(te), **ms_f})

    return cal_rows, struct_rows


def run_sequential_pool_active_learning(
    tasks: Sequence[Tuple[str, str, BenchmarkDataset, Optional[TargetStructuralProfile], Optional[Dict[int, Dict[str, float]]]]],
    calibrator: UncertaintyCalibrationEngine,
    seeds: Sequence[int] = (42, 59, 76, 93, 110),
    n_init: int = 30,
    n_rounds: int = 6,
    batch_size: int = 30,
    pool_limit: int = 800,
) -> List[Dict[str, Any]]:
    """Experiment 16.8B: Sequential pool active learning curves under fixed budget (30 -> +180 queries)."""
    rows: List[Dict[str, Any]] = []
    for label, role, ds, prof, lp_tab in tasks:
        direction = ds.entry.score_semantics.direction
        all_singles = [r for r in ds.records if r.raw_score is not None and r.num_mutations == 1]
        if len(all_singles) < n_init + n_rounds * batch_size + 50:
            continue

        s_eng = StructuralUncertaintyEngine(prof) if prof is not None else None
        t_tgt = time.perf_counter()
        for seed in seeds:
            rng = np.random.default_rng(seed)
            idx = np.arange(len(all_singles))
            rng.shuffle(idx)
            holdout = [all_singles[int(i)] for i in idx[: min(200, len(all_singles) // 4)]]
            pool_all = [all_singles[int(i)] for i in idx[len(holdout) : len(holdout) + pool_limit]]
            init_recs = pool_all[:n_init]
            rem_pool = [(compute_sequence_hash(r.mutated_sequence), r) for r in pool_all[n_init:]]
            y_hold = np.asarray([_aligned_score(r, direction) for r in holdout], dtype=np.float64)

            for strat in ACQUISITION_STRATEGIES:
                labeled = list(init_recs)
                eval_hashes = {compute_sequence_hash(r.mutated_sequence) for r in labeled}
                seen_seqs = [r.mutated_sequence for r in labeled]
                sched = AdaptiveEvaluationScheduler(max_unique_candidates=n_rounds * batch_size)
                round_rhos: List[float] = []
                round_rmses: List[float] = []
                round_top20: List[float] = []
                batch_divs: List[float] = []
                al_mem = ActiveLearningMemoryBridge(mode="enabled", seed=seed)

                for r_i in range(n_rounds):
                    comm = MultiModelCommitteeUncertainty(ds.protein.wildtype_sequence, wt_logprob_table=lp_tab, seed=seed + r_i).fit_variants(labeled)
                    agg = MultiSourceUncertaintyAggregator(comm, structural_engine=s_eng, calibrator=calibrator, target_score_std=comm.tabular.score_std)
                    acq_eng = ActiveLearningAcquisitionEngine(agg, strategy=strat, diversity_weight=0.25, seed=seed + r_i)

                    # Evaluate on fixed holdout BEFORE selecting next batch
                    y_pred_h = np.asarray(
                        [(-comm.estimate(hr.mutations, hr.mutated_sequence).mean if direction == "lower_is_better" else comm.estimate(hr.mutations, hr.mutated_sequence).mean) for hr in holdout],
                        dtype=np.float64,
                    )
                    rho_h = float(spearmanr(y_hold, y_pred_h).statistic)
                    round_rhos.append(0.0 if math.isnan(rho_h) else rho_h)
                    round_rmses.append(float(np.sqrt(np.mean((y_hold - y_pred_h) ** 2))))
                    round_top20.append(_top_k_enrichment(y_hold, y_pred_h, k=20))

                    # Score unlabeled pool cleanly
                    cands_raw = [(sh, r) for sh, r in rem_pool if sh not in eval_hashes]
                    if len(cands_raw) > 120:
                        sub_i = rng.choice(len(cands_raw), size=120, replace=False)
                        cands_raw = [cands_raw[int(j)] for j in sub_i]
                    if not cands_raw:
                        break
                    cands = [(r.mutated_sequence, r.mutations, r.variant_id) for _, r in cands_raw]
                    best_inc = float(max(float(x.raw_score) for x in labeled))
                    chosen_idx = acq_eng.select_batch(
                        candidates=cands,
                        evaluated_hashes=eval_hashes,
                        batch_size=batch_size,
                        round_index=r_i,
                        best_incumbent=best_inc,
                        seen_sequences=seen_seqs,
                        scheduler=sched,
                    )
                    chosen_seqs_b = [cands[j][0] for j in chosen_idx]
                    if len(chosen_seqs_b) >= 2:
                        q0 = np.frombuffer(chosen_seqs_b[0].encode("ascii", errors="ignore"), dtype=np.uint8)
                        d_b = np.mean([
                            float(np.count_nonzero(q0 != np.frombuffer(s2.encode("ascii", errors="ignore"), dtype=np.uint8)) / max(len(q0), 1))
                            for s2 in chosen_seqs_b[1:]
                        ])
                        batch_divs.append(float(d_b))

                    for j in chosen_idx:
                        sh_c, rec = cands_raw[j]
                        if sh_c not in eval_hashes:
                            labeled.append(rec)
                            eval_hashes.add(sh_c)
                            seen_seqs.append(rec.mutated_sequence)
                            sched.mark_evaluated(sh_c, plm_used=bool(lp_tab), structural_mode=("full_si" if prof else "none"))
                            al_mem.observe_post_evaluation(rec.mutations, rec.mutated_sequence, float(rec.raw_score))
                            acq_eng.record_post_evaluation(rec.mutated_sequence, float(rec.raw_score))

                # Final round holdout evaluation after all 6 acquisition batches
                comm_f = MultiModelCommitteeUncertainty(ds.protein.wildtype_sequence, wt_logprob_table=lp_tab, seed=seed + 99).fit_variants(labeled)
                y_pred_f = np.asarray(
                    [(-comm_f.estimate(hr.mutations, hr.mutated_sequence).mean if direction == "lower_is_better" else comm_f.estimate(hr.mutations, hr.mutated_sequence).mean) for hr in holdout],
                    dtype=np.float64,
                )
                rho_f = float(spearmanr(y_hold, y_pred_f).statistic)
                round_rhos.append(0.0 if math.isnan(rho_f) else rho_f)
                round_rmses.append(float(np.sqrt(np.mean((y_hold - y_pred_f) ** 2))))
                round_top20.append(_top_k_enrichment(y_hold, y_pred_f, k=20))

                rows.append({
                    "target": label,
                    "role": role,
                    "strategy": strat,
                    "seed": seed,
                    "n_labeled_final": len(labeled),
                    "init_spearman_rho": round_rhos[0],
                    "final_spearman_rho": round_rhos[-1],
                    "auc_spearman_rho": float(np.mean(round_rhos)),
                    "rmse_reduction": float(round_rmses[0] - round_rmses[-1]),
                    "final_top20_enrichment": round_top20[-1],
                    "batch_diversity": float(np.mean(batch_divs)) if batch_divs else 0.0,
                    "compute_units": sched.tracker.compute_units_total,
                    "top_pool_mean_score": float(np.mean([_aligned_score(r, direction) for r in labeled[n_init:]])),
                })
        logger.info(f"  [16.8B] {label} active learning curves complete in {time.perf_counter() - t_tgt:.1f}s")
    return rows


def run_closed_loop_ucal_matrix(
    bundles: Sequence[PreparedTargetBundle],
    profiles: Dict[str, TargetStructuralProfile],
    calibrator: UncertaintyCalibrationEngine,
    rlae_policy_builder: Callable[[], BaseStrategyPolicy],
    seeds: Sequence[int] = tuple(42 + 17 * i for i in range(20)),
    tracks: Sequence[SearchTrack] = ("blind_library_screening", "unconstrained_de_novo"),
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
) -> List[Dict[str, Any]]:
    """Experiment 16.8C: Closed-loop MOEI/RLAE/SI vs UCAL + 10 ablations at matched N_eval=180."""
    # Condition tuple: (name, pol_fn, use_si, use_comm, use_struct_u, use_cal, use_al_mem, mem_mode, strat, div_w, rand_u)
    conds: List[Tuple[str, Callable[[], BaseStrategyPolicy], bool, bool, bool, bool, bool, str, AcquisitionStrategyName, float, bool]] = [
        ("C0_phase13_moei_baseline", lambda: StaticPolicyBaseline("static_moei"), False, False, False, False, False, "disabled", "greedy", 0.0, False),
        ("C1_phase14_rlae_dqn_baseline", rlae_policy_builder, False, False, False, False, False, "disabled", "greedy", 0.0, False),
        ("C2_phase15_full_si_baseline", rlae_policy_builder, True, False, False, False, False, "disabled", "greedy", 0.0, False),
        ("C3_ucal_full_system", rlae_policy_builder, True, True, True, True, True, "enabled", "hybrid_ucal", 0.25, False),
        ("A1_no_uncertainty", rlae_policy_builder, True, False, False, False, False, "disabled", "greedy", 0.25, False),
        ("A2_no_structural_uncertainty", rlae_policy_builder, True, True, False, True, True, "enabled", "hybrid_ucal", 0.25, False),
        ("A3_no_calibration", rlae_policy_builder, True, True, True, False, True, "enabled", "hybrid_ucal", 0.25, False),
        ("A4_no_al_semantic_memory", rlae_policy_builder, True, True, True, True, False, "disabled", "hybrid_ucal", 0.25, False),
        ("A5_no_diversity", rlae_policy_builder, True, True, True, True, True, "enabled", "hybrid_ucal", 0.0, False),
        ("A6_no_cost_awareness", rlae_policy_builder, True, True, True, True, True, "enabled", "expected_improvement", 0.25, False),
        ("A7_no_pareto_awareness", rlae_policy_builder, True, True, True, True, True, "enabled", "upper_confidence_bound", 0.25, False),
        ("A8_uncertainty_only_sampling", rlae_policy_builder, True, True, True, True, True, "enabled", "uncertainty_sampling", 0.25, False),
        ("A9_randomized_uncertainty", rlae_policy_builder, True, True, True, False, True, "enabled", "hybrid_ucal", 0.25, True),
        ("A10_shuffled_al_memory", rlae_policy_builder, True, True, True, True, True, "shuffled", "hybrid_ucal", 0.25, False),
    ]

    rows: List[Dict[str, Any]] = []
    for b in bundles:
        prof = profiles[b.dataset.dataset_id]
        posthoc_si = StructuralObjectiveAdapter(prof, mode="full_si")
        # Fit target predictive committee ONCE on b.train_singles (zero held-out leakage!)
        comm = MultiModelCommitteeUncertainty(
            b.dataset.protein.wildtype_sequence,
            wt_logprob_table=b.wt_logprob_table,
            seed=42,
        ).fit_variants(b.train_singles)
        if b.cand_lib:
            comm.precompute_batch([(lmuts, lseq) for lseq, lmuts in b.cand_lib])
        s_eng = StructuralUncertaintyEngine(prof)

        for trk in tracks:
            for cname, pol_fn, use_si, use_comm, use_su, use_cal, use_alm, alm_mode, strat, div_w, rand_u in conds:
                t_c = time.perf_counter()
                pol = pol_fn()
                s_adp = StructuralObjectiveAdapter(prof, mode="full_si") if use_si else None
                s_mem = StructuralMemoryBridge(prof, mode="enabled", seed=42) if use_si else None

                acq_eng = None
                if use_comm:
                    agg = MultiSourceUncertaintyAggregator(
                        predictive_estimator=comm,
                        structural_engine=(s_eng if use_su else None),
                        calibrator=(calibrator if use_cal else None),
                        target_score_std=b.surrogate.score_std,
                        randomize_uncertainty=rand_u,
                        seed=42,
                    )
                    acq_eng = ActiveLearningAcquisitionEngine(agg, strategy=strat, diversity_weight=div_w, seed=42)

                al_mem = ActiveLearningMemoryBridge(mode=alm_mode, seed=42) if use_alm else None  # type: ignore[arg-type]
                sched = AdaptiveEvaluationScheduler(max_unique_candidates=budget_evaluations)

                env = EvolutionaryStrategyEnv(
                    dataset=b.dataset,
                    surrogate=b.surrogate,
                    train_singles=b.train_singles,
                    allowed_positions=b.allowed_pos,
                    wt_logprob_table=b.wt_logprob_table,
                    exact_eval=b.exact_eval,
                    candidate_library=b.cand_lib if trk == "blind_library_screening" else None,
                    candidate_library_index=b.cand_lib_index if trk == "blind_library_screening" else None,
                    track=trk,
                    target_role=b.target_role,
                    budget_evaluations=budget_evaluations,
                    population_size=population_size,
                    max_generations=max_generations,
                    memory_mode="enabled",
                    enable_exact_cache=True,
                    structural_adapter=s_adp,
                    structural_memory=s_mem,
                    acquisition_engine=acq_eng,
                    active_learning_memory=al_mem,
                    evaluation_scheduler=sched,
                    seed=42,
                )

                for s in seeds:
                    rec, front = evaluate_policy_episode(
                        policy=pol,
                        env=env,
                        condition_name=cname,
                        experiment_family="algorithm_benchmark",
                        seed=s,
                        deterministic=True,
                    )
                    core_inds = [
                        Individual(variant=ind.variant, is_feasible=True, objectives_vector=list(ind.objectives_vector[:4]))
                        for ind in front
                        if ind.is_feasible and ind.objectives_vector is not None
                    ]
                    hv_4d = compute_safe_hypervolume(core_inds, reference_point=[-0.5] * 4, n_mc_samples=4000, seed=s)
                    # Also measure mean surrogate error on discovered exact-matched candidates!
                    errs, uncs = [], []
                    for ind in env.discovered.values():
                        mut_k = ":".join(m.to_string() for m in sorted(ind.mutations, key=lambda x: x.position_1based)) if ind.mutations else "WT"
                        hit = b.exact_eval.lookup(ind.sequence_hash, mut_k)
                        if hit is not None:
                            pm, ps = b.surrogate.predict_with_uncertainty(ind.mutations, sequence=ind.sequence)
                            errs.append(abs(float(hit[0]) - pm))
                            uncs.append(ps)
                    ue_r = float(spearmanr(uncs, errs).statistic) if len(errs) >= 10 and np.std(uncs) > 1e-9 else None
                    if ue_r is not None and math.isnan(ue_r):
                        ue_r = None

                    rows.append({
                        "dataset_id": b.dataset.dataset_id,
                        "target_role": b.target_role,
                        "track": trk,
                        "condition_name": cname,
                        "seed": s,
                        "unique_evaluations": rec.unique_evaluations,
                        "compute_units": sched.tracker.compute_units_total,
                        "hv_4d_core": hv_4d,
                        "feasible_rate": rec.feasible_candidate_rate,
                        "hamming_diversity": rec.hamming_diversity,
                        "measured_coverage": rec.measured_coverage,
                        "measured_function_mean": rec.measured_function_mean,
                        "measured_mae": float(np.mean(errs)) if errs else None,
                        "unc_err_rho": ue_r,
                        "cal_drift": al_mem.calibration_drift() if al_mem is not None else None,
                    })
                logger.info(f"  [{b.dataset.dataset_id} | {trk}] evaluated {cname} ({len(seeds)} seeds) in {time.perf_counter() - t_c:.1f}s")
    return rows


def summarize_and_contrast_ucal(
    rows: Sequence[Dict[str, Any]],
    reference_condition: str = "C3_ucal_full_system",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["dataset_id"], r["track"], r["condition_name"]), []).append(r)

    summary: List[Dict[str, Any]] = []
    for (did, trk, cname), grp in sorted(groups.items()):
        n = len(grp)
        hv4 = np.asarray([g["hv_4d_core"] for g in grp], dtype=np.float64)
        mf = [g["measured_function_mean"] for g in grp if g["measured_function_mean"] is not None]
        mae = [g["measured_mae"] for g in grp if g["measured_mae"] is not None]
        ue = [g["unc_err_rho"] for g in grp if g["unc_err_rho"] is not None]
        summary.append({
            "dataset_id": did,
            "target_role": grp[0]["target_role"],
            "track": trk,
            "condition_name": cname,
            "n_seeds": n,
            "hv4_mean": float(np.mean(hv4)),
            "hv4_ci95": float(1.96 * np.std(hv4, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "compute_units_mean": float(np.mean([g["compute_units"] for g in grp])),
            "feasible_rate": float(np.mean([g["feasible_rate"] for g in grp])),
            "hamming_diversity_mean": float(np.mean([g["hamming_diversity"] for g in grp])),
            "measured_coverage": float(np.mean([g["measured_coverage"] for g in grp])),
            "measured_function_mean": float(np.mean(mf)) if mf else None,
            "measured_mae_mean": float(np.mean(mae)) if mae else None,
            "unc_err_rho_mean": float(np.mean(ue)) if ue else None,
        })

    contrasts: List[Dict[str, Any]] = []
    by_tt: Dict[Tuple[str, str], Dict[str, Dict[int, float]]] = {}
    for r in rows:
        by_tt.setdefault((r["dataset_id"], r["track"]), {}).setdefault(r["condition_name"], {})[r["seed"]] = r["hv_4d_core"]

    for (did, trk), cmap in sorted(by_tt.items()):
        ref_map = cmap.get(reference_condition)
        if not ref_map:
            continue
        p_raw, pend = [], []
        for cmp_n, c_map in sorted(cmap.items()):
            if cmp_n == reference_condition:
                continue
            shared = sorted(set(ref_map) & set(c_map))
            if len(shared) < 2:
                continue
            a = np.asarray([ref_map[s] for s in shared], dtype=np.float64)
            b_arr = np.asarray([c_map[s] for s in shared], dtype=np.float64)
            d = a - b_arr
            dz = float(np.mean(d) / np.std(d, ddof=1)) if np.std(d, ddof=1) > 1e-12 else 0.0
            pv = 1.0 if np.allclose(d, 0.0) else float(ttest_rel(a, b_arr).pvalue)
            try:
                wv = 1.0 if np.allclose(d, 0.0) else float(wilcoxon(a, b_arr).pvalue)
            except Exception:
                wv = 1.0
            p_raw.append(1.0 if math.isnan(pv) else pv)
            pend.append({
                "dataset_id": did,
                "track": trk,
                "reference_condition": reference_condition,
                "comparator_condition": cmp_n,
                "delta_hv4": float(np.mean(d)),
                "cohens_dz": dz,
                "p_wilcoxon": 1.0 if math.isnan(wv) else wv,
            })
        if pend:
            holm = apply_holm_bonferroni(p_raw)
            for row, hp in zip(pend, holm):
                row["p_holm"] = float(hp)
                contrasts.append(row)
    return summary, contrasts
