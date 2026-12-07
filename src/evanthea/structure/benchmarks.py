"""Phase 15.8 Structural Intelligence Benchmarks (Variant Prioritization + B0–B8 Optimization)."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import pearsonr, spearmanr, ttest_rel, wilcoxon
from sklearn.linear_model import Ridge

from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.optimization.pareto.indicators import compute_safe_hypervolume, compute_igd_plus
from evanthea.predictors.closed_loop_plm import TabularBootstrapSurrogate
from evanthea.predictors.features import KYTE_DOOLITTLE_HYDROPATHY, RESIDUE_VDW_VOLUME
from evanthea.rl.evolution_env.env import EvolutionaryStrategyEnv, SearchTrack
from evanthea.rl.policies.base import BaseStrategyPolicy
from evanthea.rl.policies.heuristics import StaticPolicyBaseline
from evanthea.rl.rlae_runner import PreparedTargetBundle, evaluate_policy_episode
from evanthea.structure.integration import (
    StructuralMemoryBridge,
    StructuralMemoryMode,
    StructuralMode,
    StructuralObjectiveAdapter,
    TargetStructuralProfile,
    build_target_structural_profile,
)
from evanthea.structure.schemas import StructuralEvidenceClass
from evanthea.verification import apply_holm_bonferroni

logger = logging.getLogger(__name__)


def _ndcg_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int = 20) -> float:
    n = min(k, len(y_true))
    if n <= 0:
        return 0.0
    shifted = y_true - np.min(y_true)
    order_pred = np.argsort(-y_pred)[:n]
    order_true = np.argsort(-y_true)[:n]
    discounts = 1.0 / np.log2(np.arange(2, n + 2))
    dcg = float(np.sum(shifted[order_pred] * discounts))
    idcg = float(np.sum(shifted[order_true] * discounts))
    return float(dcg / idcg) if idcg > 1e-12 else 0.0


def _top_k_enrichment(y_true: np.ndarray, y_pred: np.ndarray, k: int = 20) -> float:
    n = len(y_true)
    if n < 5:
        return 1.0
    q80 = float(np.quantile(y_true, 0.80))
    base_rate = float(np.mean(y_true >= q80))
    if base_rate <= 1e-9:
        return 1.0
    top_idx = np.argsort(-y_pred)[: min(k, n)]
    hit_rate = float(np.mean(y_true[top_idx] >= q80))
    return float(hit_rate / base_rate)


def _direction_aligned_score(rec: VariantRecord, direction: str) -> float:
    val = float(rec.raw_score)
    return -val if direction == "lower_is_better" else val


def precompute_amber_single_table(
    profile: TargetStructuralProfile,
    variants: Sequence[VariantRecord],
    max_mutants: int = 80,
) -> Dict[str, Dict[str, float]]:
    """Precomputes genuine Tier-3 OpenMM AMBER14/OBC2 relaxations on representative single mutations."""
    if not profile.is_usable or profile.impact_engine.relaxer is None:
        return {}
    relaxer = profile.impact_engine.relaxer
    # Select deterministic spread across residue exposure / chemical diversity (zero label access!)
    seen_muts: Dict[str, Mutation] = {}
    for v in variants:
        if len(v.mutations) == 1:
            m = v.mutations[0]
            if m.position_1based in profile.record.mapping.canonical_to_struct_resnum:  # type: ignore[union-attr]
                seen_muts.setdefault(m.to_string(), m)
    keys = sorted(seen_muts.keys())
    if len(keys) > max_mutants:
        step = len(keys) / max_mutants
        keys = [keys[int(i * step)] for i in range(max_mutants)]

    for mk in keys:
        try:
            relaxer.evaluate_mutant([seen_muts[mk]])
        except Exception as exc:
            logger.warning(f"OpenMM relaxation skipped for {mk}: {exc}")
    stem = relaxer.pdb_path.stem
    out: Dict[str, Dict[str, float]] = {}
    for k, v in relaxer._cache.items():
        if f"|{stem}:" in k and "amber_delta_e_kj_mol" in v:
            out[k.split(":")[-1]] = v
    profile.amber_cache.update(out)
    return out


def evaluate_mutation_prioritization_benchmark(
    target_label: str,
    records: Sequence[VariantRecord],
    direction: str,
    wt_sequence: str,
    profile: TargetStructuralProfile,
    split_protocol: Literal["random", "position_held_out"] = "position_held_out",
    wt_logprob_table: Optional[Dict[int, Dict[str, float]]] = None,
    amber_table: Optional[Dict[str, Dict[str, float]]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Evaluates zero-shot & supervised sequence-only vs structural scoring models cleanly without leakage."""
    valid = [r for r in records if r.raw_score is not None and len(r.mutations) == 1]
    if len(valid) < 40:
        return []

    rng = np.random.default_rng(seed)
    if split_protocol == "position_held_out":
        pos_list = sorted({r.mutations[0].position_1based for r in valid})
        rng.shuffle(pos_list)
        cut = max(1, int(0.70 * len(pos_list)))
        train_pos = set(pos_list[:cut])
        train = [r for r in valid if r.mutations[0].position_1based in train_pos]
        test = [r for r in valid if r.mutations[0].position_1based not in train_pos]
    else:
        idx = np.arange(len(valid))
        rng.shuffle(idx)
        cut = int(0.75 * len(valid))
        train = [valid[int(i)] for i in idx[:cut]]
        test = [valid[int(i)] for i in idx[cut:]]

    if len(train) < 20 or len(test) < 15:
        return []

    y_train = np.asarray([_direction_aligned_score(r, direction) for r in train], dtype=np.float64)
    y_test = np.asarray([_direction_aligned_score(r, direction) for r in test], dtype=np.float64)

    # Extract leakage-free features per variant
    def _seq_biophys_feat(r: VariantRecord) -> List[float]:
        m = r.mutations[0]
        dv = (RESIDUE_VDW_VOLUME.get(m.mut_residue, 130.0) - RESIDUE_VDW_VOLUME.get(m.ref_residue, 130.0)) / 100.0
        dh = (KYTE_DOOLITTLE_HYDROPATHY.get(m.mut_residue, 0.0) - KYTE_DOOLITTLE_HYDROPATHY.get(m.ref_residue, 0.0)) / 4.5
        lp = 0.0
        if wt_logprob_table and m.position_1based in wt_logprob_table:
            pd = wt_logprob_table[m.position_1based]
            lp = float(pd.get(m.mut_residue, 0.0) - pd.get(m.ref_residue, 0.0))
        return [dv, abs(dv), dh, 1.0 if m.mut_residue == "P" else 0.0, lp]

    def _struct_feats(r: VariantRecord) -> Tuple[List[float], List[float], List[float]]:
        m = r.mutations[0]
        env = profile.residue_envs.get(m.position_1based)
        rsa = float(env.relative_sasa) if (env and env.is_mapped and env.relative_sasa is not None) else 0.35
        depth = float(env.residue_depth_angstrom or 0.0) if (env and env.is_mapped) else 0.0
        n_ca = float(env.ca_neighbors_8a) / 15.0 if (env and env.is_mapped) else 0.3
        is_h = 1.0 if (env and env.secondary_structure == "H") else 0.0
        is_e = 1.0 if (env and env.secondary_structure == "E") else 0.0

        imp = profile.impact_engine.evaluate([m], variant_id=r.variant_id, amber_cache_lookup=amber_table)
        pert = profile.perturbation_engine.evaluate_mutations([m])
        rmsf = float(profile.ensemble_summary.per_residue_rmsf.get(m.position_1based, 0.5))
        pers = float(profile.ensemble_summary.per_residue_contact_persistence.get(m.position_1based, 0.8))

        wt_ctx = [rsa, depth / 10.0, n_ca, is_h, is_e]
        mut_imp = [
            imp.buried_volume_strain,
            imp.packing_compatibility_score,
            imp.steric_clash_score,
            imp.exposure_mismatch_score,
            imp.secondary_structure_compatibility,
            pert.network_preservation_score,
            pert.estimated_contacts_lost,
            pert.site_mean_betweenness * 10.0,
        ]
        ens_f = [rmsf, pers, float(imp.amber_energy_delta_kj_mol or 0.0) / 50.0, imp.structural_uncertainty]
        return wt_ctx, mut_imp, ens_f

    X_tr_bio = np.asarray([_seq_biophys_feat(r) for r in train], dtype=np.float64)
    X_te_bio = np.asarray([_seq_biophys_feat(r) for r in test], dtype=np.float64)

    tr_s = [_struct_feats(r) for r in train]
    te_s = [_struct_feats(r) for r in test]

    X_tr_wt = np.hstack([X_tr_bio, np.asarray([x[0] for x in tr_s])])
    X_te_wt = np.hstack([X_te_bio, np.asarray([x[0] for x in te_s])])

    X_tr_inter = np.hstack([X_tr_wt, np.asarray([x[1] for x in tr_s])])
    X_te_inter = np.hstack([X_te_wt, np.asarray([x[1] for x in te_s])])

    X_tr_ens = np.hstack([X_tr_inter, np.asarray([x[2] for x in tr_s])])
    X_te_ens = np.hstack([X_te_inter, np.asarray([x[2] for x in te_s])])

    # Supervised Ridge comparisons + Zero-Shot Structural & ESM-2 scores
    models: Dict[str, Tuple[np.ndarray, Optional[np.ndarray], str]] = {}

    # 1. Zero-shot ESM-2 WT marginal (when available)
    if wt_logprob_table:
        zs_esm = np.asarray([_seq_biophys_feat(r)[-1] for r in test], dtype=np.float64)
        models["zero_shot_esm2_sequence"] = (zs_esm, None, "PLM_DERIVED")

    # 2. Zero-shot Structure Plausibility (no assay labels!)
    zs_struct_scores = []
    zs_struct_uncs = []
    for r in test:
        imp = profile.impact_engine.evaluate(r.mutations, variant_id=r.variant_id, amber_cache_lookup=amber_table)
        zs_struct_scores.append(imp.structural_plausibility)
        zs_struct_uncs.append(imp.structural_uncertainty)
    models["zero_shot_full_structural_si"] = (
        np.asarray(zs_struct_scores, dtype=np.float64),
        np.asarray(zs_struct_uncs, dtype=np.float64),
        profile.record.provenance.evidence_class.value,
    )

    # 3. Zero-shot OpenMM AMBER14 negative energy delta (on zero-shot relaxed subset; zero supervised fitting)
    if amber_table:
        y_all = np.asarray([_direction_aligned_score(r, direction) for r in valid], dtype=np.float64)
        sub_idx = [i for i, r in enumerate(valid) if r.mutations[0].to_string() in amber_table]
        if len(sub_idx) >= 6:
            y_sub = y_all[sub_idx]
            de_sub = np.asarray([-amber_table[valid[i].mutations[0].to_string()]["amber_delta_e_kj_mol"] for i in sub_idx], dtype=np.float64)
            rho_a = float(spearmanr(y_sub, de_sub).statistic)
            pear_a = float(pearsonr(y_sub, de_sub).statistic)
            rows_amber = {
                "target": target_label,
                "split_protocol": split_protocol,
                "model": "zero_shot_openmm_amber14_neg_dE",
                "evidence_class": StructuralEvidenceClass.TEMPLATE_DERIVED.value,
                "n_train": 0,
                "n_test": len(sub_idx),
                "spearman_rho": 0.0 if math.isnan(rho_a) else rho_a,
                "pearson_r": 0.0 if math.isnan(pear_a) else pear_a,
                "rmse": None,
                "ndcg_20": _ndcg_at_k(y_sub, de_sub, 20),
                "top20_enrichment": _top_k_enrichment(y_sub, de_sub, 20),
                "unc_err_rho": None,
            }
        else:
            rows_amber = None
    else:
        rows_amber = None

    # 4. Supervised sequence & structure-conditioned models
    for mname, Xtr, Xte, ev_c in [
        ("supervised_biophys_seq_only", X_tr_bio, X_te_bio, "COMPUTED_FEATURE"),
        ("supervised_wt_context_struct", X_tr_wt, X_te_wt, profile.record.provenance.evidence_class.value),
        ("supervised_interaction_graph_si", X_tr_inter, X_te_inter, profile.record.provenance.evidence_class.value),
        ("supervised_full_ensemble_si", X_tr_ens, X_te_ens, profile.record.provenance.evidence_class.value),
    ]:
        reg = Ridge(alpha=2.0).fit(Xtr, y_train)
        pred = reg.predict(Xte)
        models[mname] = (pred, np.asarray(zs_struct_uncs, dtype=np.float64), ev_c)

    # Also TabularBootstrapSurrogate sequence-only baseline
    tab = TabularBootstrapSurrogate(wt_sequence, n_estimators=5, seed=seed).fit_variants(train)
    t_preds, t_uncs = [], []
    for r in test:
        pm, ps = tab.predict_with_uncertainty(r.mutations, sequence=r.mutated_sequence)
        t_preds.append(-pm if direction == "lower_is_better" else pm)
        t_uncs.append(ps)
    models["supervised_tabular_bootstrap_seq"] = (np.asarray(t_preds), np.asarray(t_uncs), "PREDICTED")

    results: List[Dict[str, Any]] = []
    for mname, (yp, yunc, ev_c) in models.items():
        rho = float(spearmanr(y_test, yp).statistic)
        pear = float(pearsonr(y_test, yp).statistic)
        rmse = float(np.sqrt(np.mean((y_test - yp) ** 2))) if mname.startswith("supervised_") else None
        ue_rho = None
        if yunc is not None and np.std(yunc) > 1e-9:
            err = np.abs(y_test - yp)
            c_ue = float(spearmanr(yunc, err).statistic)
            ue_rho = 0.0 if math.isnan(c_ue) else c_ue
        results.append({
            "target": target_label,
            "split_protocol": split_protocol,
            "model": mname,
            "evidence_class": ev_c,
            "n_train": len(train),
            "n_test": len(test),
            "spearman_rho": 0.0 if math.isnan(rho) else rho,
            "pearson_r": 0.0 if math.isnan(pear) else pear,
            "rmse": rmse,
            "ndcg_20": _ndcg_at_k(y_test, yp, 20),
            "top20_enrichment": _top_k_enrichment(y_test, yp, 20),
            "unc_err_rho": ue_rho,
        })
    if rows_amber is not None:
        results.append(rows_amber)
    return results


def run_phase15_evolution_matrix(
    bundles: Sequence[PreparedTargetBundle],
    profiles: Dict[str, TargetStructuralProfile],
    rlae_policy_builder: Callable[[], BaseStrategyPolicy],
    seeds: Sequence[int] = tuple(42 + 17 * i for i in range(20)),
    tracks: Sequence[SearchTrack] = ("blind_library_screening", "unconstrained_de_novo"),
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
) -> List[Dict[str, Any]]:
    """Evaluates B0–B8 cleanly at matched N_eval=180 & computes commensurable 4D core and 5D joint HV."""
    condition_defs: List[Tuple[str, Callable[[], BaseStrategyPolicy], StructuralMode, StructuralMemoryMode]] = [
        ("B0_phase13_moei_seq_only", lambda: StaticPolicyBaseline("static_moei"), "none", "disabled"),
        ("B1_phase14_rlae_dqn_seq_only", rlae_policy_builder, "none", "disabled"),
        ("B2_wt_context_structural", lambda: StaticPolicyBaseline("static_moei"), "wt_context", "disabled"),
        ("B3_mutation_aware_structural", lambda: StaticPolicyBaseline("static_moei"), "mutation_aware", "disabled"),
        ("B4_local_interaction_network", lambda: StaticPolicyBaseline("static_moei"), "interaction_network", "disabled"),
        ("B5_ensemble_aware_structural", lambda: StaticPolicyBaseline("static_moei"), "ensemble_aware", "disabled"),
        ("B6_full_structural_intelligence", rlae_policy_builder, "full_si", "enabled"),
        ("B7_full_si_no_structural_memory", rlae_policy_builder, "full_si", "disabled"),
        ("B8_full_si_randomized_structural_memory", rlae_policy_builder, "full_si", "randomized"),
    ]

    rows: List[Dict[str, Any]] = []
    for b in bundles:
        prof = profiles[b.dataset.dataset_id]
        posthoc_si = StructuralObjectiveAdapter(prof, mode="full_si")
        for trk in tracks:
            for cname, pol_fn, s_mode, smem_mode in condition_defs:
                t_c = time.perf_counter()
                pol = pol_fn()
                s_adp = StructuralObjectiveAdapter(prof, mode=s_mode) if s_mode != "none" else None
                s_mem = StructuralMemoryBridge(prof, mode=smem_mode, seed=42) if smem_mode != "disabled" else None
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
                    # Compute COMMENSURABLE 4D core HV and 5D joint structural-functional HV cleanly
                    core_inds: List[Individual] = []
                    joint_inds: List[Individual] = []
                    sp_vals, lp_vals, ip_vals, er_vals = [], [], [], []
                    for ind in front:
                        if not ind.is_feasible or ind.objectives_vector is None:
                            continue
                        sb = posthoc_si.evaluate_mutations(ind.mutations, variant_id=ind.id)
                        if sb.structural_plausibility is not None:
                            sp_vals.append(sb.structural_plausibility)
                        if sb.local_packing_compatibility is not None:
                            lp_vals.append(sb.local_packing_compatibility)
                        if sb.interaction_preservation is not None:
                            ip_vals.append(sb.interaction_preservation)
                        if sb.ensemble_robustness is not None:
                            er_vals.append(sb.ensemble_robustness)

                        c_ind = Individual(variant=ind.variant, is_feasible=True, objectives_vector=list(ind.objectives_vector[:4]))
                        core_inds.append(c_ind)
                        st_v = 0.0 if sb.structural_plausibility is None else float(sb.structural_plausibility)
                        j_ind = Individual(variant=ind.variant, is_feasible=True, objectives_vector=list(ind.objectives_vector[:4]) + [st_v])
                        joint_inds.append(j_ind)

                    hv_4d = compute_safe_hypervolume(core_inds, reference_point=[-0.5] * 4, n_mc_samples=4000, seed=s)
                    hv_5d = compute_safe_hypervolume(joint_inds, reference_point=[-0.5] * 5, n_mc_samples=4000, seed=s)

                    rows.append({
                        "dataset_id": b.dataset.dataset_id,
                        "target_role": b.target_role,
                        "track": trk,
                        "condition_name": cname,
                        "seed": s,
                        "unique_evaluations": rec.unique_evaluations,
                        "hv_4d_core": hv_4d,
                        "hv_5d_joint_si": hv_5d,
                        "feasible_rate": rec.feasible_candidate_rate,
                        "hamming_diversity": rec.hamming_diversity,
                        "measured_coverage": rec.measured_coverage,
                        "measured_function_mean": rec.measured_function_mean,
                        "structural_plausibility_mean": float(np.mean(sp_vals)) if sp_vals else None,
                        "local_packing_mean": float(np.mean(lp_vals)) if lp_vals else None,
                        "interaction_preservation_mean": float(np.mean(ip_vals)) if ip_vals else None,
                        "ensemble_robustness_mean": float(np.mean(er_vals)) if er_vals else None,
                        "structure_coverage": prof.qc_report.coverage_fraction,
                    })
                logger.info(f"  [{b.dataset.dataset_id} | {trk}] evaluated {cname} ({len(seeds)} seeds) in {time.perf_counter() - t_c:.1f}s")
    return rows


def summarize_and_contrast_phase15(
    rows: Sequence[Dict[str, Any]],
    reference_condition: str = "B6_full_structural_intelligence",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in rows:
        groups.setdefault((r["dataset_id"], r["track"], r["condition_name"]), []).append(r)

    summary: List[Dict[str, Any]] = []
    for (did, trk, cname), grp in sorted(groups.items()):
        n = len(grp)
        hv4 = np.asarray([g["hv_4d_core"] for g in grp], dtype=np.float64)
        hv5 = np.asarray([g["hv_5d_joint_si"] for g in grp], dtype=np.float64)
        mf = [g["measured_function_mean"] for g in grp if g["measured_function_mean"] is not None]
        sp = [g["structural_plausibility_mean"] for g in grp if g["structural_plausibility_mean"] is not None]
        ip = [g["interaction_preservation_mean"] for g in grp if g["interaction_preservation_mean"] is not None]
        er = [g["ensemble_robustness_mean"] for g in grp if g["ensemble_robustness_mean"] is not None]

        summary.append({
            "dataset_id": did,
            "target_role": grp[0]["target_role"],
            "track": trk,
            "condition_name": cname,
            "n_seeds": n,
            "hv4_mean": float(np.mean(hv4)),
            "hv4_ci95": float(1.96 * np.std(hv4, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "hv5_mean": float(np.mean(hv5)),
            "hv5_ci95": float(1.96 * np.std(hv5, ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
            "feasible_rate": float(np.mean([g["feasible_rate"] for g in grp])),
            "hamming_diversity_mean": float(np.mean([g["hamming_diversity"] for g in grp])),
            "measured_coverage": float(np.mean([g["measured_coverage"] for g in grp])),
            "measured_function_mean": float(np.mean(mf)) if mf else None,
            "structural_plausibility_mean": float(np.mean(sp)) if sp else None,
            "interaction_preservation_mean": float(np.mean(ip)) if ip else None,
            "ensemble_robustness_mean": float(np.mean(er)) if er else None,
        })

    contrasts: List[Dict[str, Any]] = []
    by_tt: Dict[Tuple[str, str], Dict[str, Dict[int, Tuple[float, float]]]] = {}
    for r in rows:
        by_tt.setdefault((r["dataset_id"], r["track"]), {}).setdefault(r["condition_name"], {})[r["seed"]] = (
            r["hv_4d_core"],
            r["hv_5d_joint_si"],
        )

    for (did, trk), cmap in sorted(by_tt.items()):
        ref_map = cmap.get(reference_condition)
        if not ref_map:
            continue
        p4_raw, p5_raw = [], []
        pend = []
        for cmp_n, c_map in sorted(cmap.items()):
            if cmp_n == reference_condition:
                continue
            shared = sorted(set(ref_map) & set(c_map))
            if len(shared) < 2:
                continue
            a4 = np.asarray([ref_map[s][0] for s in shared], dtype=np.float64)
            b4 = np.asarray([c_map[s][0] for s in shared], dtype=np.float64)
            a5 = np.asarray([ref_map[s][1] for s in shared], dtype=np.float64)
            b5 = np.asarray([c_map[s][1] for s in shared], dtype=np.float64)
            d4, d5 = a4 - b4, a5 - b5
            dz4 = float(np.mean(d4) / np.std(d4, ddof=1)) if np.std(d4, ddof=1) > 1e-12 else 0.0
            dz5 = float(np.mean(d5) / np.std(d5, ddof=1)) if np.std(d5, ddof=1) > 1e-12 else 0.0
            p4 = 1.0 if np.allclose(d4, 0.0) else float(ttest_rel(a4, b4).pvalue)
            p5 = 1.0 if np.allclose(d5, 0.0) else float(ttest_rel(a5, b5).pvalue)
            try:
                w4 = 1.0 if np.allclose(d4, 0.0) else float(wilcoxon(a4, b4).pvalue)
            except Exception:
                w4 = 1.0
            try:
                w5 = 1.0 if np.allclose(d5, 0.0) else float(wilcoxon(a5, b5).pvalue)
            except Exception:
                w5 = 1.0
            p4_raw.append(1.0 if math.isnan(p4) else p4)
            p5_raw.append(1.0 if math.isnan(p5) else p5)
            pend.append({
                "dataset_id": did,
                "track": trk,
                "reference_condition": reference_condition,
                "comparator_condition": cmp_n,
                "delta_hv4": float(np.mean(d4)),
                "cohens_dz4": dz4,
                "p_wilcoxon_hv4": 1.0 if math.isnan(w4) else w4,
                "delta_hv5": float(np.mean(d5)),
                "cohens_dz5": dz5,
                "p_wilcoxon_hv5": 1.0 if math.isnan(w5) else w5,
            })
        if pend:
            h4 = apply_holm_bonferroni(p4_raw)
            h5 = apply_holm_bonferroni(p5_raw)
            for row, hp4, hp5 in zip(pend, h4, h5):
                row["p_holm_hv4"] = float(hp4)
                row["p_holm_hv5"] = float(hp5)
                contrasts.append(row)
    return summary, contrasts
