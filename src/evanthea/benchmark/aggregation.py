"""Phase 11.7 Cross-Target Statistical Aggregation, Heterogeneity & LOTO Sensitivity."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import spearmanr

from evanthea.benchmark.schemas import BenchmarkMetricRecord, SearchBenchmarkRecord


def compute_cross_target_model_rankings(
    metric_records: Sequence[BenchmarkMetricRecord],
    protocol_filter: Optional[str] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Aggregates within-target standardized model ranks & heterogeneity without pooling raw scores.

    Returns:
        (cross_target_summary_rows, plm_vs_tabular_rows, leave_one_target_out_rows)
    """
    completed = [
        r
        for r in metric_records
        if r.status == "COMPLETED"
        and r.spearman_rho is not None
        and (protocol_filter is None or r.protocol == protocol_filter)
    ]

    # Group by (dataset_id, protocol) to rank models strictly WITHIN each target & protocol
    by_task: Dict[Tuple[str, str], Dict[str, List[BenchmarkMetricRecord]]] = {}
    for r in completed:
        by_task.setdefault((r.dataset_id, r.protocol), {}).setdefault(r.model_name, []).append(r)

    task_model_means: Dict[Tuple[str, str], Dict[str, Dict[str, float]]] = {}
    for task_key, m_map in by_task.items():
        task_model_means[task_key] = {}
        for m_name, recs in m_map.items():
            rhos = [float(x.spearman_rho) for x in recs if x.spearman_rho is not None]
            ndcgs = [float(x.ndcg_at_100) for x in recs if x.ndcg_at_100 is not None]
            covs = [float(x.coverage) for x in recs]
            uncs = [float(x.uncertainty_error_spearman) for x in recs if x.uncertainty_error_spearman is not None]
            task_model_means[task_key][m_name] = {
                "spearman": float(np.mean(rhos)),
                "ndcg100": float(np.mean(ndcgs)) if ndcgs else 0.0,
                "coverage": float(np.mean(covs)),
                "unc_rho": float(np.mean(uncs)) if uncs else float("nan"),
            }

        # Within-task rank (1 = highest Spearman)
        ordered = sorted(task_model_means[task_key].items(), key=lambda kv: kv[1]["spearman"], reverse=True)
        for rank_i, (m_name, _) in enumerate(ordered, start=1):
            task_model_means[task_key][m_name]["rank"] = float(rank_i)

    # Aggregate per model across tasks (heterogeneity across targets)
    models_seen = sorted({r.model_name for r in completed})
    summary_rows: List[Dict[str, Any]] = []
    for m_name in models_seen:
        rhos_m: List[float] = []
        ranks_m: List[float] = []
        ndcgs_m: List[float] = []
        covs_m: List[float] = []
        uncs_m: List[float] = []
        for _, m_dict in task_model_means.items():
            if m_name in m_dict:
                rhos_m.append(m_dict[m_name]["spearman"])
                ranks_m.append(m_dict[m_name]["rank"])
                ndcgs_m.append(m_dict[m_name]["ndcg100"])
                covs_m.append(m_dict[m_name]["coverage"])
                if not math.isnan(m_dict[m_name]["unc_rho"]):
                    uncs_m.append(m_dict[m_name]["unc_rho"])

        rho_arr = np.array(rhos_m, dtype=np.float64)
        mean_rho = float(np.mean(rho_arr)) if len(rho_arr) else 0.0
        sd_rho = float(np.std(rho_arr, ddof=1)) if len(rho_arr) > 1 else 0.0
        n_unsupported = sum(
            1
            for r in metric_records
            if r.model_name == m_name
            and r.status == "UNSUPPORTED"
            and (protocol_filter is None or r.protocol == protocol_filter)
        )
        summary_rows.append(
            {
                "model_name": m_name,
                "tasks_completed": len(rhos_m),
                "tasks_unsupported": n_unsupported,
                "mean_within_target_rank": float(np.mean(ranks_m)) if ranks_m else None,
                "mean_spearman_rho": mean_rho,
                "std_spearman_heterogeneity": sd_rho,
                "min_spearman_rho": float(np.min(rho_arr)) if len(rho_arr) else None,
                "max_spearman_rho": float(np.max(rho_arr)) if len(rho_arr) else None,
                "mean_ndcg_at_100": float(np.mean(ndcgs_m)) if ndcgs_m else None,
                "mean_coverage": float(np.mean(covs_m)) if covs_m else 0.0,
                "mean_uncertainty_error_rho": float(np.mean(uncs_m)) if uncs_m else None,
            }
        )
    summary_rows.sort(key=lambda r: (r["mean_within_target_rank"] or 999.0))

    # Specific hypothesis test: Does PLMClosedLoopSurrogate advantage on YAP1 generalize across targets?
    plm_vs_tab_rows: List[Dict[str, Any]] = []
    for (ds_id, proto), m_dict in sorted(task_model_means.items()):
        if "PLMClosedLoopSurrogate" in m_dict and "TabularBootstrapSurrogate" in m_dict:
            p_m = m_dict["PLMClosedLoopSurrogate"]
            t_m = m_dict["TabularBootstrapSurrogate"]
            plm_vs_tab_rows.append(
                {
                    "dataset_id": ds_id,
                    "protocol": proto,
                    "tabular_spearman": t_m["spearman"],
                    "plm_spearman": p_m["spearman"],
                    "delta_spearman_plm_minus_tab": p_m["spearman"] - t_m["spearman"],
                    "tabular_ndcg100": t_m["ndcg100"],
                    "plm_ndcg100": p_m["ndcg100"],
                    "delta_ndcg100_plm_minus_tab": p_m["ndcg100"] - t_m["ndcg100"],
                    "tabular_unc_rho": None if math.isnan(t_m["unc_rho"]) else t_m["unc_rho"],
                    "plm_unc_rho": None if math.isnan(p_m["unc_rho"]) else p_m["unc_rho"],
                    "winner": "PLMClosedLoopSurrogate" if p_m["spearman"] > t_m["spearman"] else "TabularBootstrapSurrogate",
                }
            )

    # Leave-one-target-out sensitivity for overall model rankings
    all_datasets = sorted({ds_id for ds_id, _ in task_model_means.keys()})
    loto_rows: List[Dict[str, Any]] = []
    for dropped_ds in all_datasets:
        kept_tasks = {k: v for k, v in task_model_means.items() if k[0] != dropped_ds}
        if not kept_tasks:
            continue
        rank_by_model: Dict[str, List[float]] = {}
        for _, m_dict in kept_tasks.items():
            for m_name, vals in m_dict.items():
                rank_by_model.setdefault(m_name, []).append(vals["rank"])
        ordered_loto = sorted(
            ((m, float(np.mean(rks))) for m, rks in rank_by_model.items()),
            key=lambda kv: kv[1],
        )
        loto_rows.append(
            {
                "dropped_dataset": dropped_ds,
                "top1_model_without_dataset": ordered_loto[0][0],
                "top1_mean_rank": ordered_loto[0][1],
                "top2_model_without_dataset": ordered_loto[1][0] if len(ordered_loto) > 1 else None,
                "ranking_order": " > ".join(m for m, _ in ordered_loto[:5]),
            }
        )

    return summary_rows, plm_vs_tab_rows, loto_rows


def summarize_search_heterogeneity(
    search_records: Sequence[SearchBenchmarkRecord],
) -> List[Dict[str, Any]]:
    """Summarizes target-by-algorithm search rankings separately for blind_library vs de_novo."""
    rows: List[Dict[str, Any]] = []
    for exp_type in ("blind_library_screening", "unconstrained_de_novo"):
        sub = [
            r
            for r in search_records
            if r.experiment_type == exp_type and r.status == "COMPLETED" and r.measured_archive_mean is not None
        ]
        by_target: Dict[Tuple[str, str], List[SearchBenchmarkRecord]] = {}
        for r in sub:
            by_target.setdefault((r.dataset_id, r.surrogate_name), []).append(r)

        algo_ranks: Dict[Tuple[str, str], List[float]] = {}
        for (_, surr_name), recs in by_target.items():
            ordered = sorted(recs, key=lambda x: float(x.measured_archive_mean or -1e9), reverse=True)
            for rk, rec in enumerate(ordered, start=1):
                algo_ranks.setdefault((surr_name, rec.algorithm), []).append(float(rk))

        for (surr_name, algo), rks in sorted(algo_ranks.items()):
            matching = [
                r
                for r in sub
                if r.surrogate_name == surr_name and r.algorithm == algo
            ]
            rows.append(
                {
                    "experiment_type": exp_type,
                    "surrogate_name": surr_name,
                    "algorithm": algo,
                    "targets_evaluated": len(matching),
                    "mean_within_target_rank": float(np.mean(rks)),
                    "min_rank": float(np.min(rks)),
                    "max_rank": float(np.max(rks)),
                    "mean_coverage": float(np.mean([r.measured_coverage for r in matching])),
                    "mean_top5pct_hit_rate": float(np.mean([r.top5pct_hit_rate or 0.0 for r in matching])),
                }
            )
    return rows
