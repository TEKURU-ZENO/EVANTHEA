"""Phase 12.7-12.9 Paired Statistical Synthesis & Cross-Target SEM Ablation Comparison."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from evanthea.memory.evaluation.memory_metrics import AblationGroupSummary, AblationSeedMetric
from evanthea.verification import apply_holm_bonferroni


def _mean_ci95(values: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    arr = np.array(values, dtype=np.float64)
    ci = float(1.96 * np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return float(np.mean(arr)), ci


def summarize_ablation_groups(seed_metrics: Sequence[AblationSeedMetric]) -> List[AblationGroupSummary]:
    """Aggregates per-seed ablation telemetry cleanly per (dataset, experiment_type, surrogate, group)."""
    grouped: Dict[Tuple[str, str, str, str, str], List[AblationSeedMetric]] = {}
    for m in seed_metrics:
        key = (m.dataset_id, m.target_role, m.experiment_type, m.surrogate_name, m.ablation_group)
        grouped.setdefault(key, []).append(m)

    summaries: List[AblationGroupSummary] = []
    for (ds_id, role, exp_type, surr, grp), rows in sorted(grouped.items()):
        t1s = [r.measured_top1 for r in rows if r.measured_top1 is not None]
        ams = [r.measured_archive_mean for r in rows if r.measured_archive_mean is not None]
        qpe = [r.quality_per_unique_eval for r in rows if r.quality_per_unique_eval is not None]
        t1_m, t1_ci = _mean_ci95(t1s)
        am_m, am_ci = _mean_ci95(ams)
        qpe_m, _ = _mean_ci95(qpe)
        cov = float(np.mean([r.measured_coverage for r in rows]))
        scope = "unconditional_100pct_measured" if cov >= 0.999 else f"conditional_partial_coverage ({cov*100:.1f}%)"

        summaries.append(
            AblationGroupSummary(
                dataset_id=ds_id,
                target_role=role,  # type: ignore[arg-type]
                experiment_type=exp_type,  # type: ignore[arg-type]
                surrogate_name=surr,
                ablation_group=grp,
                n_seeds=len(rows),
                budget_evaluations=rows[0].budget_evaluations,
                mean_unique_evaluations=float(np.mean([r.unique_evaluations for r in rows])),
                mean_total_proposals=float(np.mean([r.total_proposals for r in rows])),
                mean_cache_hits=float(np.mean([r.cache_hits for r in rows])),
                measured_coverage=cov,
                measured_top1_mean=t1_m,
                measured_top1_ci95=t1_ci,
                measured_archive_mean=am_m,
                measured_archive_ci95=am_ci,
                quality_per_unique_eval_mean=qpe_m,
                top5pct_hit_rate=float(np.mean([r.top5pct_hit_rate for r in rows])),
                beats_best_single_rate=float(np.mean([r.beats_best_single_rate for r in rows])),
                hypervolume_mean=float(np.mean([r.hypervolume for r in rows])),
                hamming_diversity_mean=float(np.mean([r.hamming_diversity for r in rows])),
                position_entropy_mean=float(np.mean([r.position_entropy for r in rows])),
                landscape_regions_mean=float(np.mean([r.landscape_regions_explored for r in rows])),
                unique_candidate_rate_mean=float(np.mean([r.unique_candidate_rate for r in rows])),
                retrieval_evidence_rate_mean=float(np.mean([r.retrieval_evidence_rate for r in rows])),
                mean_retrieval_latency_ms=float(np.mean([r.mean_retrieval_latency_ms for r in rows])),
                mean_retrieval_time_sec=float(np.mean([r.retrieval_time_sec for r in rows])),
                mean_model_eval_time_sec=float(np.mean([r.model_eval_time_sec for r in rows])),
                mean_total_runtime_sec=float(np.mean([r.total_runtime_sec for r in rows])),
                comparison_scope=scope,
            )
        )
    return summaries


def compute_paired_ablation_contrasts(
    seed_metrics: Sequence[AblationSeedMetric],
    reference_group: str = "M2_full_semantic_memory",
) -> List[Dict[str, Any]]:
    """Performs paired t-test, Wilcoxon & Cohen's d_z comparing every arm against reference M2 with Holm correction."""
    buckets: Dict[Tuple[str, str, str, str], Dict[int, AblationSeedMetric]] = {}
    for m in seed_metrics:
        buckets.setdefault((m.dataset_id, m.target_role, m.experiment_type, m.ablation_group), {})[m.seed] = m

    tasks = sorted({(m.dataset_id, m.target_role, m.experiment_type) for m in seed_metrics})
    contrasts: List[Dict[str, Any]] = []

    for ds_id, role, exp_type in tasks:
        ref_map = buckets.get((ds_id, role, exp_type, reference_group), {})
        if not ref_map:
            continue

        task_groups = sorted(
            grp
            for (d, r, e, grp) in buckets.keys()
            if d == ds_id and r == role and e == exp_type and grp != reference_group
        )
        raw_p_list: List[float] = []
        pending_rows: List[Dict[str, Any]] = []

        for grp in task_groups:
            cmp_map = buckets[(ds_id, role, exp_type, grp)]
            common_seeds = sorted(set(ref_map.keys()) & set(cmp_map.keys()))
            paired = [
                (ref_map[s].measured_archive_mean, cmp_map[s].measured_archive_mean)
                for s in common_seeds
                if ref_map[s].measured_archive_mean is not None and cmp_map[s].measured_archive_mean is not None
            ]
            ref_top1s = [ref_map[s].measured_top1 for s in common_seeds if ref_map[s].measured_top1 is not None]
            cmp_top1s = [cmp_map[s].measured_top1 for s in common_seeds if cmp_map[s].measured_top1 is not None]

            if len(paired) >= 3:
                a = np.array([x[0] for x in paired], dtype=np.float64)
                b = np.array([x[1] for x in paired], dtype=np.float64)
                diff = a - b
                mean_diff = float(np.mean(diff))
                sd = float(np.std(diff, ddof=1))
                dz = float(mean_diff / sd) if sd > 1e-12 else 0.0
                _, pt = ttest_rel(a, b)
                p_raw = float(pt) if not math.isnan(float(pt)) else 1.0
                try:
                    _, pw = wilcoxon(a, b) if np.any(diff != 0) else (0.0, 1.0)
                    p_wil = float(pw)
                except ValueError:
                    p_wil = 1.0
            else:
                mean_diff = 0.0
                dz = 0.0
                p_raw = 1.0
                p_wil = 1.0

            raw_p_list.append(p_raw)
            pending_rows.append(
                {
                    "dataset_id": ds_id,
                    "target_role": role,
                    "experiment_type": exp_type,
                    "reference_group": reference_group,
                    "comparator_group": grp,
                    "n_paired_seeds": len(paired),
                    "ref_archive_mean": float(np.mean([ref_map[s].measured_archive_mean for s in common_seeds if ref_map[s].measured_archive_mean is not None])) if any(ref_map[s].measured_archive_mean is not None for s in common_seeds) else None,
                    "cmp_archive_mean": float(np.mean([cmp_map[s].measured_archive_mean for s in common_seeds if cmp_map[s].measured_archive_mean is not None])) if any(cmp_map[s].measured_archive_mean is not None for s in common_seeds) else None,
                    "delta_archive_mean_ref_minus_cmp": mean_diff,
                    "delta_top1_mean": (float(np.mean(ref_top1s)) - float(np.mean(cmp_top1s))) if (ref_top1s and cmp_top1s) else None,
                    "cohens_dz": dz,
                    "paired_p_raw": p_raw,
                    "wilcoxon_p": p_wil,
                    "paired_p_holm": 1.0,
                }
            )

        holm_ps = apply_holm_bonferroni(raw_p_list) if raw_p_list else []
        for row, hp in zip(pending_rows, holm_ps):
            row["paired_p_holm"] = hp
            contrasts.append(row)

    return contrasts
