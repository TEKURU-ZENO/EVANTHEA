"""Phase 12.8 Statistical Analysis & Retrieval Diagnostics Aggregator."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.memory.evaluation.comparison import compute_paired_ablation_contrasts, summarize_ablation_groups
from evanthea.memory.evaluation.memory_metrics import AblationSeedMetric

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase12.analyze")


def _load_seed_csv(path: Path) -> List[AblationSeedMetric]:
    if not path.is_file():
        return []
    out: List[AblationSeedMetric] = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(
                AblationSeedMetric(
                    dataset_id=row["dataset_id"],
                    target_role=row["target_role"],  # type: ignore[arg-type]
                    experiment_type=row["experiment_type"],  # type: ignore[arg-type]
                    surrogate_name=row["surrogate_name"],
                    ablation_group=row["ablation_group"],
                    seed=int(row["seed"]),
                    budget_evaluations=int(row["budget_evaluations"]),
                    unique_evaluations=int(row["unique_evaluations"]),
                    total_proposals=int(row["total_proposals"]),
                    cache_hits=int(row["cache_hits"]),
                    cache_hit_rate=float(row["cache_hit_rate"]),
                    measured_coverage=float(row["measured_coverage"]),
                    measured_top1=float(row["measured_top1"]) if row["measured_top1"] != "" else None,
                    measured_archive_mean=float(row["measured_archive_mean"]) if row["measured_archive_mean"] != "" else None,
                    quality_per_unique_eval=float(row["quality_per_unique_eval"]) if row["quality_per_unique_eval"] != "" else None,
                    top5pct_hit_rate=float(row["top5pct_hit_rate"]),
                    beats_best_single_rate=float(row["beats_best_single_rate"]),
                    hypervolume=float(row["hypervolume"]),
                    hamming_diversity=float(row["hamming_diversity"]),
                    position_entropy=float(row["position_entropy"]),
                    landscape_regions_explored=int(row["landscape_regions_explored"]),
                    unique_candidate_rate=float(row["unique_candidate_rate"]),
                    retrieval_evidence_rate=float(row["retrieval_evidence_rate"]),
                    mean_retrieval_latency_ms=float(row["mean_retrieval_latency_ms"]),
                    retrieval_time_sec=float(row["retrieval_time_sec"]),
                    model_eval_time_sec=float(row["model_eval_time_sec"]),
                    total_runtime_sec=float(row["total_runtime_sec"]),
                )
            )
    return out


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    out_dir = Path("reports/phase12")
    tab_metrics = _load_seed_csv(out_dir / "ablations" / "ablation_seed_metrics.csv")
    plm_metrics = _load_seed_csv(out_dir / "search" / "plm_sem_search_metrics.csv")

    tab_summaries = [s.model_dump() for s in summarize_ablation_groups(tab_metrics)]
    tab_contrasts = compute_paired_ablation_contrasts(tab_metrics, reference_group="M2_full_semantic_memory")

    plm_summaries = [s.model_dump() for s in summarize_ablation_groups(plm_metrics)] if plm_metrics else []
    plm_contrasts = (
        compute_paired_ablation_contrasts(plm_metrics, reference_group="M2_full_semantic_memory")
        if plm_metrics
        else []
    )

    _write_csv(out_dir / "ablations" / "ablation_group_summary.csv", tab_summaries)
    _write_csv(out_dir / "cross_target" / "paired_ablation_contrasts_tabular.csv", tab_contrasts)
    if plm_summaries:
        _write_csv(out_dir / "search" / "plm_sem_group_summary.csv", plm_summaries)
        _write_csv(out_dir / "cross_target" / "paired_ablation_contrasts_plm.csv", plm_contrasts)

    # Retrieval diagnostics summary across all runs
    ret_rows = [
        {
            "dataset_id": s["dataset_id"],
            "target_role": s["target_role"],
            "experiment_type": s["experiment_type"],
            "surrogate_name": s["surrogate_name"],
            "ablation_group": s["ablation_group"],
            "retrieval_evidence_rate": s["retrieval_evidence_rate_mean"],
            "mean_retrieval_latency_ms": s["mean_retrieval_latency_ms"],
            "mean_retrieval_time_sec": s["mean_retrieval_time_sec"],
            "mean_model_eval_time_sec": s["mean_model_eval_time_sec"],
            "mean_total_runtime_sec": s["mean_total_runtime_sec"],
            "landscape_regions_mean": s["landscape_regions_mean"],
        }
        for s in (tab_summaries + plm_summaries)
    ]
    _write_csv(out_dir / "retrieval" / "retrieval_diagnostics_summary.csv", ret_rows)
    (out_dir / "retrieval" / "phase12_analysis_metadata.json").write_text(
        json.dumps(
            {
                "tabular_records": len(tab_metrics),
                "plm_records": len(plm_metrics),
                "tabular_contrasts": len(tab_contrasts),
                "plm_contrasts": len(plm_contrasts),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    logger.info("Completed Phase 12 statistical synthesis & retrieval diagnostics.")


if __name__ == "__main__":
    main()
