"""Phase 11.7 Cross-Target Statistical Analysis & Final Report Generator."""

from __future__ import annotations

import ast
import csv
import json
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.reporting import generate_phase11_reports
from evanthea.benchmark.schemas import BenchmarkMetricRecord, SearchBenchmarkRecord

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase11.analyze")


def _opt_float(val: Any) -> Optional[float]:
    if val is None or str(val).strip() == "":
        return None
    return float(val)


def _opt_int(val: Any) -> Optional[int]:
    if val is None or str(val).strip() == "":
        return None
    return int(float(val))


def main() -> None:
    out_dir = Path("reports/phase11")
    bench_csv = out_dir / "benchmarks" / "benchmark_matrix.csv"
    search_csv = out_dir / "benchmarks" / "search_benchmark_matrix.csv"

    metric_records: List[BenchmarkMetricRecord] = []
    with open(bench_csv, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            raw_tp = row.get("target_transform_params", "{}")
            try:
                tp = json.loads(raw_tp) if raw_tp else {}
            except json.JSONDecodeError:
                tp = ast.literal_eval(raw_tp) if raw_tp else {}
            metric_records.append(
                BenchmarkMetricRecord(
                    dataset_id=row["dataset_id"],
                    assay_property=row["assay_property"],
                    protocol=row["protocol"],  # type: ignore[arg-type]
                    seed=int(row["seed"]),
                    model_name=row["model_name"],
                    model_category=row["model_category"],
                    status=row["status"],  # type: ignore[arg-type]
                    unsupported_reason=row.get("unsupported_reason") or None,
                    n_train=int(row["n_train"]),
                    n_val=int(row["n_val"]),
                    n_test_total=int(row["n_test_total"]),
                    n_valid_predictions=int(row["n_valid_predictions"]),
                    coverage=float(row["coverage"]),
                    mae=_opt_float(row.get("mae")),
                    rmse=_opt_float(row.get("rmse")),
                    pearson_r=_opt_float(row.get("pearson_r")),
                    spearman_rho=_opt_float(row.get("spearman_rho")),
                    r2=_opt_float(row.get("r2")),
                    ndcg_at_50=_opt_float(row.get("ndcg_at_50")),
                    ndcg_at_100=_opt_float(row.get("ndcg_at_100")),
                    top5pct_enrichment=_opt_float(row.get("top5pct_enrichment")),
                    top10pct_enrichment=_opt_float(row.get("top10pct_enrichment")),
                    top5pct_hit_rate=_opt_float(row.get("top5pct_hit_rate")),
                    top10pct_hit_rate=_opt_float(row.get("top10pct_hit_rate")),
                    precision_at_20=_opt_float(row.get("precision_at_20")),
                    calibration_ece=_opt_float(row.get("calibration_ece")),
                    pi_coverage_95=_opt_float(row.get("pi_coverage_95")),
                    pi_width_95=_opt_float(row.get("pi_width_95")),
                    uncertainty_error_spearman=_opt_float(row.get("uncertainty_error_spearman")),
                    ood_auroc=_opt_float(row.get("ood_auroc")),
                    runtime_sec=float(row.get("runtime_sec") or 0.0),
                    peak_memory_mb=_opt_float(row.get("peak_memory_mb")),
                    forward_passes=_opt_int(row.get("forward_passes")),
                    unique_sequences_evaluated=int(row.get("unique_sequences_evaluated") or 0),
                    target_transform_mode=row.get("target_transform_mode") or "identity",
                    target_transform_params=tp,
                )
            )

    search_records: List[SearchBenchmarkRecord] = []
    if search_csv.is_file():
        with open(search_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                search_records.append(
                    SearchBenchmarkRecord(
                        dataset_id=row["dataset_id"],
                        experiment_type=row["experiment_type"],  # type: ignore[arg-type]
                        surrogate_name=row["surrogate_name"],
                        algorithm=row["algorithm"],
                        enable_memory=str(row["enable_memory"]).lower() == "true",
                        status=row["status"],  # type: ignore[arg-type]
                        unsupported_reason=row.get("unsupported_reason") or None,
                        n_seeds=int(row["n_seeds"]),
                        budget_evaluations=int(row["budget_evaluations"]),
                        measured_coverage=float(row["measured_coverage"]),
                        measured_top1_mean=_opt_float(row.get("measured_top1_mean")),
                        measured_top1_ci95=_opt_float(row.get("measured_top1_ci95")),
                        measured_archive_mean=_opt_float(row.get("measured_archive_mean")),
                        measured_archive_ci95=_opt_float(row.get("measured_archive_ci95")),
                        top5pct_hit_rate=_opt_float(row.get("top5pct_hit_rate")),
                        beats_best_single_rate=_opt_float(row.get("beats_best_single_rate")),
                        hypervolume_mean=_opt_float(row.get("hypervolume_mean")),
                        unique_candidates_per_budget=_opt_float(row.get("unique_candidates_per_budget")),
                        paired_p_raw=_opt_float(row.get("paired_p_raw")),
                        paired_p_holm=_opt_float(row.get("paired_p_holm")),
                        wilcoxon_p=_opt_float(row.get("wilcoxon_p")),
                        paired_cohens_dz=_opt_float(row.get("paired_cohens_dz")),
                        comparison_scope=row.get("comparison_scope") or "unconditional_all_measured",
                    )
                )

    rep_path = generate_phase11_reports(metric_records, search_records, out_dir=out_dir)
    logger.info(f"Generated Phase 11 Final Report & cross-target CSVs -> {rep_path}")


if __name__ == "__main__":
    main()
