"""Phase 13 Statistical Analysis & Pareto Indicator Aggregator."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.optimization.orchestration import MOSeedMetricRecord, summarize_and_compare_phase13

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase13.analyze")


def _opt_float(v: Any) -> Optional[float]:
    if v is None or str(v).strip() == "":
        return None
    return float(v)


def _load_csv(path: Path) -> List[MOSeedMetricRecord]:
    if not path.is_file():
        return []
    out: List[MOSeedMetricRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(
                MOSeedMetricRecord(
                    dataset_id=row["dataset_id"],
                    target_role=row["target_role"],  # type: ignore[arg-type]
                    track=row["track"],  # type: ignore[arg-type]
                    experiment_family=row["experiment_family"],  # type: ignore[arg-type]
                    condition_name=row["condition_name"],
                    seed=int(row["seed"]),
                    budget_evaluations=int(row["budget_evaluations"]),
                    unique_evaluations=int(row["unique_evaluations"]),
                    cache_hits=int(row["cache_hits"]),
                    hypervolume=float(row["hypervolume"]),
                    hypervolume_per_unique_eval=float(row["hypervolume_per_unique_eval"]),
                    spacing=float(row["spacing"]),
                    igd_plus=_opt_float(row.get("igd_plus")),
                    epsilon_indicator=_opt_float(row.get("epsilon_indicator")),
                    generational_distance=_opt_float(row.get("generational_distance")),
                    archive_size=int(row["archive_size"]),
                    archive_stability=float(row["archive_stability"]),
                    feasible_candidate_rate=float(row["feasible_candidate_rate"]),
                    soft_feasible_rate=float(row["soft_feasible_rate"]),
                    hamming_diversity=float(row["hamming_diversity"]),
                    position_entropy=float(row["position_entropy"]),
                    cluster_count=float(row["cluster_count"]),
                    measured_coverage=float(row["measured_coverage"]),
                    measured_function_mean=_opt_float(row.get("measured_function_mean")),
                    measured_function_top1=_opt_float(row.get("measured_function_top1")),
                    predicted_function_mean=float(row["predicted_function_mean"]),
                    plausibility_mean=float(row["plausibility_mean"]),
                    stability_solubility_mean=float(row["stability_solubility_mean"]),
                    novelty_mean=float(row["novelty_mean"]),
                    runtime_sec=float(row["runtime_sec"]),
                    tradeoff_records_learned=int(row["tradeoff_records_learned"]),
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
    out_dir = Path("reports/phase13")
    ind_dir = out_dir / "indicators"
    bench_recs = _load_csv(out_dir / "search" / "benchmark_seed_metrics.csv")
    ab_recs = _load_csv(out_dir / "ablations" / "ablation_seed_metrics.csv")

    if bench_recs:
        b_sum, b_con = summarize_and_compare_phase13(bench_recs, reference_condition="evanthea_moei_sem")
        _write_csv(ind_dir / "benchmark_summary.csv", b_sum)
        _write_csv(ind_dir / "benchmark_contrasts.csv", b_con)

    if ab_recs:
        a_sum, a_con = summarize_and_compare_phase13(ab_recs, reference_condition="full_moei_sem")
        _write_csv(ind_dir / "ablation_summary.csv", a_sum)
        _write_csv(ind_dir / "ablation_contrasts.csv", a_con)

    logger.info("Completed Phase 13 Pareto indicator summaries & Holm-corrected contrasts.")


if __name__ == "__main__":
    main()
