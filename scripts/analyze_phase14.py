"""Phase 14.9 Statistical Analysis, Policy Stability (CV) & Holm-Bonferroni Contrasts."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.rl.rlae_runner import RLAESeedMetricRecord, summarize_and_contrast_phase14

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase14.analyze")


def _load_records(csv_path: Path) -> List[RLAESeedMetricRecord]:
    out: List[RLAESeedMetricRecord] = []
    if not csv_path.is_file():
        return out
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cleaned: Dict[str, Any] = {}
            for k, v in row.items():
                if v == "" or v is None:
                    cleaned[k] = None
                elif k in {"budget_evaluations", "unique_evaluations", "cache_hits", "archive_size", "seed", "tradeoff_records_learned", "fallback_count"}:
                    cleaned[k] = int(v)
                elif k in {"dataset_id", "target_role", "track", "experiment_family", "condition_name", "transfer_status", "reward_mode", "memory_mode"}:
                    cleaned[k] = v
                else:
                    cleaned[k] = float(v)
            out.append(RLAESeedMetricRecord(**cleaned))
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
    out_dir = Path("reports/phase14")
    ind_dir = out_dir / "indicators"
    ind_dir.mkdir(parents=True, exist_ok=True)

    bench_recs = _load_records(out_dir / "search" / "benchmark_seed_metrics.csv")
    if bench_recs:
        b_sum, b_con = summarize_and_contrast_phase14(bench_recs, reference_condition="hierarchical_sem_rl")
        _write_csv(ind_dir / "benchmark_summary.csv", b_sum)
        _write_csv(ind_dir / "benchmark_contrasts.csv", b_con)

    ab_recs = _load_records(out_dir / "ablations" / "ablation_seed_metrics.csv")
    if ab_recs:
        a_sum, a_con = summarize_and_contrast_phase14(ab_recs, reference_condition="hierarchical_sem_rl")
        _write_csv(ind_dir / "ablation_summary.csv", a_sum)
        _write_csv(ind_dir / "ablation_contrasts.csv", a_con)

    logger.info("Completed Phase 14 RLAE statistical summaries, seed-CV stability & Holm contrasts.")


if __name__ == "__main__":
    main()
