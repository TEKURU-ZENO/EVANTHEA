"""Phase 11.6 Multi-Target Matched-Budget Search Benchmark Runner."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import run_search_benchmark_matrix

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase11.search")


def main() -> None:
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    out_dir = Path("reports/phase11")
    bench_dir = out_dir / "benchmarks"
    archives_dir = out_dir / "run_archives"
    bench_dir.mkdir(parents=True, exist_ok=True)

    gfp = reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")
    gb1 = reg.load_dataset("SPG1_STRSG_Olson_2014")
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    tem1 = reg.load_dataset("BLAT_ECOLX_Firnberg_2014")

    seeds = tuple(42 + i * 17 for i in range(10))
    logger.info(f"Running Phase 11.6 multi-target search (N_eval=180, {len(seeds)} seeds) across GFP, GB1, YAP1, TEM-1...")
    search_records = run_search_benchmark_matrix(
        datasets=[gfp, gb1, yap1, tem1],
        seeds=seeds,
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
        max_library_size=25000,
        run_archives_dir=archives_dir,
        include_plm_surrogate=True,
    )

    csv_path = bench_dir / "search_benchmark_matrix.csv"
    rows = [r.model_dump() for r in search_records]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved {len(search_records)} search benchmark records -> {csv_path}")


if __name__ == "__main__":
    main()
