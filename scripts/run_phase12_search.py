"""Phase 12.8 Confirmatory PLM-Surrogate SEM Search Comparison (M0 vs M1 vs M2 vs M4, 20 seeds)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.memory.evaluation import run_controlled_memory_ablation
from evanthea.memory.evaluation.memory_metrics import AblationSeedMetric

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase12.search")


def main() -> None:
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    out_dir = Path("reports/phase12")
    search_dir = out_dir / "search"
    arch_dir = out_dir / "run_archives"
    search_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("development", reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")),
        ("development", reg.load_dataset("SPG1_STRSG_Olson_2014")),
        ("confirmatory_frozen", reg.load_dataset("YAP1_HUMAN_Araya_2012")),
    ]
    seeds = tuple(42 + 17 * i for i in range(20))
    plm_groups = (
        "M0_no_memory",
        "M1_exact_cache_only",
        "M2_full_semantic_memory",
        "M4_shuffled_evidence",
    )

    all_metrics: List[AblationSeedMetric] = []
    for role, ds in targets:
        logger.info(f"[Phase 12 PLM Search] Running PLMClosedLoopSurrogate M0/M1/M2/M4 ({len(seeds)} seeds) on {ds.dataset_id} [{role}]...")
        metrics = run_controlled_memory_ablation(
            dataset=ds,
            target_role=role,  # type: ignore[arg-type]
            groups=plm_groups,
            seeds=seeds,
            experiment_types=("blind_library_screening",),
            budget_evaluations=180,
            population_size=20,
            max_generations=9,
            max_library_size=25000,
            use_plm_surrogate=True,
            run_archives_dir=arch_dir,
        )
        all_metrics.extend(metrics)

    csv_path = search_dir / "plm_sem_search_metrics.csv"
    rows = [m.model_dump() for m in all_metrics]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved {len(rows)} PLM SEM per-seed search records -> {csv_path}")


if __name__ == "__main__":
    main()
