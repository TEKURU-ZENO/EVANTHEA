"""Phase 12.7 Controlled 10-Arm SEM Ablation Runner (M0-M9, 20 paired seeds, N_eval=180)."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import _save_split_manifest
from evanthea.memory.evaluation import DEFAULT_ABLATION_GROUPS, run_controlled_memory_ablation
from evanthea.memory.evaluation.memory_metrics import AblationSeedMetric

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase12.ablation")


def main() -> None:
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    out_dir = Path("reports/phase12")
    ab_dir = out_dir / "ablations"
    mf_dir = out_dir / "manifests"
    arch_dir = out_dir / "run_archives"
    ab_dir.mkdir(parents=True, exist_ok=True)
    mf_dir.mkdir(parents=True, exist_ok=True)

    dev_datasets = [
        ("development", reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")),
        ("development", reg.load_dataset("SPG1_STRSG_Olson_2014")),
        ("confirmatory_frozen", reg.load_dataset("YAP1_HUMAN_Araya_2012")),
    ]
    seeds = tuple(42 + 17 * i for i in range(20))

    all_metrics: List[AblationSeedMetric] = []
    for role, ds in dev_datasets:
        logger.info(f"[Phase 12 Ablation] Saving compact split manifest & running M0-M9 ({len(seeds)} seeds) on {ds.dataset_id} [{role}]...")
        _, _, _, split_mf = ds.get_split("mutation_order", seed=42, max_test_multis=25000)
        _save_split_manifest(split_mf, mf_dir)

        metrics = run_controlled_memory_ablation(
            dataset=ds,
            target_role=role,  # type: ignore[arg-type]
            groups=DEFAULT_ABLATION_GROUPS,
            seeds=seeds,
            experiment_types=("blind_library_screening", "unconstrained_de_novo"),
            budget_evaluations=180,
            population_size=20,
            max_generations=9,
            max_library_size=25000,
            use_plm_surrogate=False,
            run_archives_dir=arch_dir,
        )
        all_metrics.extend(metrics)

    csv_path = ab_dir / "ablation_seed_metrics.csv"
    rows = [m.model_dump() for m in all_metrics]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved {len(rows)} M0-M9 per-seed ablation records -> {csv_path}")


if __name__ == "__main__":
    main()
