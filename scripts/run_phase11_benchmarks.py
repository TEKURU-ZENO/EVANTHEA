"""Phase 11.5 Standardized Multi-Target Model Benchmark Runner."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import sys
from typing import List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.model_registry import get_default_model_registry
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import run_predictor_benchmark_matrix
from evanthea.benchmark.schemas import SplitProtocolName

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase11.benchmarks")


def main() -> None:
    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    out_dir = Path("reports/phase11")
    manifest_dir = out_dir / "manifests"
    bench_dir = out_dir / "benchmarks"
    bench_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading ProteinGym and FireProtDB datasets from unified registry...")
    gfp = reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")
    gb1 = reg.load_dataset("SPG1_STRSG_Olson_2014")
    yap1 = reg.load_dataset("YAP1_HUMAN_Araya_2012")
    tem1 = reg.load_dataset("BLAT_ECOLX_Firnberg_2014")

    # Separate FireProtDB ddG vs dTm multi-protein datasets + top qualified single-protein subsets
    fp_ddg_all = reg.load_dataset("FireProtDB_ddG_v2")
    fp_dtm_all = reg.load_dataset("FireProtDB_dTm_v2")
    fp_ddg_p06654 = fp_ddg_all.subset_by_uniprot("P06654")
    fp_ddg_p00644 = fp_ddg_all.subset_by_uniprot("P00644")
    fp_dtm_p00720 = fp_dtm_all.subset_by_uniprot("P00720")

    shared_ctx = {}
    models = get_default_model_registry(include_heavy_plm=True, plm_epochs=10)

    # 1. Core single-protein standardized protocols (including UNSUPPORTED assertions e.g. TEM-1 mutation_order)
    core_datasets = [gfp, gb1, yap1, tem1, fp_ddg_p06654, fp_ddg_p00644, fp_dtm_p00720]
    core_protocols: List[SplitProtocolName] = ["mutation_order", "position_held_out", "replicate_grouped"]

    logger.info("Running core predictor benchmark matrix across 7 target views x 3 protocols x 8 models...")
    records = run_predictor_benchmark_matrix(
        datasets=core_datasets,
        protocols=core_protocols,
        models=models,
        seeds=(42,),
        manifest_dir=manifest_dir,
        max_test_eval=1500,
        shared_context=shared_ctx,
    )

    # 2. Frozen YAP1 external reference protocol (exact Phase 10 split)
    logger.info("Running YAP1 external_frozen_reference protocol...")
    records.extend(
        run_predictor_benchmark_matrix(
            datasets=[yap1],
            protocols=["external_frozen_reference"],
            models=models,
            seeds=(42,),
            manifest_dir=manifest_dir,
            max_test_eval=1500,
            shared_context=shared_ctx,
        )
    )

    # 3. Cross-family held-out protocol on multi-protein FireProtDB ddG and dTm (kept strictly separate!)
    logger.info("Running FireProtDB multi-protein family_held_out protocol (ddG and dTm separate)...")
    records.extend(
        run_predictor_benchmark_matrix(
            datasets=[fp_ddg_all, fp_dtm_all],
            protocols=["family_held_out"],
            models=models,
            seeds=(42,),
            manifest_dir=manifest_dir,
            max_test_eval=1500,
            shared_context=shared_ctx,
        )
    )

    csv_path = bench_dir / "benchmark_matrix.csv"
    rows = [r.model_dump() for r in records]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            row["target_transform_params"] = json.dumps(row["target_transform_params"])
            writer.writerow(row)

    logger.info(f"Saved {len(records)} standardized predictor benchmark records -> {csv_path}")


if __name__ == "__main__":
    main()
