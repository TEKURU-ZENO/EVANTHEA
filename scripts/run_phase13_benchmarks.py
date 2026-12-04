"""Phase 13.7 Multi-Objective Algorithm Benchmark Runner (8 algorithms, 20 seeds, N_eval=180)."""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import _save_split_manifest
from evanthea.optimization.orchestration import (
    MOSeedMetricRecord,
    precompute_wt_esm2_logprobs,
    run_phase13_benchmark_suite,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase13.benchmarks")


ALGO_CONDITIONS: List[Tuple[str, Dict[str, Any]]] = [
    ("evanthea_moei_sem", dict(algorithm_mode="evanthea_moei_sem", enable_exact_cache=True, enable_sem=True, adaptive_selection=True, preserve_diversity=True)),
    ("nsga2", dict(algorithm_mode="nsga2", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=True)),
    ("nsga3", dict(algorithm_mode="nsga3", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=True)),
    ("spea2", dict(algorithm_mode="spea2", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=True)),
    ("moead", dict(algorithm_mode="moead", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=True)),
    ("weighted_sum", dict(algorithm_mode="weighted_sum", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=False)),
    ("ga", dict(algorithm_mode="ga", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=False)),
    ("greedy", dict(algorithm_mode="greedy", enable_exact_cache=True, enable_sem=False, adaptive_selection=False, preserve_diversity=False)),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=str, default=None, help="Optional single dataset_id to re-run and merge into CSV.")
    args = parser.parse_args()

    reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    out_dir = Path("reports/phase13")
    mf_dir = out_dir / "manifests"
    search_dir = out_dir / "search"
    mf_dir.mkdir(parents=True, exist_ok=True)
    search_dir.mkdir(parents=True, exist_ok=True)

    target_specs = [
        ("development", "GFP_AEQVI_Sarkisyan_2016"),
        ("development", "SPG1_STRSG_Olson_2014"),
        ("confirmatory_frozen", "YAP1_HUMAN_Araya_2012"),
    ]
    if args.target:
        target_specs = [(r, tid) for r, tid in target_specs if tid == args.target]
        if not target_specs:
            raise ValueError(f"Unknown --target '{args.target}'")

    targets = [(role, reg.load_dataset(tid)) for role, tid in target_specs]
    seeds = tuple(42 + 17 * i for i in range(20))

    all_records: List[MOSeedMetricRecord] = []
    for role, ds in targets:
        logger.info(f"[Phase 13 Benchmarks] Preparing WT ESM-2 marginals & running 8 algorithms x 20 seeds on {ds.dataset_id} [{role}]...")
        _, _, _, split_mf = ds.get_split("mutation_order", seed=42, max_test_multis=25000)
        _save_split_manifest(split_mf, mf_dir)

        singles_all = [v for v in ds.records if v.num_mutations <= 1 and v.raw_score is not None]
        allowed_pos = sorted({m.position_1based for v in singles_all for m in v.mutations})
        wt_lps = precompute_wt_esm2_logprobs(ds.protein.wildtype_sequence, allowed_pos)

        recs = run_phase13_benchmark_suite(
            dataset=ds,
            target_role=role,  # type: ignore[arg-type]
            conditions=ALGO_CONDITIONS,
            experiment_family="algorithm_benchmark",
            tracks=("blind_library_screening", "unconstrained_de_novo"),
            seeds=seeds,
            budget_evaluations=180,
            population_size=20,
            max_generations=9,
            max_library_size=25000,
            wt_logprob_table=wt_lps,
        )
        all_records.extend(recs)

    csv_p = search_dir / "benchmark_seed_metrics.csv"
    new_rows = [r.model_dump() for r in all_records]
    if args.target and csv_p.exists():
        with open(csv_p, newline="", encoding="utf-8") as f:
            existing = [row for row in csv.DictReader(f) if row.get("dataset_id") != args.target]
        rows = existing + new_rows
    else:
        rows = new_rows
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    logger.info(f"Saved {len(rows)} Phase 13 multi-objective benchmark records -> {csv_p}")


if __name__ == "__main__":
    main()
