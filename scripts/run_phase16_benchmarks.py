"""Phase 16 Benchmarks: Calibration Audit (16.8A), Pool Active Learning (16.8B) & Closed-Loop UCAL (16.8C)."""

from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.active_learning.benchmarks import (
    build_dev_fitted_calibrators,
    run_calibration_audit_benchmark,
    run_closed_loop_ucal_matrix,
    run_sequential_pool_active_learning,
    summarize_and_contrast_ucal,
)
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.benchmark.runner import _save_split_manifest
from evanthea.optimization.orchestration import precompute_wt_esm2_logprobs
from evanthea.rl.evolution_env import POMDP_OBS_DIM
from evanthea.rl.policies import DQNStrategyPolicy
from evanthea.rl.rlae_runner import prepare_target_bundle, train_rlae_policy
from evanthea.structure.integration import build_target_structural_profile
from evanthea.structure.registry import DEFAULT_STRUCTURE_REGISTRY_PATH, StructureRegistry

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase16.benchmarks")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    st_reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)

    out_dir = Path("reports/phase16")
    mf_dir = out_dir / "manifests"
    mf_dir.mkdir(parents=True, exist_ok=True)

    target_specs = [
        ("development", ds_reg.load_dataset("GFP_AEQVI_Sarkisyan_2016")),
        ("development", ds_reg.load_dataset("SPG1_STRSG_Olson_2014")),
        ("confirmatory_frozen", ds_reg.load_dataset("YAP1_HUMAN_Araya_2012")),
    ]
    bundles = []
    for role, ds in target_specs:
        logger.info(f"[Phase 16] Preparing target bundle for {ds.dataset_id} [{role}]...")
        _, _, _, smf = ds.get_split("mutation_order", seed=42, max_test_multis=25000)
        _save_split_manifest(smf, mf_dir)
        bundles.append(prepare_target_bundle(ds, role, max_library_size=25000))  # type: ignore[arg-type]

    tem1_ds = ds_reg.load_dataset("BLAT_ECOLX_Firnberg_2014")
    tem1_pos = sorted({m.position_1based for r in tem1_ds.records for m in r.mutations})
    tem1_lp = precompute_wt_esm2_logprobs(tem1_ds.protein.wildtype_sequence, tem1_pos)
    fp_snase = ds_reg.load_dataset("FireProtDB_ddG_v2").subset_by_uniprot("P00644")

    profiles = {
        "GFP_AEQVI_Sarkisyan_2016": build_target_structural_profile("GFP_AEQVI_Sarkisyan_2016", bundles[0].dataset.protein.wildtype_sequence, registry=st_reg, use_openmm_md=True),
        "SPG1_STRSG_Olson_2014": build_target_structural_profile("SPG1_STRSG_Olson_2014", bundles[1].dataset.protein.wildtype_sequence, registry=st_reg, use_openmm_md=True),
        "YAP1_HUMAN_Araya_2012": build_target_structural_profile("YAP1_HUMAN_Araya_2012", bundles[2].dataset.protein.wildtype_sequence, registry=st_reg, use_openmm_md=True),
        "BLAT_ECOLX_Firnberg_2014": build_target_structural_profile("BLAT_ECOLX_Firnberg_2014", tem1_ds.protein.wildtype_sequence, registry=st_reg, use_openmm_md=True),
        "FireProtDB_P00644": build_target_structural_profile("FireProtDB_P00644", fp_snase.protein.wildtype_sequence, registry=st_reg, use_openmm_md=True),
    }

    # 1. Fit calibrators STRICTLY on development targets (GFP + GB1 only!)
    logger.info("[16.8A] Fitting uncertainty calibrators strictly on development GFP + GB1...")
    calibrators = build_dev_fitted_calibrators(
        [(bundles[0].dataset, bundles[0].wt_logprob_table), (bundles[1].dataset, bundles[1].wt_logprob_table)],
        seed=42,
    )
    conformal_cal = calibrators["split_conformal"]

    # 2. Experiment 16.8A: Calibration, Reliability & Structural Uncertainty Audit
    if (out_dir / "calibration_metrics.csv").is_file() and (out_dir / "uncertainty_metrics.csv").is_file():
        logger.info("[16.8A] Reusing existing calibration_metrics.csv & uncertainty_metrics.csv.")
    else:
        audit_tasks = [
            ("GFP_AEQVI", "development", bundles[0].dataset, profiles["GFP_AEQVI_Sarkisyan_2016"], bundles[0].wt_logprob_table),
            ("GB1_SPG1", "development", bundles[1].dataset, profiles["SPG1_STRSG_Olson_2014"], bundles[1].wt_logprob_table),
            ("YAP1_FROZEN", "confirmatory_frozen", bundles[2].dataset, profiles["YAP1_HUMAN_Araya_2012"], bundles[2].wt_logprob_table),
            ("TEM1_BLAT", "independent_dms", tem1_ds, profiles["BLAT_ECOLX_Firnberg_2014"], tem1_lp),
            ("FireProtDB_P00644_ddG", "cross_endpoint_stability", fp_snase, profiles["FireProtDB_P00644"], None),
        ]
        cal_rows, struct_unc_rows = run_calibration_audit_benchmark(audit_tasks, calibrators=calibrators, seed=42)
        _write_csv(out_dir / "calibration_metrics.csv", cal_rows)
        _write_csv(out_dir / "uncertainty_metrics.csv", struct_unc_rows)

    # 3. Experiment 16.8B: Sequential Pool Active Learning (5 paired seeds x 11 strategies)
    if (out_dir / "acquisition_metrics.csv").is_file() and (out_dir / "budget_allocation_metrics.csv").is_file():
        logger.info("[16.8B] Reusing existing acquisition_metrics.csv & budget_allocation_metrics.csv.")
        with open(out_dir / "acquisition_metrics.csv", "r", encoding="utf-8") as f:
            acq_rows = list(csv.DictReader(f))
    else:
        logger.info("[16.8B] Running sequential pool active learning curves (30 -> +180 queries, 11 strategies)...")
        pool_tasks = [
            ("GFP_AEQVI", "development", bundles[0].dataset, profiles["GFP_AEQVI_Sarkisyan_2016"], bundles[0].wt_logprob_table),
            ("GB1_SPG1", "development", bundles[1].dataset, profiles["SPG1_STRSG_Olson_2014"], bundles[1].wt_logprob_table),
            ("YAP1_FROZEN", "confirmatory_frozen", bundles[2].dataset, profiles["YAP1_HUMAN_Araya_2012"], bundles[2].wt_logprob_table),
            ("TEM1_BLAT", "independent_dms", tem1_ds, profiles["BLAT_ECOLX_Firnberg_2014"], tem1_lp),
        ]
        acq_rows = run_sequential_pool_active_learning(
            tasks=pool_tasks,
            calibrator=conformal_cal,
            seeds=(42, 59, 76, 93, 110),
            n_init=30,
            n_rounds=6,
            batch_size=30,
            pool_limit=800,
        )
        _write_csv(out_dir / "acquisition_metrics.csv", acq_rows)

        # Aggregate acquisition learning-curve summary
        acq_groups: Dict[Any, List[Dict[str, Any]]] = {}
        for r in acq_rows:
            acq_groups.setdefault((r["target"], r["role"], r["strategy"]), []).append(r)
        acq_sum = []
        import numpy as np
        for (tgt, role, st), grp in sorted(acq_groups.items()):
            acq_sum.append({
                "target": tgt,
                "role": role,
                "strategy": st,
                "n_seeds": len(grp),
                "auc_spearman_rho": float(np.mean([g["auc_spearman_rho"] for g in grp])),
                "final_spearman_rho": float(np.mean([g["final_spearman_rho"] for g in grp])),
                "rmse_reduction": float(np.mean([g["rmse_reduction"] for g in grp])),
                "final_top20_enrichment": float(np.mean([g["final_top20_enrichment"] for g in grp])),
                "batch_diversity": float(np.mean([g["batch_diversity"] for g in grp])),
                "compute_units": float(np.mean([g["compute_units"] for g in grp])),
                "top_pool_mean_score": float(np.mean([g["top_pool_mean_score"] for g in grp])),
            })
        _write_csv(out_dir / "budget_allocation_metrics.csv", acq_sum)

    # 4. Experiment 16.8C: Closed-Loop Matched-Budget UCAL Matrix + 10 Ablations (20 paired seeds)
    dev_bundles = [b for b in bundles if b.target_role == "development"]
    dqn_pol = DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, hidden_dim=64, batch_size=32, seed=42)
    logger.info("[16.8C] Training DQNStrategyPolicy strictly on dev GFP + GB1 (32 episodes)...")
    train_rlae_policy(
        policy=dqn_pol,
        dev_bundles=dev_bundles,
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        memory_mode="enabled",
        enable_exact_cache=True,
        n_episodes=32,
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
        update_every=4,
        seed=42,
    )
    dqn_pol.eps = 0.0

    seeds_20 = [42 + 17 * i for i in range(20)]
    cl_raw = run_closed_loop_ucal_matrix(
        bundles=bundles,
        profiles=profiles,
        calibrator=conformal_cal,
        rlae_policy_builder=lambda: dqn_pol,
        seeds=seeds_20,
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
    )
    b_sum, b_con = summarize_and_contrast_ucal(cl_raw, reference_condition="C3_ucal_full_system")
    _write_csv(out_dir / "benchmark_matrix.csv", [r for r in b_sum if r["condition_name"].startswith("C")])
    _write_csv(out_dir / "ablation_metrics.csv", [r for r in b_sum if r["condition_name"] in {"C3_ucal_full_system"} or r["condition_name"].startswith("A")])
    _write_csv(out_dir / "statistical_analysis.csv", b_con)

    (mf_dir / "ucal_manifest_summary.json").write_text(
        json.dumps({"total_closed_loop_episodes": len(cl_raw), "total_pool_runs": len(acq_rows), "runtime_sec": time.perf_counter() - t0}, indent=2),
        encoding="utf-8",
    )
    logger.info(f"[Phase 16] All benchmarks completed and saved in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
