"""Phase 17 Benchmarks: AEW Orchestration Reliability, Checkpoint Recovery, Fault Injection & W0–W5 Matrix."""

from __future__ import annotations

import csv
import logging
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from evanthea.active_learning.benchmarks import build_dev_fitted_calibrators
from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.rl.evolution_env import POMDP_OBS_DIM
from evanthea.rl.policies import DQNStrategyPolicy
from evanthea.rl.rlae_runner import train_rlae_policy
from evanthea.structure.integration import build_target_structural_profile
from evanthea.structure.registry import DEFAULT_STRUCTURE_REGISTRY_PATH, StructureRegistry
from evanthea.uncertainty import MultiModelCommitteeUncertainty
from evanthea.workbench import DependencyOverrides, ExperimentOrchestrator
from evanthea.workbench.benchmarks import (
    run_recovery_and_fault_injection_suite,
    run_workbench_matched_budget_matrix,
    summarize_phase17_statistics,
)
from evanthea.workbench.orchestration.dependency_resolver import build_protocol_aware_target_bundle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", stream=sys.stdout)
logger = logging.getLogger("evanthea.phase17.benchmarks")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    t0 = time.perf_counter()
    ds_reg = DatasetRegistry.load(DEFAULT_REGISTRY_PATH)
    st_reg = StructureRegistry.load(DEFAULT_STRUCTURE_REGISTRY_PATH)

    out_dir = Path("reports/phase17")
    out_dir.mkdir(parents=True, exist_ok=True)

    target_defs = [
        ("GFP_AEQVI_Sarkisyan_2016", "development", "mutation_order"),
        ("SPG1_STRSG_Olson_2014", "development", "mutation_order"),
        ("YAP1_HUMAN_Araya_2012", "confirmatory_frozen", "mutation_order"),
        ("BLAT_ECOLX_Firnberg_2014", "external_evaluation", "position_held_out"),
    ]

    bundles_map = {}
    bundles_only = {}
    profiles = {}
    committees = {}

    for tid, role, split_proto in target_defs:
        logger.info(f"[Phase 17] Preparing target bundle & structural profile for {tid} ({role}, {split_proto})...")
        ds = ds_reg.load_dataset(tid)
        b = build_protocol_aware_target_bundle(
            ds, split_protocol=split_proto, target_role=role, max_library_size=25000, use_gpu_plm=True
        )
        bundles_map[tid] = (b, role, split_proto)
        bundles_only[tid] = b
        profiles[tid] = build_target_structural_profile(
            tid, ds.protein.wildtype_sequence, registry=st_reg, use_openmm_md=True
        )
        comm = MultiModelCommitteeUncertainty(
            ds.protein.wildtype_sequence, wt_logprob_table=b.wt_logprob_table, seed=42
        ).fit_variants(b.train_singles)
        if b.cand_lib:
            comm.precompute_batch([(lmuts, lseq) for lseq, lmuts in b.cand_lib])
        committees[tid] = comm

    # 1. Fit conformal calibrator & DQN policy STRICTLY on development targets (GFP + GB1 only!)
    logger.info("[Phase 17] Fitting split-conformal calibrator strictly on development GFP + GB1...")
    b_gfp = bundles_only["GFP_AEQVI_Sarkisyan_2016"]
    b_gb1 = bundles_only["SPG1_STRSG_Olson_2014"]
    cals = build_dev_fitted_calibrators(
        [(b_gfp.dataset, b_gfp.wt_logprob_table), (b_gb1.dataset, b_gb1.wt_logprob_table)],
        seed=42,
    )
    conformal_cal = cals["split_conformal"]

    logger.info("[Phase 17] Training RLAE DQNStrategyPolicy strictly on development GFP + GB1 (32 episodes)...")
    dqn_pol = DQNStrategyPolicy(obs_dim=POMDP_OBS_DIM, hidden_dim=64, batch_size=32, seed=42)
    train_rlae_policy(
        policy=dqn_pol,
        dev_bundles=[b_gfp, b_gb1],
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        memory_mode="enabled",
        enable_exact_cache=True,
        n_episodes=32,
        budget_evaluations=180,
        population_size=20,
        max_generations=9,
        seed=42,
    )

    # 2. Execute Default YAML Reference Config End-to-End Clean Reproduction Check
    logger.info("[Phase 17] Executing configs/workbench/default_experiment.yaml end-to-end reference run...")
    ref_orch = ExperimentOrchestrator.from_file(
        "configs/workbench/default_experiment.yaml",
        overrides=DependencyOverrides(
            bundle=b_gfp,
            structural_profile=profiles["GFP_AEQVI_Sarkisyan_2016"],
            committee=committees["GFP_AEQVI_Sarkisyan_2016"],
            calibrator=conformal_cal,
            pretrained_policy=dqn_pol,
            adaptive_coordination=True,
        ),
    )
    ref_res = ref_orch.run(posthoc_verify=True)
    logger.info(
        f"[Phase 17] Default YAML run finished: state={ref_res.final_state.value}, "
        f"evals={ref_res.unique_evaluations}, hv_4d={ref_res.hypervolume_4d_core:.4f}"
    )

    # 3. Recovery Parity (18 paired runs) & Fault-Injection Suite (FI-01..FI-11)
    logger.info("[Phase 17] Running 18 paired checkpoint-recovery runs + FI-01..FI-11 fault-injection suite...")
    with tempfile.TemporaryDirectory(prefix="evanthea_p17_recovery_", ignore_cleanup_errors=True) as rec_tmp:
        rec_rows, exec_rows = run_recovery_and_fault_injection_suite(
            bundles=bundles_only,
            profiles=profiles,
            committees=committees,
            calibrator=conformal_cal,
            policy_factory=lambda: dqn_pol,
            work_root=Path(rec_tmp),
            recovery_seeds=(42, 59, 76),
        )
    exec_rows.insert(
        0,
        {
            "scenario_id": "REF-DEFAULT-YAML",
            "category": "end_to_end_default_yaml",
            "final_state": ref_res.final_state.value,
            "duplicate_evaluations": ref_res.duplicate_submissions_prevented,
            "invariant_passed": (ref_res.final_state.value == "COMPLETED" and ref_res.unique_evaluations == 180),
            "detail": f"hv_4d={ref_res.hypervolume_4d_core:.4f},dossiers={len(ref_res.dossiers)}",
        },
    )
    _write_csv(out_dir / "recovery_metrics.csv", rec_rows)
    _write_csv(out_dir / "execution_metrics.csv", exec_rows)

    # 4. Matched-Budget W0–W5 Matrix across 4 targets x 2 tracks x 20 paired seeds (960 episodes)
    logger.info("[Phase 17] Running W0–W5 matched-budget integration benchmark (960 episodes, N_eval=180)...")
    seeds_20 = tuple(42 + 17 * i for i in range(20))
    bench_rows, resource_rows = run_workbench_matched_budget_matrix(
        bundles=bundles_map,  # type: ignore[arg-type]
        profiles=profiles,
        committees=committees,
        calibrator=conformal_cal,
        policy_factory=lambda: dqn_pol,
        seeds=seeds_20,
        tracks=("blind_library_screening", "unconstrained_de_novo"),
        budget_evaluations=180,
    )
    summary_rows, stat_rows = summarize_phase17_statistics(bench_rows)
    _write_csv(out_dir / "benchmark_matrix.csv", summary_rows)
    _write_csv(out_dir / "resource_metrics.csv", resource_rows)
    _write_csv(out_dir / "statistical_analysis.csv", stat_rows)

    logger.info(f"[Phase 17] Complete benchmark pipeline finished in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
