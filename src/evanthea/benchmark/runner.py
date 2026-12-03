"""Phase 11.5 & 11.6 Standardized Multi-Target Predictor and Search Benchmark Runner."""

from __future__ import annotations

import csv
import json
import logging
import math
from pathlib import Path
import time
import tracemalloc
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.stats import ttest_rel, wilcoxon

from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.benchmark.evaluation import compute_benchmark_metrics
from evanthea.benchmark.model_registry import BaseBenchmarkModel, get_default_model_registry
from evanthea.benchmark.protocols import UnsupportedProtocolError
from evanthea.benchmark.schemas import (
    BenchmarkMetricRecord,
    BenchmarkSplitManifest,
    SearchBenchmarkRecord,
    SplitProtocolName,
)
from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.orchestrator import EvolutionOrchestrator, OrchestratorConfig
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate, PLMClosedLoopSurrogate, TabularBootstrapSurrogate
from evanthea.verification import ExactMatchExperimentalEvaluator, apply_holm_bonferroni

logger = logging.getLogger(__name__)


def _save_split_manifest(manifest: BenchmarkSplitManifest, manifest_dir: Optional[Path]) -> None:
    if manifest_dir is None:
        return
    manifest_dir.mkdir(parents=True, exist_ok=True)
    safe_id = manifest.dataset_id.replace("/", "_")
    fname = f"{safe_id}__{manifest.protocol}__seed{manifest.seed}.json"

    # Full assignment list goes to ignored external/regenerable split_assignments/ directory
    full_dir = manifest_dir.parent / "split_assignments"
    full_dir.mkdir(parents=True, exist_ok=True)
    (full_dir / fname).write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    # Compact Git-tracked manifest retains sizes, SHA-256 verification hashes, leakage checks & regeneration command
    compact = manifest.model_copy(
        update={
            "n_train": len(manifest.train_variant_ids) or manifest.n_train,
            "n_val": len(manifest.validation_variant_ids) or manifest.n_val,
            "n_test": len(manifest.test_variant_ids) or manifest.n_test,
            "compact_mode": True,
            "regeneration_command": (
                f"python -c \"from evanthea.benchmark.registry import DatasetRegistry; "
                f"ds = DatasetRegistry.load().load_dataset('{manifest.dataset_id}'); "
                f"ds.get_split('{manifest.protocol}', seed={manifest.seed})\""
            ),
            "train_variant_ids": [],
            "validation_variant_ids": [],
            "test_variant_ids": [],
        }
    )
    (manifest_dir / fname).write_text(compact.model_dump_json(indent=2), encoding="utf-8")


def run_predictor_benchmark_matrix(
    datasets: Sequence[BenchmarkDataset],
    protocols: Sequence[SplitProtocolName],
    models: Optional[Dict[str, BaseBenchmarkModel]] = None,
    seeds: Sequence[int] = (42,),
    manifest_dir: Optional[Path] = None,
    max_test_eval: Optional[int] = 1500,
    shared_context: Optional[Dict[str, Any]] = None,
) -> List[BenchmarkMetricRecord]:
    """Executes every (dataset, protocol, seed, model) combination, emitting explicit UNSUPPORTED statuses."""
    model_suite = models if models is not None else get_default_model_registry()
    ctx = shared_context if shared_context is not None else {}
    records: List[BenchmarkMetricRecord] = []

    for ds in datasets:
        assay_prop = ds.entry.score_semantics.property_name
        direction = ds.entry.score_semantics.direction

        for proto in protocols:
            for seed in seeds:
                try:
                    train_vars, val_vars, test_vars, split_manifest = ds.get_split(
                        protocol=proto,
                        seed=seed,
                        max_test_multis=max_test_eval,
                    )
                    _save_split_manifest(split_manifest, manifest_dir)
                except UnsupportedProtocolError as exc:
                    for m_name, m_obj in model_suite.items():
                        records.append(
                            BenchmarkMetricRecord(
                                dataset_id=ds.dataset_id,
                                assay_property=assay_prop,
                                protocol=proto,
                                seed=seed,
                                model_name=m_name,
                                model_category=m_obj.declaration.category,
                                status="UNSUPPORTED",
                                unsupported_reason=str(exc),
                                coverage=0.0,
                            )
                        )
                    continue

                if max_test_eval is not None and len(test_vars) > max_test_eval:
                    rng_sub = np.random.default_rng(seed)
                    idx_sub = sorted(rng_sub.choice(len(test_vars), size=max_test_eval, replace=False).tolist())
                    test_eval = [test_vars[i] for i in idx_sub]
                else:
                    test_eval = list(test_vars)

                y_true = np.array([float(v.raw_score) for v in test_eval], dtype=np.float64)

                for m_name, m_obj in model_suite.items():
                    ok, reason = m_obj.check_compatibility(ds, proto, train_vars, test_eval)
                    if not ok:
                        records.append(
                            BenchmarkMetricRecord(
                                dataset_id=ds.dataset_id,
                                assay_property=assay_prop,
                                protocol=proto,
                                seed=seed,
                                model_name=m_name,
                                model_category=m_obj.declaration.category,
                                status="UNSUPPORTED",
                                unsupported_reason=reason,
                                n_train=len(train_vars),
                                n_val=len(val_vars),
                                n_test_total=len(test_eval),
                                coverage=0.0,
                            )
                        )
                        continue

                    tracemalloc.start()
                    t0 = time.perf_counter()
                    try:
                        out = m_obj.fit_and_predict(
                            dataset=ds,
                            train_vars=train_vars,
                            val_vars=val_vars,
                            test_vars=test_eval,
                            seed=seed,
                            context=ctx,
                        )
                        dt = time.perf_counter() - t0
                        _, peak_bytes = tracemalloc.get_traced_memory()
                        tracemalloc.stop()

                        rec = compute_benchmark_metrics(
                            dataset_id=ds.dataset_id,
                            assay_property=assay_prop,
                            protocol=proto,
                            seed=seed,
                            model_name=m_name,
                            model_category=m_obj.declaration.category,
                            direction=direction,
                            y_true=y_true,
                            y_pred=out["y_pred"],
                            n_train=len(train_vars),
                            n_val=len(val_vars),
                            runtime_sec=dt,
                            y_std=out.get("y_std"),
                            val_std=out.get("val_std"),
                            peak_memory_mb=float(peak_bytes / (1024.0 * 1024.0)),
                            forward_passes=out.get("forward_passes"),
                            unique_sequences_evaluated=int(out.get("unique_sequences", len(test_eval))),
                            target_transform_mode=str(out.get("target_transform_mode", "identity")),
                            target_transform_params=dict(out.get("target_transform_params", {})),
                        )
                        records.append(rec)
                    except Exception as exc:
                        tracemalloc.stop()
                        logger.warning(f"Model '{m_name}' failed on {ds.dataset_id} ({proto}): {exc}")
                        records.append(
                            BenchmarkMetricRecord(
                                dataset_id=ds.dataset_id,
                                assay_property=assay_prop,
                                protocol=proto,
                                seed=seed,
                                model_name=m_name,
                                model_category=m_obj.declaration.category,
                                status="FAILED",
                                unsupported_reason=str(exc),
                                n_train=len(train_vars),
                                n_val=len(val_vars),
                                n_test_total=len(test_eval),
                                coverage=0.0,
                                runtime_sec=float(time.perf_counter() - t0),
                            )
                        )
    return records


def run_search_benchmark_matrix(
    datasets: Sequence[BenchmarkDataset],
    seeds: Sequence[int] = (42, 59, 76, 93, 110),
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
    max_library_size: int = 25000,
    run_archives_dir: Optional[Path] = None,
    include_plm_surrogate: bool = False,
) -> List[SearchBenchmarkRecord]:
    """Runs matched-budget multi-target search with blind_library_screening and unconstrained_de_novo strictly separated."""
    algo_specs = [
        ("random", "random", True),
        ("greedy", "greedy", True),
        ("ga", "ga", True),
        ("nsga2_memory_free", "nsga2", False),
        ("memory_nsga2", "memory_nsga2", True),
        ("ppo", "ppo", True),
        ("adaptive_closed_loop_memory_free", "adaptive_closed_loop", False),
        ("adaptive_closed_loop", "adaptive_closed_loop", True),
    ]
    results: List[SearchBenchmarkRecord] = []

    for ds in datasets:
        # Multi-mutant combinatorial search requires order>=2 held-out evaluation support
        if "mutation_order" not in ds.entry.supported_split_protocols:
            for exp_type in ("blind_library_screening", "unconstrained_de_novo"):
                for lbl, _, enable_mem in algo_specs:
                    results.append(
                        SearchBenchmarkRecord(
                            dataset_id=ds.dataset_id,
                            experiment_type=exp_type,  # type: ignore[arg-type]
                            surrogate_name="TabularBootstrapSurrogate",
                            algorithm=lbl,
                            enable_memory=enable_mem,
                            status="UNSUPPORTED",
                            unsupported_reason=(
                                f"Dataset '{ds.dataset_id}' does not support multi-mutant combinatorial search."
                            ),
                            n_seeds=len(seeds),
                            budget_evaluations=budget_evaluations,
                        )
                    )
            continue

        train_s, val_s, test_multis, _ = ds.get_split(
            protocol="mutation_order",
            seed=42,
            max_test_multis=max_library_size,
        )
        singles_all = [v for v in ds.records if v.num_mutations <= 1 and v.raw_score is not None]
        allowed_pos = sorted({m.position_1based for v in singles_all for m in v.mutations})
        best_single = float(max(float(v.raw_score) for v in singles_all))
        multi_scores = np.array([float(v.raw_score) for v in test_multis if v.raw_score is not None], dtype=np.float64)
        q95_thresh = float(np.quantile(multi_scores, 0.95))

        # Full withheld multi-mutant evaluator (using multi_tuples if available for 100% coverage)
        if ds.multi_tuples:
            exact_eval = ExactMatchExperimentalEvaluator(dataset_id=ds.dataset_id, fast_tuples=ds.multi_tuples)
        else:
            exact_eval = ExactMatchExperimentalEvaluator(dataset_id=ds.dataset_id, experimental_records=test_multis)

        candidate_lib: List[Tuple[str, List[Mutation]]] = [
            (v.mutated_sequence, list(v.mutations)) for v in test_multis
        ]

        surrogates: List[Tuple[str, LandscapeSurrogate]] = [
            (
                "TabularBootstrapSurrogate",
                TabularBootstrapSurrogate(ds.protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(
                    train_s, val_variants=val_s
                ),
            )
        ]
        if include_plm_surrogate:
            surrogates.append(
                (
                    "PLMClosedLoopSurrogate",
                    PLMClosedLoopSurrogate(
                        wildtype_sequence=ds.protein.wildtype_sequence,
                        checkpoint="facebook/esm2_t30_150M_UR50D",
                        plm_weight=0.55,
                        e2e_max_epochs=10,
                        e2e_lora_r=8,
                        e2e_lora_layers=4,
                        e2e_batch_size=32,
                        e2e_max_seq_len=256,
                        mc_dropout_passes=4,
                        seed=42,
                    ).fit_variants(train_s, val_variants=val_s),
                )
            )

        for surr_label, surr in surrogates:
            # Run blind_library_screening for all surrogates; unconstrained_de_novo for Tabular (and PLM if enabled)
            exp_modes: List[Tuple[str, Optional[List[Tuple[str, List[Mutation]]]]]] = [
                ("blind_library_screening", candidate_lib),
            ]
            if surr_label == "TabularBootstrapSurrogate":
                exp_modes.append(("unconstrained_de_novo", None))

            for exp_type, lib in exp_modes:
                per_algo_runs: Dict[str, List[Dict[str, Any]]] = {lbl: [] for lbl, _, _ in algo_specs}

                for lbl, algo_mode, enable_mem in algo_specs:
                    frozen_list: List[Dict[str, Any]] = []
                    eval_list: List[Dict[str, Any]] = []
                    for seed in seeds:
                        cfg = OrchestratorConfig(
                            protein_id=ds.dataset_id,
                            algorithm=algo_mode,  # type: ignore[arg-type]
                            population_size=population_size,
                            max_generations=max_generations,
                            max_evaluations=budget_evaluations,
                            max_mutations_per_variant=2,
                            top_k_structural_validation=10,
                            strict_structural_hardening=False,
                            enable_memory=enable_mem,
                            seed=seed,
                        )
                        orch = EvolutionOrchestrator(
                            protein=ds.protein,
                            surrogate=surr,
                            config=cfg,
                            structural_validator=None,
                            candidate_library=lib,
                            allowed_positions_1based=allowed_pos,
                        )
                        frozen_rep = orch.run()
                        eval_rep = exact_eval.evaluate_frozen_report(frozen_rep)
                        frozen_list.append(frozen_rep.to_dict())
                        eval_list.append(eval_rep.to_dict())

                        m_scores = [
                            float(c.experimental_measured_fitness)
                            for c in eval_rep.validated_candidate_archive
                            if c.experimental_measurement_status == "MEASURED"
                            and c.experimental_measured_fitness is not None
                        ]
                        cov = float(len(m_scores) / max(len(eval_rep.validated_candidate_archive), 1))
                        per_algo_runs[lbl].append(
                            {
                                "coverage": cov,
                                "top1": float(max(m_scores)) if m_scores else None,
                                "arch_mean": float(np.mean(m_scores)) if m_scores else None,
                                "top5_hit": float(np.mean([1.0 if s >= q95_thresh else 0.0 for s in m_scores])) if m_scores else 0.0,
                                "beat_single": float(np.mean([1.0 if s > best_single else 0.0 for s in m_scores])) if m_scores else 0.0,
                                "hv": float(eval_rep.final_hypervolume),
                                "uniq_ratio": float(eval_rep.total_unique_evaluations / max(budget_evaluations, 1)),
                            }
                        )

                    if run_archives_dir is not None:
                        run_archives_dir.mkdir(parents=True, exist_ok=True)
                        tag = f"{ds.dataset_id}__{exp_type}__{surr_label}__{lbl}"
                        (run_archives_dir / f"{tag}_frozen.json").write_text(json.dumps(frozen_list, indent=2), encoding="utf-8")
                        (run_archives_dir / f"{tag}_evaluated.json").write_text(json.dumps(eval_list, indent=2), encoding="utf-8")

                # Paired statistics vs adaptive_closed_loop reference
                ref_runs = per_algo_runs["adaptive_closed_loop"]
                other_lbls = [lbl for lbl, _, _ in algo_specs if lbl != "adaptive_closed_loop"]
                raw_p: Dict[str, Optional[float]] = {}
                wil_p: Dict[str, Optional[float]] = {}
                dz_m: Dict[str, Optional[float]] = {}
                p_keys: List[str] = []
                p_vals: List[float] = []

                for lbl in other_lbls:
                    paired = [
                        (r0["arch_mean"], r1["arch_mean"])
                        for r0, r1 in zip(ref_runs, per_algo_runs[lbl])
                        if r0["arch_mean"] is not None and r1["arch_mean"] is not None
                    ]
                    if len(paired) >= 3:
                        a = np.array([x[0] for x in paired], dtype=np.float64)
                        b = np.array([x[1] for x in paired], dtype=np.float64)
                        diff = a - b
                        sd = float(np.std(diff, ddof=1))
                        dz = float(np.mean(diff) / sd) if sd > 1e-12 else 0.0
                        _, pt = ttest_rel(a, b)
                        pf = float(pt) if not math.isnan(float(pt)) else 1.0
                        try:
                            _, pw = wilcoxon(a, b) if np.any(diff != 0) else (0.0, 1.0)
                            pw_f = float(pw)
                        except ValueError:
                            pw_f = 1.0
                        raw_p[lbl] = pf
                        wil_p[lbl] = pw_f
                        dz_m[lbl] = dz
                        p_keys.append(lbl)
                        p_vals.append(pf)
                    else:
                        raw_p[lbl] = None
                        wil_p[lbl] = None
                        dz_m[lbl] = None

                holm_list = apply_holm_bonferroni(p_vals) if p_vals else []
                holm_map = dict(zip(p_keys, holm_list))

                for lbl, _, enable_mem in algo_specs:
                    runs = per_algo_runs[lbl]
                    cov = float(np.mean([r["coverage"] for r in runs]))
                    t1s = [r["top1"] for r in runs if r["top1"] is not None]
                    ams = [r["arch_mean"] for r in runs if r["arch_mean"] is not None]

                    def _mc(arr: List[float]) -> Tuple[Optional[float], Optional[float]]:
                        if not arr:
                            return None, None
                        a = np.array(arr, dtype=np.float64)
                        return float(np.mean(a)), (float(1.96 * np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0)

                    t1_m, t1_ci = _mc(t1s)
                    ar_m, ar_ci = _mc(ams)
                    scope = "unconditional_100pct_measured" if cov >= 0.999 else f"conditional_partial_coverage ({cov*100:.1f}%)"
                    results.append(
                        SearchBenchmarkRecord(
                            dataset_id=ds.dataset_id,
                            experiment_type=exp_type,  # type: ignore[arg-type]
                            surrogate_name=surr_label,
                            algorithm=lbl,
                            enable_memory=enable_mem,
                            status="COMPLETED",
                            n_seeds=len(seeds),
                            budget_evaluations=budget_evaluations,
                            measured_coverage=cov,
                            measured_top1_mean=t1_m,
                            measured_top1_ci95=t1_ci,
                            measured_archive_mean=ar_m,
                            measured_archive_ci95=ar_ci,
                            top5pct_hit_rate=float(np.mean([r["top5_hit"] for r in runs])),
                            beats_best_single_rate=float(np.mean([r["beat_single"] for r in runs])),
                            hypervolume_mean=float(np.mean([r["hv"] for r in runs])),
                            unique_candidates_per_budget=float(np.mean([r["uniq_ratio"] for r in runs])),
                            paired_p_raw=1.0 if lbl == "adaptive_closed_loop" else raw_p.get(lbl),
                            paired_p_holm=1.0 if lbl == "adaptive_closed_loop" else holm_map.get(lbl),
                            wilcoxon_p=1.0 if lbl == "adaptive_closed_loop" else wil_p.get(lbl),
                            paired_cohens_dz=0.0 if lbl == "adaptive_closed_loop" else dz_m.get(lbl),
                            comparison_scope=scope,
                        )
                    )
    return results
