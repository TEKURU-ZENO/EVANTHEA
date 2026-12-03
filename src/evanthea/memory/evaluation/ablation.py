"""Phase 12.7 Controlled Semantic Memory Ablation Engine (M0-M9) under matched budgets."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.data.schemas import Mutation
from evanthea.memory.evaluation.memory_metrics import AblationSeedMetric
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.semantic.memory_orchestrator import SemanticMemoryOrchestrator
from evanthea.memory.semantic.ontology import ABLATION_PRESETS
from evanthea.memory.semantic.population_memory import (
    compute_mean_hamming_diversity,
    compute_mutated_position_entropy,
)
from evanthea.memory.semantic.schemas import SemanticMemoryConfig
from evanthea.orchestrator import EvolutionOrchestrator, OrchestratorConfig
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate, PLMClosedLoopSurrogate, TabularBootstrapSurrogate
from evanthea.verification import ExactMatchExperimentalEvaluator

logger = logging.getLogger(__name__)

DEFAULT_ABLATION_GROUPS: Tuple[str, ...] = tuple(ABLATION_PRESETS.keys())


def run_controlled_memory_ablation(
    dataset: BenchmarkDataset,
    target_role: Literal["development", "confirmatory_frozen"],
    groups: Sequence[str] = DEFAULT_ABLATION_GROUPS,
    seeds: Sequence[int] = tuple(42 + 17 * i for i in range(20)),
    experiment_types: Sequence[Literal["blind_library_screening", "unconstrained_de_novo"]] = (
        "blind_library_screening",
        "unconstrained_de_novo",
    ),
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
    max_library_size: int = 25000,
    use_plm_surrogate: bool = False,
    run_archives_dir: Optional[Path] = None,
) -> List[AblationSeedMetric]:
    """Executes matched-budget M0-M9 ablation runs strictly preserving target isolation & budgets."""
    if "mutation_order" not in dataset.entry.supported_split_protocols:
        raise ValueError(
            f"Dataset '{dataset.dataset_id}' does not support order<=1 -> order>=2 search split."
        )

    # Strict training/validation partition (WT + singles only). Held-out multi-mutants are NEVER seen by SEM.
    train_s, val_s, test_multis, split_mf = dataset.get_split(
        protocol="mutation_order",
        seed=42,
        max_test_multis=max_library_size,
    )
    singles_all = [v for v in dataset.records if v.num_mutations <= 1 and v.raw_score is not None]
    allowed_pos = sorted({m.position_1based for v in singles_all for m in v.mutations})
    best_single = float(max(float(v.raw_score) for v in singles_all))
    multi_scores = np.array([float(v.raw_score) for v in test_multis if v.raw_score is not None], dtype=np.float64)
    q95_thresh = float(np.quantile(multi_scores, 0.95))

    if dataset.multi_tuples:
        exact_eval = ExactMatchExperimentalEvaluator(dataset_id=dataset.dataset_id, fast_tuples=dataset.multi_tuples)
    else:
        exact_eval = ExactMatchExperimentalEvaluator(dataset_id=dataset.dataset_id, experimental_records=test_multis)

    candidate_lib: List[Tuple[str, List[Mutation]]] = [
        (v.mutated_sequence, list(v.mutations)) for v in test_multis
    ]

    if use_plm_surrogate:
        surr: LandscapeSurrogate = PLMClosedLoopSurrogate(
            wildtype_sequence=dataset.protein.wildtype_sequence,
            checkpoint="facebook/esm2_t30_150M_UR50D",
            plm_weight=0.55,
            e2e_max_epochs=10,
            seed=42,
        ).fit_variants(train_s, val_variants=val_s)
        surr_label = "PLMClosedLoopSurrogate"
    else:
        surr = TabularBootstrapSurrogate(dataset.protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(
            train_s, val_variants=val_s
        )
        surr_label = "TabularBootstrapSurrogate"

    assay_prop = dataset.entry.score_semantics.property_name
    seed_metrics: List[AblationSeedMetric] = []

    for exp_type in experiment_types:
        lib = candidate_lib if exp_type == "blind_library_screening" else None
        for grp in groups:
            frozen_runs: List[Dict[str, Any]] = []
            eval_runs: List[Dict[str, Any]] = []

            for seed in seeds:
                base_mem = EvolutionaryMemory()
                sem_cfg = SemanticMemoryConfig.from_ablation_group(
                    grp,
                    target_id=dataset.dataset_id,
                    assay_property=assay_prop,
                    seed=seed,
                )
                sem_orch = SemanticMemoryOrchestrator(config=sem_cfg, sequence_memory=base_mem)

                # Only pre-seed semantic memory from training singles/WT when mutation or interaction is enabled
                if grp not in {"M0_no_memory", "M1_exact_cache_only"}:
                    sem_orch.seed_from_training_variants(
                        train_variants=train_s,
                        wt_baseline=surr.wt_baseline,
                        scale_std=surr.score_std,
                        data_split_role="train",
                    )

                cfg = OrchestratorConfig(
                    protein_id=dataset.dataset_id,
                    algorithm="adaptive_closed_loop",
                    population_size=population_size,
                    max_generations=max_generations,
                    max_evaluations=budget_evaluations,
                    max_mutations_per_variant=2,
                    top_k_structural_validation=10,
                    strict_structural_hardening=False,
                    enable_memory=(grp != "M0_no_memory"),
                    seed=seed,
                )
                orch = EvolutionOrchestrator(
                    protein=dataset.protein,
                    surrogate=surr,
                    config=cfg,
                    structural_validator=None,
                    memory=base_mem,
                    candidate_library=lib,
                    allowed_positions_1based=allowed_pos,
                    semantic_memory=sem_orch,
                )
                frozen_rep = orch.run()
                eval_rep = exact_eval.evaluate_frozen_report(frozen_rep)
                frozen_runs.append(frozen_rep.to_dict())
                eval_runs.append(eval_rep.to_dict())

                m_scores = [
                    float(c.experimental_measured_fitness)
                    for c in eval_rep.validated_candidate_archive
                    if c.experimental_measurement_status == "MEASURED"
                    and c.experimental_measured_fitness is not None
                ]
                cov = float(len(m_scores) / max(len(eval_rep.validated_candidate_archive), 1))
                top1 = float(max(m_scores)) if m_scores else None
                arch_mean = float(np.mean(m_scores)) if m_scores else None
                uniq_evals = max(int(eval_rep.total_unique_evaluations), 1)
                tot_props = max(int(eval_rep.total_proposals), uniq_evals)
                cache_hits = int(eval_rep.memory_evaluations_saved)

                final_inds = orch.current_population.individuals if orch.current_population else []
                ham_div = compute_mean_hamming_diversity([ind.sequence for ind in final_inds]) if final_inds else 0.0
                pos_ent = compute_mutated_position_entropy(final_inds) if final_inds else 0.0
                sem_tel = eval_rep.semantic_telemetry or {}

                seed_metrics.append(
                    AblationSeedMetric(
                        dataset_id=dataset.dataset_id,
                        target_role=target_role,
                        experiment_type=exp_type,
                        surrogate_name=surr_label,
                        ablation_group=grp,
                        seed=seed,
                        budget_evaluations=budget_evaluations,
                        unique_evaluations=eval_rep.total_unique_evaluations,
                        total_proposals=tot_props,
                        cache_hits=cache_hits,
                        cache_hit_rate=float(cache_hits / tot_props),
                        measured_coverage=cov,
                        measured_top1=top1,
                        measured_archive_mean=arch_mean,
                        quality_per_unique_eval=(float(arch_mean / uniq_evals) if arch_mean is not None else None),
                        top5pct_hit_rate=float(np.mean([1.0 if s >= q95_thresh else 0.0 for s in m_scores])) if m_scores else 0.0,
                        beats_best_single_rate=float(np.mean([1.0 if s > best_single else 0.0 for s in m_scores])) if m_scores else 0.0,
                        hypervolume=float(eval_rep.final_hypervolume),
                        hamming_diversity=float(ham_div),
                        position_entropy=float(pos_ent),
                        landscape_regions_explored=int(sem_tel.get("landscape_regions", 0)),
                        unique_candidate_rate=float(len(orch.all_discovered_individuals) / tot_props),
                        retrieval_evidence_rate=float(sem_tel.get("retrieval_evidence_rate", 0.0)),
                        mean_retrieval_latency_ms=float(sem_tel.get("mean_retrieval_latency_ms", 0.0)),
                        retrieval_time_sec=float(eval_rep.retrieval_time_sec),
                        model_eval_time_sec=float(eval_rep.model_eval_time_sec),
                        total_runtime_sec=float(eval_rep.total_runtime_sec),
                    )
                )

            if run_archives_dir is not None:
                run_archives_dir.mkdir(parents=True, exist_ok=True)
                tag = f"{dataset.dataset_id}__{exp_type}__{surr_label}__{grp}"
                (run_archives_dir / f"{tag}_frozen.json").write_text(json.dumps(frozen_runs, indent=2), encoding="utf-8")
                (run_archives_dir / f"{tag}_evaluated.json").write_text(json.dumps(eval_runs, indent=2), encoding="utf-8")

    return seed_metrics
