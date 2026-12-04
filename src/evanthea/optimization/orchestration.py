"""Phase 13.7 & 13.8 Unified Multi-Objective Orchestration, Matched-Budget Runner & Statistics."""

from __future__ import annotations

import logging
import math
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np
from pydantic import BaseModel, Field
from scipy.stats import ttest_rel, wilcoxon

from evanthea.benchmark.dataset import BenchmarkDataset
from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.crossover import SinglePointCrossover
from evanthea.evolution.individual import Individual
from evanthea.evolution.pareto import calculate_crowding_distance
from evanthea.evolution.population import Population
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.policies.multi_objective_policy import MultiObjectiveTradeoffPolicy
from evanthea.memory.semantic.memory_orchestrator import SemanticMemoryOrchestrator
from evanthea.memory.semantic.population_memory import compute_mutated_position_entropy
from evanthea.memory.semantic.schemas import SemanticMemoryConfig
from evanthea.mutation.constraints import MaxMutationCountConstraint
from evanthea.mutation.point_mutations import UniformRandomMutationGenerator
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.algorithms.moead import MOEADOptimizer, WeightedSumBaseline
from evanthea.optimization.algorithms.nsga2 import FeasibilityNSGA2
from evanthea.optimization.algorithms.nsga3 import NSGA3Optimizer
from evanthea.optimization.algorithms.spea2 import SPEA2Optimizer
from evanthea.optimization.constraints.engine import BiologicalConstraintEngine
from evanthea.optimization.diversity.population import DiversityPreservationEngine
from evanthea.optimization.objectives.evaluator import TypedMultiObjectiveEvaluator
from evanthea.optimization.pareto.archive import ParetoArchiveManager
from evanthea.optimization.pareto.indicators import (
    compute_safe_hypervolume,
    evaluate_pareto_indicators,
)
from evanthea.optimization.pareto.sorting import constrained_non_dominated_sort
from evanthea.optimization.selection import AdaptiveSelectionController
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate, TabularBootstrapSurrogate
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash
from evanthea.verification import ExactMatchExperimentalEvaluator, apply_holm_bonferroni

logger = logging.getLogger(__name__)

MOAlgorithmName = Literal[
    "evanthea_moei_sem",
    "nsga2",
    "nsga3",
    "spea2",
    "moead",
    "weighted_sum",
    "ga",
    "greedy",
]


class MOSeedMetricRecord(BaseModel):
    """Per-seed multi-objective search or ablation record preserving track & feasibility separation."""

    dataset_id: str
    target_role: Literal["development", "confirmatory_frozen"]
    track: Literal["blind_library_screening", "unconstrained_de_novo"]
    experiment_family: Literal["algorithm_benchmark", "ablation"]
    condition_name: str
    seed: int
    budget_evaluations: int
    unique_evaluations: int
    cache_hits: int
    hypervolume: float
    hypervolume_per_unique_eval: float
    spacing: float = 0.0
    igd_plus: Optional[float] = None
    epsilon_indicator: Optional[float] = None
    generational_distance: Optional[float] = None
    archive_size: int = 0
    archive_stability: float = 0.0
    feasible_candidate_rate: float = 1.0
    soft_feasible_rate: float = 1.0
    hamming_diversity: float = 0.0
    position_entropy: float = 0.0
    cluster_count: float = 0.0
    measured_coverage: float = 0.0
    measured_function_mean: Optional[float] = None
    measured_function_top1: Optional[float] = None
    predicted_function_mean: float = 0.0
    plausibility_mean: float = 0.0
    stability_solubility_mean: float = 0.0
    novelty_mean: float = 0.0
    runtime_sec: float = 0.0
    tradeoff_records_learned: int = 0


def precompute_wt_esm2_logprobs(
    wt_sequence: str,
    positions_1based: Sequence[int],
    checkpoint: str = "facebook/esm2_t30_150M_UR50D",
) -> Optional[Dict[int, Dict[str, float]]]:
    """Computes WT masked-marginal log-probs ONCE per protein on GPU/CPU (clean None fallback if unavailable)."""
    try:
        import torch
        from evanthea.protein.language_model import HuggingFaceESM2Model

        dev = "cuda" if torch.cuda.is_available() else "cpu"
        hf = HuggingFaceESM2Model(
            checkpoint=checkpoint,
            device=dev,
            dtype=torch.bfloat16 if dev == "cuda" else torch.float32,
        )
        return hf.get_masked_marginal_logprobs_batch(wt_sequence, list(positions_1based), batch_size=32)
    except Exception as exc:
        logger.warning(f"ESM-2 WT marginal precompute skipped ({exc}); using surrogate naturalness prior.")
        return None


def _run_single_mo_episode(
    dataset: BenchmarkDataset,
    surrogate: LandscapeSurrogate,
    train_singles: Sequence[VariantRecord],
    allowed_pos: Sequence[int],
    wt_logprob_table: Optional[Dict[int, Dict[str, float]]],
    exact_eval: ExactMatchExperimentalEvaluator,
    candidate_library: Optional[List[Tuple[str, List[Mutation]]]],
    condition_name: str,
    algorithm_mode: str,
    track: Literal["blind_library_screening", "unconstrained_de_novo"],
    target_role: Literal["development", "confirmatory_frozen"],
    experiment_family: Literal["algorithm_benchmark", "ablation"],
    seed: int,
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
    enable_exact_cache: bool = True,
    enable_sem: bool = False,
    random_sem_control: bool = False,
    adaptive_selection: bool = True,
    preserve_diversity: bool = True,
    enforce_soft_constraints: bool = True,
    include_novelty_objective: bool = True,
    candidate_library_index: Optional[
        Tuple[List[str], Dict[int, List[int]], Dict[Tuple[int, str], List[int]]]
    ] = None,
) -> Tuple[MOSeedMetricRecord, List[Individual]]:
    """Executes one matched-budget multi-objective episode and returns typed record + final Pareto front."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    wt_seq = dataset.protein.wildtype_sequence

    base_mem = EvolutionaryMemory() if enable_exact_cache else None
    sem_orch: Optional[SemanticMemoryOrchestrator] = None
    if enable_sem:
        sem_cfg = SemanticMemoryConfig.from_ablation_group(
            "M3_randomized_retrieval" if random_sem_control else "M2_full_semantic_memory",
            target_id=dataset.dataset_id,
            assay_property=dataset.entry.score_semantics.property_name,
            seed=seed,
        )
        sem_orch = SemanticMemoryOrchestrator(
            config=sem_cfg,
            sequence_memory=base_mem or EvolutionaryMemory(),
        )
        sem_orch.seed_from_training_variants(train_singles, surrogate.wt_baseline, surrogate.score_std, "train")

    landscape_mem = sem_orch.landscape_memory if sem_orch is not None else None
    train_scores = [float(v.raw_score) for v in train_singles if v.raw_score is not None]
    typed_eval = TypedMultiObjectiveEvaluator.for_protein_surrogate(
        target_id=dataset.dataset_id,
        wt_sequence=wt_seq,
        surrogate=surrogate,
        train_scores=train_scores,
        wt_logprob_table=wt_logprob_table,
        landscape_memory=landscape_mem,
        memory=base_mem,
        include_novelty=include_novelty_objective,
    )
    n_obj = len(typed_eval.specs)
    ref_point = [-0.5] * n_obj

    constraint_engine = BiologicalConstraintEngine(
        wildtype_sequence=wt_seq,
        max_mutations=4 if track == "unconstrained_de_novo" else 6,
        max_hydrophobic_patch_delta=0.70 if enforce_soft_constraints else 10.0,
        max_abs_charge_delta=3.0 if enforce_soft_constraints else 20.0,
        max_epistemic_z=2.5 if enforce_soft_constraints else 100.0,
        uncertainty_scale=surrogate.score_std,
    )
    diversity_engine = DiversityPreservationEngine()
    archive_mgr = ParetoArchiveManager(capacity=40, require_hard_feasible=True)
    selector = AdaptiveSelectionController(adaptive=adaptive_selection, seed=seed)
    crossover = SinglePointCrossover(reference_sequence=wt_seq, seed=seed)
    prop_api = CandidateProposalAPI(
        operator=UniformRandomMutationGenerator(seed=seed),
        protein_id=dataset.dataset_id,
    )
    mo_policy = (
        MultiObjectiveTradeoffPolicy(
            semantic_memory=sem_orch,
            objective_names=[s.name for s in typed_eval.specs],
            random_control=random_sem_control,
            seed=seed,
        )
        if enable_sem
        else None
    )

    # Pre-index blind library ONCE if not already supplied by suite runner (never accesses held-out scores!)
    if candidate_library_index is not None:
        lib_hashes, lib_by_pos, lib_by_pos_aa = candidate_library_index
    else:
        lib_hashes = []
        lib_by_pos = {}
        lib_by_pos_aa = {}
        if candidate_library is not None:
            for li, (lseq, lmuts) in enumerate(candidate_library):
                lib_hashes.append(compute_sequence_hash(lseq))
                for m in lmuts:
                    lib_by_pos.setdefault(m.position_1based, []).append(li)
                    lib_by_pos_aa.setdefault((m.position_1based, m.mut_residue), []).append(li)

    # Algorithm helper objects for NSGA-III, SPEA2, MOEA/D, WeightedSum survivor selection
    evo_objs = typed_eval.as_evolution_objectives()
    from evanthea.evolution.objectives import MultiObjectiveEvaluator

    dummy_mo_eval = MultiObjectiveEvaluator(
        objectives=evo_objs,
        evaluators={o.name: (lambda _ind, _n=o.name: 0.0) for o in evo_objs},
    )
    nsga3_helper = NSGA3Optimizer(dummy_mo_eval, prop_api, wt_seq, population_size=population_size, max_generations=max_generations, seed=seed)
    spea2_helper = SPEA2Optimizer(dummy_mo_eval, prop_api, wt_seq, population_size=population_size, max_generations=max_generations, seed=seed)
    moead_helper = MOEADOptimizer(dummy_mo_eval, prop_api, wt_seq, population_size=population_size, max_generations=max_generations, seed=seed)
    ws_helper = WeightedSumBaseline(dummy_mo_eval, prop_api, wt_seq, population_size=population_size, max_generations=max_generations, seed=seed)
    if algorithm_mode in {"nsga3", "spea2", "moead"}:
        # Touch unused helper reference gracefully while keeping explicit clean routing
        _ = FeasibilityNSGA2

    discovered: Dict[str, Individual] = {}
    by_id: Dict[str, Individual] = {}
    evaluated_hashes: set[str] = set()
    budget_used = 0
    best_hv = 0.0
    stagnant_gens = 0
    allowed_list = list(allowed_pos) or list(range(1, len(wt_seq) + 1))

    def _make_ind(seq: str, muts: Sequence[Mutation], gen: int, parent_ids: List[str], origin: str) -> Individual:
        sh = compute_sequence_hash(seq)
        v = VariantRecord(
            variant_id=f"{origin}_{gen}_{sh[:10]}",
            protein_id=dataset.dataset_id,
            mutations=list(muts),
            mutated_sequence=seq,
            is_wildtype=(len(muts) == 0),
            num_mutations=len(muts),
            metadata={"origin": origin},
        )
        ind = Individual(variant=v, generation=gen, parent_ids=parent_ids)
        by_id[ind.id] = ind
        return ind

    def _eval_batch(inds: Sequence[Individual], gen: int) -> None:
        nonlocal budget_used
        to_eval = []
        for ind in inds:
            sh = ind.sequence_hash
            if enable_exact_cache and sh in discovered:
                # Rehydrate cleanly without spending extra evaluation budget
                cached = discovered[sh]
                ind.fitness_values = dict(cached.fitness_values)
                ind.objectives_vector = list(cached.objectives_vector) if cached.objectives_vector else None
                ind.is_feasible = cached.is_feasible
                ind.feasibility_violations = list(cached.feasibility_violations)
                ind.metadata.update(cached.metadata)
                ind.is_evaluated = True
                continue
            if budget_used >= budget_evaluations:
                continue
            typed_eval.evaluate_individual(ind, track=track)
            constraint_engine.assess(ind)
            if not enable_exact_cache or sh not in discovered:
                budget_used += 1
            discovered[sh] = ind
            evaluated_hashes.add(sh)
            to_eval.append(ind)

        if to_eval and sem_orch is not None:
            # Build proxy compatibility dict for Phase 12 SemanticMemoryOrchestrator
            for ind in to_eval:
                ind.objectives["predicted_fitness"] = ind.fitness_values.get("predicted_function", 0.0)
                ind.objectives["epistemic_uncertainty"] = ind.fitness_values.get("predicted_function_uncertainty", 0.0)
            sem_orch.observe_evaluated_batch(
                individuals=to_eval,
                parent_lookup=by_id,
                baseline_fitness=surrogate.wt_baseline,
                scale_std=surrogate.score_std,
                generation=gen,
                budget_used=budget_used,
            )
        if to_eval and mo_policy is not None:
            for ind in to_eval:
                p_ind = by_id.get(ind.parent_ids[0]) if ind.parent_ids else None
                p_objs = p_ind.fitness_values if p_ind is not None else {}
                mo_policy.observe_tradeoff(
                    mutations=ind.mutations,
                    child_objectives=ind.fitness_values,
                    parent_objectives=p_objs,
                    is_pareto_member=(ind.sequence_hash in mo_policy.pareto_anchor_hashes),
                    evidence_status="PREDICTED",
                    target_id=dataset.dataset_id,
                )

    def _refresh_hotspots() -> Tuple[List[int], List[int]]:
        if sem_orch is None:
            return [], []
        hs10 = sem_orch.get_top_hotspot_positions(10)
        return hs10[:8], hs10

    cached_hs8, cached_hs10 = _refresh_hotspots()

    def _propose_candidate(parent: Individual, gen: int, pref_weights: Optional[Sequence[float]] = None) -> Individual:
        if track == "blind_library_screening" and candidate_library is not None:
            n_lib = len(candidate_library)
            pool: List[int] = []
            for m in parent.mutations:
                pool.extend(lib_by_pos_aa.get((m.position_1based, m.mut_residue), []))
            if sem_orch is not None and enable_sem and cached_hs8:
                for p in cached_hs8:
                    pool.extend(lib_by_pos.get(p, []))
            if not pool:
                sample_i = rng.choice(n_lib, size=min(16, n_lib), replace=False)
                pool = [int(i) for i in sample_i]
            sample_n = min(16, len(pool))
            sampled = rng.choice(pool, size=sample_n, replace=False)
            unvis = [int(i) for i in sampled if lib_hashes[int(i)] not in evaluated_hashes]
            if not unvis:
                for _ in range(25):
                    ci = int(rng.integers(0, n_lib))
                    if lib_hashes[ci] not in evaluated_hashes:
                        unvis = [ci]
                        break
            pick_i = int(rng.integers(0, n_lib)) if not unvis else int(unvis[0])
            if unvis and mo_policy is not None and enable_sem:
                scored = sorted(
                    unvis,
                    key=lambda idx: mo_policy.score_candidate(
                        candidate_library[idx][1],
                        parent_background=parent.mutations,
                        candidate_sequence=candidate_library[idx][0],
                        preference_weights=pref_weights,
                    ),
                    reverse=True,
                )
                pick_i = scored[int(rng.integers(0, min(4, len(scored))))]
            elif unvis:
                pick_i = int(rng.choice(unvis))
            lseq, lmuts = candidate_library[pick_i]
            return _make_ind(lseq, lmuts, gen, [parent.id], condition_name)

        # Unconstrained de novo proposal
        cands_sm: List[Tuple[str, List[Mutation]]] = []
        n_trials = 6 if (mo_policy is not None and enable_sem) else 1
        for _ in range(n_trials):
            base_muts = list(parent.mutations)
            if len(base_muts) >= 3:
                base_muts.pop(int(rng.integers(0, len(base_muts))))
            occ = {m.position_1based for m in base_muts}
            avail_pos = [p for p in allowed_list if p not in occ] or allowed_list
            p_pick = int(avail_pos[int(rng.integers(0, len(avail_pos)))])
            if sem_orch is not None and enable_sem and not random_sem_control and cached_hs10 and rng.random() < 0.55:
                hs_avail = [p for p in cached_hs10 if p not in occ]
                if hs_avail:
                    p_pick = int(hs_avail[int(rng.integers(0, len(hs_avail)))])
            ref_aa = wt_seq[p_pick - 1]
            from evanthea.constants import STANDARD_AMINO_ACIDS

            aas = [a for a in STANDARD_AMINO_ACIDS if a != ref_aa]
            mut_aa = str(aas[int(rng.integers(0, len(aas)))])
            new_muts = sorted(base_muts + [Mutation(position_1based=p_pick, ref_residue=ref_aa, mut_residue=mut_aa)], key=lambda x: x.position_1based)
            new_seq = apply_mutations(wt_seq, new_muts)
            cands_sm.append((new_seq, new_muts))

        if mo_policy is not None and len(cands_sm) > 1:
            seq_b, muts_b = max(
                cands_sm,
                key=lambda sm: mo_policy.score_candidate(
                    sm[1], parent_background=parent.mutations, candidate_sequence=sm[0], preference_weights=pref_weights
                ),
            )
        else:
            seq_b, muts_b = cands_sm[0]
        return _make_ind(seq_b, muts_b, gen, [parent.id], condition_name)

    # 1. Common Gen 0 initialization across ALL algorithms per (dataset, track, seed)
    pop_inds: List[Individual] = [_make_ind(wt_seq, [], 0, [], f"{condition_name}_wt")]
    if track == "blind_library_screening" and candidate_library is not None:
        init_idx = rng.choice(len(candidate_library), size=min(population_size - 1, len(candidate_library)), replace=False)
        for idx in init_idx:
            lseq, lmuts = candidate_library[int(idx)]
            pop_inds.append(_make_ind(lseq, lmuts, 0, [pop_inds[0].id], condition_name))
    else:
        for _ in range(population_size - 1):
            pop_inds.append(_propose_candidate(pop_inds[0], 0))

    _eval_batch(pop_inds, gen=0)
    archive_mgr.update(pop_inds)
    if mo_policy is not None:
        mo_policy.observe_pareto_archive(archive_mgr.archive)
    pop = Population(individuals=pop_inds, generation=0)

    # 2. Evolutionary loop under strictly matched budget_evaluations
    for gen in range(1, max_generations + 1):
        if budget_used >= budget_evaluations:
            break

        div_metrics = diversity_engine.measure(pop.individuals)
        selector.update_state(div_metrics["diversity_pressure"], stagnant_gens)
        if sem_orch is not None:
            sem_orch.observe_population(gen - 1, pop.individuals, len(archive_mgr.archive), best_hv)

        fronts = constrained_non_dominated_sort(pop.individuals)
        for fr in fronts:
            calculate_crowding_distance(fr)

        target_offspring = min(population_size, max(1, budget_evaluations - budget_used))
        offspring: List[Individual] = []

        if algorithm_mode == "greedy":
            best_p = max(pop.individuals, key=lambda x: x.fitness_values.get("predicted_function", -1e9))
            for _ in range(target_offspring):
                offspring.append(_propose_candidate(best_p, gen))
        elif algorithm_mode == "ga":
            ranked = sorted(pop.individuals, key=lambda x: x.fitness_values.get("predicted_function", -1e9), reverse=True)
            elites = ranked[: max(2, population_size // 5)]
            for _ in range(target_offspring):
                p = elites[int(rng.integers(0, len(elites)))]
                offspring.append(_propose_candidate(p, gen))
        else:
            for oi in range(target_offspring):
                if track == "unconstrained_de_novo" and len(pop.individuals) >= 2 and rng.random() < 0.45:
                    p1, p2 = selector.select(pop, n_select=2)
                    c1, _ = crossover.crossover(p1, p2, generation=gen)
                    base_p = c1
                else:
                    base_p = selector.select(pop, n_select=1)[0]
                pref_w = moead_helper.weights[oi % len(moead_helper.weights)].tolist() if algorithm_mode == "moead" else None
                offspring.append(_propose_candidate(base_p, gen, pref_weights=pref_w))

        _eval_batch(offspring, gen=gen)
        combined = list({ind.sequence_hash: ind for ind in (pop.individuals + offspring) if ind.is_evaluated}.values())
        if not combined:
            break

        if algorithm_mode == "nsga3":
            survivors = nsga3_helper.select_survivors(combined, population_size)
        elif algorithm_mode == "spea2":
            survivors = spea2_helper.select_environmental(combined, population_size)
        elif algorithm_mode == "moead":
            survivors = moead_helper.update_subproblems(pop.individuals, offspring)
        elif algorithm_mode == "weighted_sum":
            combined.sort(key=ws_helper.scalar_score, reverse=True)
            survivors = combined[:population_size]
        elif algorithm_mode in {"ga", "greedy"}:
            combined.sort(key=lambda x: (1 if x.is_feasible else 0, x.fitness_values.get("predicted_function", -1e9)), reverse=True)
            survivors = combined[:population_size]
        else:
            # nsga2 & evanthea_moei_sem: constrained Pareto + diversity spacing
            c_fronts = constrained_non_dominated_sort(combined)
            for fr in c_fronts:
                calculate_crowding_distance(fr)
            survivors = diversity_engine.select_diverse_survivors(
                combined,
                target_size=population_size,
                preserve_diversity=preserve_diversity,
            )

        pop = Population(individuals=survivors, generation=gen)
        arch = archive_mgr.update(offspring)
        if mo_policy is not None:
            mo_policy.observe_pareto_archive(arch)
        if sem_orch is not None:
            cached_hs8, cached_hs10 = _refresh_hotspots()

        cur_hv = compute_safe_hypervolume(arch, reference_point=ref_point, n_mc_samples=1500, seed=seed)
        if cur_hv > best_hv + 1e-4:
            best_hv = cur_hv
            stagnant_gens = 0
        else:
            stagnant_gens += 1

    final_archive = list(archive_mgr.archive)
    all_eval = [ind for ind in discovered.values() if ind.is_evaluated]
    if not final_archive and all_eval:
        final_archive = sorted(all_eval, key=lambda x: x.fitness_values.get("predicted_function", -1e9), reverse=True)[:10]

    hv_final = compute_safe_hypervolume(final_archive, reference_point=ref_point, seed=seed)
    div_final = diversity_engine.measure(pop.individuals)
    feas_rate = float(np.mean([1.0 if ind.is_feasible else 0.0 for ind in all_eval])) if all_eval else 0.0
    soft_rate = (
        float(np.mean([1.0 if ind.metadata.get("feasibility", {}).get("is_soft_feasible", True) else 0.0 for ind in all_eval]))
        if all_eval
        else 0.0
    )

    # Exact-match post-hoc verification strictly for reporting (never seen during search!)
    measured_vals: List[float] = []
    for ind in final_archive:
        sh = ind.sequence_hash
        mut_k = ":".join(m.to_string() for m in sorted(ind.mutations, key=lambda x: x.position_1based)) if ind.mutations else "WT"
        # Look up safely using ExactMatchExperimentalEvaluator public lookup()
        hit = exact_eval.lookup(sh, mut_k)
        if hit is not None:
            measured_vals.append(float(hit[0]))

    cov = float(len(measured_vals) / max(len(final_archive), 1))
    m_mean = float(np.mean(measured_vals)) if measured_vals else None
    m_top1 = float(max(measured_vals)) if measured_vals else None
    nov_vals = [ind.fitness_values.get("sequence_novelty", 0.0) for ind in final_archive]

    rec = MOSeedMetricRecord(
        dataset_id=dataset.dataset_id,
        target_role=target_role,
        track=track,
        experiment_family=experiment_family,
        condition_name=condition_name,
        seed=seed,
        budget_evaluations=budget_evaluations,
        unique_evaluations=budget_used,
        cache_hits=typed_eval.cache_hits,
        hypervolume=hv_final,
        hypervolume_per_unique_eval=float(hv_final / max(budget_used, 1)),
        archive_size=len(final_archive),
        archive_stability=archive_mgr.stability_since_previous(),
        feasible_candidate_rate=feas_rate,
        soft_feasible_rate=soft_rate,
        hamming_diversity=float(div_final["hamming_diversity"]),
        position_entropy=float(compute_mutated_position_entropy(pop.individuals)),
        cluster_count=float(div_final["cluster_count"]),
        measured_coverage=cov,
        measured_function_mean=m_mean,
        measured_function_top1=m_top1,
        predicted_function_mean=float(np.mean([ind.fitness_values.get("predicted_function", 0.0) for ind in final_archive])) if final_archive else 0.0,
        plausibility_mean=float(np.mean([ind.fitness_values.get("esm2_plausibility", 0.0) for ind in final_archive])) if final_archive else 0.0,
        stability_solubility_mean=float(np.mean([ind.fitness_values.get("stability_solubility", 0.0) for ind in final_archive])) if final_archive else 0.0,
        novelty_mean=float(np.mean([v for v in nov_vals if not math.isnan(v)])) if nov_vals else 0.0,
        runtime_sec=float(time.perf_counter() - t0),
        tradeoff_records_learned=len(mo_policy._tradeoffs) if mo_policy is not None else 0,
    )
    return rec, final_archive


def run_phase13_benchmark_suite(
    dataset: BenchmarkDataset,
    target_role: Literal["development", "confirmatory_frozen"],
    conditions: Sequence[Tuple[str, Dict[str, Any]]],
    experiment_family: Literal["algorithm_benchmark", "ablation"],
    tracks: Sequence[Literal["blind_library_screening", "unconstrained_de_novo"]] = (
        "blind_library_screening",
        "unconstrained_de_novo",
    ),
    seeds: Sequence[int] = tuple(42 + 17 * i for i in range(20)),
    budget_evaluations: int = 180,
    population_size: int = 20,
    max_generations: int = 9,
    max_library_size: int = 25000,
    wt_logprob_table: Optional[Dict[int, Dict[str, float]]] = None,
) -> List[MOSeedMetricRecord]:
    """Runs matched-budget multi-objective benchmarks or ablations and computes pooled reference-front IGD+/eps/GD."""
    if "mutation_order" not in dataset.entry.supported_split_protocols:
        raise ValueError(f"Dataset '{dataset.dataset_id}' lacks mutation_order protocol for Phase 13.")

    train_s, val_s, test_multis, _ = dataset.get_split("mutation_order", seed=42, max_test_multis=max_library_size)
    singles_all = [v for v in dataset.records if v.num_mutations <= 1 and v.raw_score is not None]
    allowed_pos = sorted({m.position_1based for v in singles_all for m in v.mutations})
    surr = TabularBootstrapSurrogate(dataset.protein.wildtype_sequence, n_estimators=7, seed=42).fit_variants(
        train_s, val_variants=val_s
    )

    if dataset.multi_tuples:
        exact_eval = ExactMatchExperimentalEvaluator(dataset_id=dataset.dataset_id, fast_tuples=dataset.multi_tuples)
    else:
        exact_eval = ExactMatchExperimentalEvaluator(dataset_id=dataset.dataset_id, experimental_records=test_multis)

    cand_lib: List[Tuple[str, List[Mutation]]] = [(v.mutated_sequence, list(v.mutations)) for v in test_multis]
    lib_hashes: List[str] = []
    lib_by_pos: Dict[int, List[int]] = {}
    lib_by_pos_aa: Dict[Tuple[int, str], List[int]] = {}
    for li, (lseq, lmuts) in enumerate(cand_lib):
        lib_hashes.append(compute_sequence_hash(lseq))
        for m in lmuts:
            lib_by_pos.setdefault(m.position_1based, []).append(li)
            lib_by_pos_aa.setdefault((m.position_1based, m.mut_residue), []).append(li)
    cand_lib_index = (lib_hashes, lib_by_pos, lib_by_pos_aa)

    if wt_logprob_table is None:
        wt_logprob_table = precompute_wt_esm2_logprobs(dataset.protein.wildtype_sequence, allowed_pos)

    all_records: List[MOSeedMetricRecord] = []
    for trk in tracks:
        lib = cand_lib if trk == "blind_library_screening" else None
        lib_idx = cand_lib_index if trk == "blind_library_screening" else None
        per_run: List[Tuple[MOSeedMetricRecord, List[Individual]]] = []

        for cond_name, kw in conditions:
            t_cond = time.perf_counter()
            for seed in seeds:
                rec, front = _run_single_mo_episode(
                    dataset=dataset,
                    surrogate=surr,
                    train_singles=train_s,
                    allowed_pos=allowed_pos,
                    wt_logprob_table=wt_logprob_table,
                    exact_eval=exact_eval,
                    candidate_library=lib,
                    condition_name=cond_name,
                    track=trk,
                    target_role=target_role,
                    experiment_family=experiment_family,
                    seed=seed,
                    budget_evaluations=budget_evaluations,
                    population_size=population_size,
                    max_generations=max_generations,
                    candidate_library_index=lib_idx,
                    **kw,
                )
                per_run.append((rec, front))
            logger.info(
                f"  [{dataset.dataset_id} | {trk}] completed {cond_name} ({len(seeds)} seeds) in {time.perf_counter() - t_cond:.1f}s"
            )

        # Construct pooled empirical non-dominated reference front across matched-dimension 4D feasible runs
        pooled_by_dim: Dict[int, List[Individual]] = {}
        for _, front in per_run:
            for ind in front:
                if ind.is_feasible and ind.objectives_vector is not None:
                    pooled_by_dim.setdefault(len(ind.objectives_vector), []).append(ind)

        ref_fronts: Dict[int, List[Individual]] = {}
        for dim, pool in pooled_by_dim.items():
            uniq = list({ind.sequence_hash: ind for ind in pool}.values())
            if uniq:
                fronts = constrained_non_dominated_sort(uniq)
                ref_fronts[dim] = fronts[0][:100] if fronts else []

        for rec, front in per_run:
            dim = len(front[0].objectives_vector) if (front and front[0].objectives_vector) else 4
            r_front = ref_fronts.get(dim, [])
            inds_eval = evaluate_pareto_indicators(front, reference_point=[-0.5] * dim, reference_front=r_front, seed=rec.seed)
            updated = rec.model_copy(
                update={
                    "spacing": float(inds_eval["spacing"] or 0.0),
                    "igd_plus": inds_eval["igd_plus"],
                    "epsilon_indicator": inds_eval["epsilon_indicator"],
                    "generational_distance": inds_eval["generational_distance"],
                }
            )
            all_records.append(updated)

    return all_records


def summarize_and_compare_phase13(
    records: Sequence[MOSeedMetricRecord],
    reference_condition: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Summarizes per-condition Pareto & diversity means/CI95 and runs paired Holm-corrected comparisons."""
    grouped: Dict[Tuple[str, str, str, str, str], List[MOSeedMetricRecord]] = {}
    for r in records:
        grouped.setdefault((r.dataset_id, r.target_role, r.track, r.experiment_family, r.condition_name), []).append(r)

    summary_rows: List[Dict[str, Any]] = []
    for (ds_id, role, trk, fam, cond), rows in sorted(grouped.items()):
        def _mc(arr: Sequence[float]) -> Tuple[float, float]:
            a = np.asarray(arr, dtype=np.float64)
            ci = float(1.96 * np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
            return float(np.mean(a)), ci

        hv_m, hv_ci = _mc([r.hypervolume for r in rows])
        hpe_m, _ = _mc([r.hypervolume_per_unique_eval for r in rows])
        igds = [r.igd_plus for r in rows if r.igd_plus is not None]
        epss = [r.epsilon_indicator for r in rows if r.epsilon_indicator is not None]
        gds = [r.generational_distance for r in rows if r.generational_distance is not None]
        mfuncs = [r.measured_function_mean for r in rows if r.measured_function_mean is not None]

        summary_rows.append(
            {
                "dataset_id": ds_id,
                "target_role": role,
                "track": trk,
                "experiment_family": fam,
                "condition_name": cond,
                "n_seeds": len(rows),
                "mean_unique_evals": float(np.mean([r.unique_evaluations for r in rows])),
                "hypervolume_mean": hv_m,
                "hypervolume_ci95": hv_ci,
                "hv_per_eval_mean": hpe_m,
                "igd_plus_mean": float(np.mean(igds)) if igds else None,
                "epsilon_mean": float(np.mean(epss)) if epss else None,
                "gd_mean": float(np.mean(gds)) if gds else None,
                "spacing_mean": float(np.mean([r.spacing for r in rows])),
                "feasible_rate": float(np.mean([r.feasible_candidate_rate for r in rows])),
                "hamming_diversity_mean": float(np.mean([r.hamming_diversity for r in rows])),
                "cluster_count_mean": float(np.mean([r.cluster_count for r in rows])),
                "measured_coverage": float(np.mean([r.measured_coverage for r in rows])),
                "measured_function_mean": float(np.mean(mfuncs)) if mfuncs else None,
                "plausibility_mean": float(np.mean([r.plausibility_mean for r in rows])),
                "stability_solubility_mean": float(np.mean([r.stability_solubility_mean for r in rows])),
            }
        )

    # Paired stats vs reference_condition (on hypervolume)
    buckets: Dict[Tuple[str, str, str, str], Dict[int, MOSeedMetricRecord]] = {}
    for r in records:
        buckets.setdefault((r.dataset_id, r.target_role, r.track, r.condition_name), {})[r.seed] = r

    tasks = sorted({(r.dataset_id, r.target_role, r.track) for r in records})
    contrasts: List[Dict[str, Any]] = []
    for ds_id, role, trk in tasks:
        ref_map = buckets.get((ds_id, role, trk, reference_condition), {})
        if not ref_map:
            continue
        cmps = sorted(c for (d, ro, t, c) in buckets.keys() if d == ds_id and ro == role and t == trk and c != reference_condition)
        raw_ps: List[float] = []
        pending: List[Dict[str, Any]] = []
        for cond in cmps:
            cmp_map = buckets[(ds_id, role, trk, cond)]
            common = sorted(set(ref_map) & set(cmp_map))
            if len(common) >= 3:
                a = np.asarray([ref_map[s].hypervolume for s in common], dtype=np.float64)
                b = np.asarray([cmp_map[s].hypervolume for s in common], dtype=np.float64)
                diff = a - b
                mean_d = float(np.mean(diff))
                sd = float(np.std(diff, ddof=1))
                dz = float(mean_d / sd) if sd > 1e-12 else 0.0
                _, pt = ttest_rel(a, b)
                p_raw = float(pt) if not math.isnan(float(pt)) else 1.0
                try:
                    _, pw = wilcoxon(a, b) if np.any(diff != 0) else (0.0, 1.0)
                    p_wil = float(pw)
                except ValueError:
                    p_wil = 1.0
            else:
                mean_d, dz, p_raw, p_wil = 0.0, 0.0, 1.0, 1.0
            raw_ps.append(p_raw)
            pending.append(
                {
                    "dataset_id": ds_id,
                    "target_role": role,
                    "track": trk,
                    "reference_condition": reference_condition,
                    "comparator_condition": cond,
                    "n_paired_seeds": len(common),
                    "delta_hv_ref_minus_cmp": mean_d,
                    "cohens_dz": dz,
                    "paired_p_raw": p_raw,
                    "wilcoxon_p": p_wil,
                    "paired_p_holm": 1.0,
                }
            )
        holms = apply_holm_bonferroni(raw_ps) if raw_ps else []
        for row, hp in zip(pending, holms):
            row["paired_p_holm"] = hp
            contrasts.append(row)

    return summary_rows, contrasts
