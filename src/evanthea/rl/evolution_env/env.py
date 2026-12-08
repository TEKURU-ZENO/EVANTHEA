"""Phase 14.1 Standardized Generation-Level Evolutionary POMDP Environment."""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any, Dict, List, Literal, Optional, Sequence, Tuple, Union
import numpy as np

if TYPE_CHECKING:
    from evanthea.benchmark.dataset import BenchmarkDataset
    from evanthea.optimization.orchestration import MOSeedMetricRecord
    from evanthea.verification import ExactMatchExperimentalEvaluator
from evanthea.constants import STANDARD_AMINO_ACIDS
from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.crossover import SinglePointCrossover
from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import MultiObjectiveEvaluator
from evanthea.evolution.pareto import calculate_crowding_distance
from evanthea.evolution.population import Population
from evanthea.mutation.point_mutations import UniformRandomMutationGenerator
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.algorithms.moead import MOEADOptimizer
from evanthea.optimization.algorithms.nsga3 import NSGA3Optimizer
from evanthea.optimization.algorithms.spea2 import SPEA2Optimizer
from evanthea.optimization.constraints.engine import BiologicalConstraintEngine
from evanthea.optimization.diversity.population import DiversityPreservationEngine
from evanthea.optimization.objectives.evaluator import TypedMultiObjectiveEvaluator
from evanthea.optimization.pareto.archive import ParetoArchiveManager
from evanthea.optimization.pareto.indicators import compute_safe_hypervolume
from evanthea.optimization.pareto.sorting import constrained_non_dominated_sort
from evanthea.optimization.selection import AdaptiveSelectionController
from evanthea.predictors.closed_loop_plm import LandscapeSurrogate
from evanthea.protein.sequence import apply_mutations, compute_sequence_hash
from evanthea.rl.actions import (
    CANONICAL_STRATEGY_ACTIONS,
    ConstraintSafeActionExecutor,
    EvolutionaryAction,
    resolve_discrete_action,
)
from evanthea.rl.evolution_env.state import (
    DEFAULT_HISTORY_WINDOW,
    MARKOV_OBS_DIM,
    POMDP_OBS_DIM,
    StateRepresentationEngine,
)
from evanthea.rl.memory_rl import MemoryRLBridge, MemoryRLMode
from evanthea.rl.reward_engine import EvolutionaryRewardEngine, RLAERewardConfig, RewardTrace

SearchTrack = Literal["blind_library_screening", "unconstrained_de_novo"]


class EvolutionaryStrategyEnv:
    """Deterministic POMDP environment where RL policies control evolutionary strategy & operators.

    Integrates directly with Phase 12 SemanticMemoryOrchestrator and Phase 13 MOEI evaluators,
    constraints, Pareto archive, and multi-objective survivor algorithms.
    """

    def __init__(
        self,
        dataset: BenchmarkDataset,
        surrogate: LandscapeSurrogate,
        train_singles: Sequence[VariantRecord],
        allowed_positions: Sequence[int],
        wt_logprob_table: Optional[Dict[int, Dict[str, float]]],
        exact_eval: ExactMatchExperimentalEvaluator,
        candidate_library: Optional[List[Tuple[str, List[Mutation]]]] = None,
        candidate_library_index: Optional[
            Tuple[List[str], Dict[int, List[int]], Dict[Tuple[int, str], List[int]]]
        ] = None,
        track: SearchTrack = "blind_library_screening",
        target_role: Literal["development", "confirmatory_frozen"] = "development",
        budget_evaluations: int = 180,
        population_size: int = 20,
        max_generations: int = 9,
        memory_mode: MemoryRLMode = "enabled",
        enable_exact_cache: bool = True,
        reward_config: Optional[RLAERewardConfig] = None,
        history_window: int = DEFAULT_HISTORY_WINDOW,
        structural_adapter: Optional[Any] = None,
        structural_memory: Optional[Any] = None,
        acquisition_engine: Optional[Any] = None,
        active_learning_memory: Optional[Any] = None,
        evaluation_scheduler: Optional[Any] = None,
        seed: int = 42,
    ) -> None:
        self.dataset = dataset
        self.surrogate = surrogate
        self.train_singles = list(train_singles)
        self.wt_seq = dataset.protein.wildtype_sequence
        self.allowed_positions = list(allowed_positions) or list(range(1, len(self.wt_seq) + 1))
        self.wt_logprob_table = wt_logprob_table
        self.exact_eval = exact_eval
        self.candidate_library = candidate_library
        self.track = track
        self.target_role = target_role
        self.budget_evaluations = budget_evaluations
        self.population_size = population_size
        self.max_generations = max_generations
        self.memory_mode = memory_mode
        self.enable_exact_cache = enable_exact_cache
        self.structural_adapter = structural_adapter
        self.structural_memory = structural_memory
        self.acquisition_engine = acquisition_engine
        self.active_learning_memory = active_learning_memory
        self.evaluation_scheduler = evaluation_scheduler
        self.seed_val = seed

        if candidate_library_index is not None:
            self.lib_hashes, self.lib_by_pos, self.lib_by_pos_aa = candidate_library_index
        elif candidate_library is not None:
            self.lib_hashes = []
            self.lib_by_pos = {}
            self.lib_by_pos_aa = {}
            for li, (lseq, lmuts) in enumerate(candidate_library):
                self.lib_hashes.append(compute_sequence_hash(lseq))
                for m in lmuts:
                    self.lib_by_pos.setdefault(m.position_1based, []).append(li)
                    self.lib_by_pos_aa.setdefault((m.position_1based, m.mut_residue), []).append(li)
        else:
            self.lib_hashes, self.lib_by_pos, self.lib_by_pos_aa = [], {}, {}

        self.train_scores = [float(v.raw_score) for v in self.train_singles if v.raw_score is not None]
        self.state_engine = StateRepresentationEngine(history_window=history_window)
        self.reward_engine = EvolutionaryRewardEngine(reward_config)
        self.markov_dim = MARKOV_OBS_DIM
        self.obs_dim = MARKOV_OBS_DIM * history_window if history_window == DEFAULT_HISTORY_WINDOW else POMDP_OBS_DIM
        self.obs_dim = MARKOV_OBS_DIM * max(1, history_window)
        self.n_discrete_actions = len(CANONICAL_STRATEGY_ACTIONS)

        # Runtime episode handles (reset cleanly per episode)
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.memory_bridge: Optional[MemoryRLBridge] = None
        self.typed_eval: Optional[TypedMultiObjectiveEvaluator] = None
        self.constraint_engine: Optional[BiologicalConstraintEngine] = None
        self.diversity_engine: Optional[DiversityPreservationEngine] = None
        self.archive_mgr: Optional[ParetoArchiveManager] = None
        self.selector: Optional[AdaptiveSelectionController] = None
        self.crossover: Optional[SinglePointCrossover] = None
        self.action_executor: Optional[ConstraintSafeActionExecutor] = None
        self.nsga3_helper: Optional[NSGA3Optimizer] = None
        self.spea2_helper: Optional[SPEA2Optimizer] = None
        self.moead_helper: Optional[MOEADOptimizer] = None

        self.population: Optional[Population] = None
        self.discovered: Dict[str, Individual] = {}
        self.by_id: Dict[str, Individual] = {}
        self.evaluated_hashes: set[str] = set()
        self.budget_used: int = 0
        self.generation: int = 0
        self.curr_hv: float = 0.0
        self.best_hv: float = 0.0
        self.curr_div: float = 0.0
        self.curr_feas: float = 1.0
        self.stagnant_gens: int = 0
        self.n_obj: int = 4
        self.ref_point: List[float] = [-0.5] * 4
        self.t_ep_start: float = 0.0
        self.last_markov_obs: np.ndarray = np.zeros(MARKOV_OBS_DIM, dtype=np.float32)
        self.last_pomdp_obs: np.ndarray = np.zeros(self.obs_dim, dtype=np.float32)
        self.action_history: List[int] = []
        self.reward_history: List[RewardTrace] = []

    def _make_ind(self, seq: str, muts: Sequence[Mutation], gen: int, parent_ids: List[str], origin: str) -> Individual:
        sh = compute_sequence_hash(seq)
        v = VariantRecord(
            variant_id=f"{origin}_{gen}_{sh[:10]}",
            protein_id=self.dataset.dataset_id,
            mutations=list(muts),
            mutated_sequence=seq,
            is_wildtype=(len(muts) == 0),
            num_mutations=len(muts),
            metadata={"origin": origin},
        )
        ind = Individual(variant=v, generation=gen, parent_ids=parent_ids)
        self.by_id[ind.id] = ind
        return ind

    def _eval_batch(self, inds: Sequence[Individual], gen: int) -> Tuple[int, float, float]:
        assert self.typed_eval is not None and self.constraint_engine is not None and self.memory_bridge is not None
        to_eval: List[Individual] = []
        new_unique = 0
        hard_viols = 0
        soft_viols = 0
        for ind in inds:
            sh = ind.sequence_hash
            if self.enable_exact_cache and sh in self.discovered:
                cached = self.discovered[sh]
                ind.fitness_values = dict(cached.fitness_values)
                ind.objectives_vector = list(cached.objectives_vector) if cached.objectives_vector else None
                ind.is_feasible = cached.is_feasible
                ind.feasibility_violations = list(cached.feasibility_violations)
                ind.metadata.update(cached.metadata)
                ind.is_evaluated = True
                if self.evaluation_scheduler is not None:
                    self.evaluation_scheduler.mark_evaluated(sh, candidate_id=ind.id, generation=gen)
                continue
            if self.budget_used >= self.budget_evaluations:
                continue
            if self.acquisition_engine is not None and sh not in self.acquisition_engine._decision_by_hash:
                self.acquisition_engine.record_individual_decision(
                    variant_id=ind.id,
                    sequence=ind.sequence,
                    mutations=ind.mutations,
                    round_index=gen,
                    best_incumbent=self.surrogate.wt_baseline,
                    budget_fraction_used=float(self.budget_used / max(self.budget_evaluations, 1)),
                )
            self.typed_eval.evaluate_individual(ind, track=self.track)
            assess = self.constraint_engine.assess(ind)
            if not assess.is_hard_feasible:
                hard_viols += 1
            if not assess.is_soft_feasible:
                soft_viols += 1
            if not self.enable_exact_cache or sh not in self.discovered:
                self.budget_used += 1
                new_unique += 1
            self.discovered[sh] = ind
            self.evaluated_hashes.add(sh)
            to_eval.append(ind)

        if to_eval:
            self.memory_bridge.observe_batch(
                individuals=to_eval,
                parent_lookup=self.by_id,
                baseline_fitness=self.surrogate.wt_baseline,
                scale_std=self.surrogate.score_std,
                generation=gen,
                budget_used=self.budget_used,
            )
            if self.structural_memory is not None:
                from evanthea.structure.integration.structural_objectives import StructuralObjectiveBundle
                from evanthea.structure.schemas import StructuralEvidenceClass

                for ind in to_eval:
                    st_meta = ind.metadata.get("structural")
                    if st_meta:
                        sb = StructuralObjectiveBundle(
                            structural_plausibility=st_meta.get("structural_plausibility"),
                            local_packing_compatibility=st_meta.get("local_packing_compatibility"),
                            interaction_preservation=st_meta.get("interaction_preservation"),
                            ensemble_robustness=st_meta.get("ensemble_robustness"),
                            structural_uncertainty=float(st_meta.get("structural_uncertainty", 1.0)),
                            evidence_class=StructuralEvidenceClass(
                                st_meta.get("evidence_class", StructuralEvidenceClass.UNAVAILABLE.value)
                            ),
                        )
                        self.structural_memory.observe(ind.mutations, sb)
            if self.evaluation_scheduler is not None or self.active_learning_memory is not None or self.acquisition_engine is not None:
                st_mode = self.structural_adapter.mode if self.structural_adapter is not None else "none"
                for ind in to_eval:
                    fn_val = float(ind.fitness_values.get("predicted_function", 0.0))
                    if self.evaluation_scheduler is not None:
                        self.evaluation_scheduler.mark_evaluated(
                            ind.sequence_hash,
                            plm_used=bool(self.wt_logprob_table),
                            structural_mode=st_mode,
                            candidate_id=ind.id,
                            generation=gen,
                        )
                    if self.active_learning_memory is not None:
                        self.active_learning_memory.observe_post_evaluation(ind.mutations, ind.sequence, fn_val, sequence_hash=ind.sequence_hash)
                    if self.acquisition_engine is not None:
                        self.acquisition_engine.record_post_evaluation(ind.sequence, fn_val, sequence_hash=ind.sequence_hash)
        denom = max(len(to_eval), 1)
        return new_unique, float(hard_viols / denom), float(soft_viols / denom)

    def _score_candidate_choice(
        self,
        c_seq: str,
        c_muts: Sequence[Mutation],
        parent: Individual,
        action: EvolutionaryAction,
        use_sem: bool,
        use_struct_mem: bool,
        use_acq: bool,
        vid: str,
    ) -> float:
        sc = (
            self.memory_bridge.score_candidate(  # type: ignore[union-attr]
                c_muts,
                parent_background=parent.mutations,
                candidate_sequence=c_seq,
                sem_trust=action.sem_trust,
            )
            if use_sem
            else 0.0
        )
        if use_struct_mem and self.structural_memory is not None:
            sc += 0.35 * self.structural_memory.score_candidate_prior(c_muts)
        if use_acq and self.acquisition_engine is not None:
            from evanthea.active_learning.acquisition import score_candidate_acquisition

            rep = self.acquisition_engine.aggregator.assess(c_muts, sequence=c_seq, variant_id=vid)
            if self.active_learning_memory is not None:
                self.active_learning_memory.record_decision_time_report(rep)
                sc += 0.30 * self.active_learning_memory.score_informative_bonus(c_muts, rep)
            sc += 0.40 * score_candidate_acquisition(
                strategy=self.acquisition_engine.strategy,
                report=rep,
                sequence=c_seq,
                mutations=c_muts,
                best_incumbent=self.surrogate.wt_baseline,
                score_std=self.surrogate.score_std,
                seen_sequences=(),
                eval_cost=1.0,
                budget_fraction_used=float(self.budget_used / max(self.budget_evaluations, 1)),
                rng=self.rng,
            )
        return float(sc)

    def _propose_candidate(self, parent: Individual, gen: int, action: EvolutionaryAction) -> Individual:
        assert self.memory_bridge is not None
        if self.track == "blind_library_screening" and self.candidate_library is not None:
            n_lib = len(self.candidate_library)
            pool: List[int] = []
            if action.macro_strategy != "recover":
                for m in parent.mutations:
                    pool.extend(self.lib_by_pos_aa.get((m.position_1based, m.mut_residue), []))
            if self.memory_bridge.is_active and self.memory_bridge.cached_hotspots_8 and action.hotspot_bias > 0.1:
                for p in self.memory_bridge.cached_hotspots_8:
                    pool.extend(self.lib_by_pos.get(p, []))
            if not pool:
                sample_i = self.rng.choice(n_lib, size=min(8, n_lib), replace=False)
                pool = [int(i) for i in sample_i]
            sample_n = min(8, len(pool))
            sampled = self.rng.choice(pool, size=sample_n, replace=False)
            unvis = [int(i) for i in sampled if self.lib_hashes[int(i)] not in self.evaluated_hashes]
            if not unvis:
                for _ in range(25):
                    ci = int(self.rng.integers(0, n_lib))
                    if self.lib_hashes[ci] not in self.evaluated_hashes:
                        unvis = [ci]
                        break
            pick_i = int(self.rng.integers(0, n_lib)) if not unvis else int(unvis[0])
            use_sem = self.memory_bridge.is_active and action.sem_trust > 0.05
            use_struct_mem = self.structural_memory is not None and self.structural_memory.mode != "disabled"
            use_acq = self.acquisition_engine is not None
            if unvis and (use_sem or use_struct_mem or use_acq):
                scored = sorted(
                    unvis,
                    key=lambda idx: self._score_candidate_choice(
                        c_seq=self.candidate_library[idx][0],  # type: ignore[index]
                        c_muts=self.candidate_library[idx][1],  # type: ignore[index]
                        parent=parent,
                        action=action,
                        use_sem=use_sem,
                        use_struct_mem=use_struct_mem,
                        use_acq=use_acq,
                        vid=f"lib_{idx}",
                    ),
                    reverse=True,
                )
                top_k_rand = 1 if action.macro_strategy == "exploit" else min(4, len(scored))
                pick_i = scored[int(self.rng.integers(0, top_k_rand))]
            elif unvis:
                pick_i = int(self.rng.choice(unvis))
            lseq, lmuts = self.candidate_library[pick_i]
            return self._make_ind(lseq, lmuts, gen, [parent.id], f"rlae_{action.macro_strategy}")

        # Unconstrained de novo proposal conditioned on EvolutionaryAction intensity, SEM, Structural Memory & Active Learning
        use_sem = self.memory_bridge.is_active and action.sem_trust > 0.05
        use_struct_mem = self.structural_memory is not None and self.structural_memory.mode != "disabled"
        use_acq = self.acquisition_engine is not None
        n_trials = 6 if (use_sem or use_struct_mem or use_acq) else 1
        cands_sm: List[Tuple[str, List[Mutation]]] = []
        max_muts = 4
        for _ in range(n_trials):
            base_muts = list(parent.mutations)
            steps = int(action.max_step_mutations)
            for _ in range(steps):
                if len(base_muts) >= 3:
                    base_muts.pop(int(self.rng.integers(0, len(base_muts))))
                occ = {m.position_1based for m in base_muts}
                avail_pos = [p for p in self.allowed_positions if p not in occ] or self.allowed_positions
                p_pick = int(avail_pos[int(self.rng.integers(0, len(avail_pos)))])
                if (
                    self.memory_bridge.is_active
                    and self.memory_bridge.cached_hotspots_10
                    and self.rng.random() < action.hotspot_bias
                ):
                    hs_avail = [p for p in self.memory_bridge.cached_hotspots_10 if p not in occ]
                    if hs_avail:
                        p_pick = int(hs_avail[int(self.rng.integers(0, len(hs_avail)))])
                ref_aa = self.wt_seq[p_pick - 1]
                aas = [a for a in STANDARD_AMINO_ACIDS if a != ref_aa]
                mut_aa = str(aas[int(self.rng.integers(0, len(aas)))])
                base_muts = [m for m in base_muts if m.position_1based != p_pick] + [
                    Mutation(position_1based=p_pick, ref_residue=ref_aa, mut_residue=mut_aa)
                ]
                if len(base_muts) >= max_muts:
                    break
            new_muts = sorted(base_muts, key=lambda x: x.position_1based)
            cands_sm.append((apply_mutations(self.wt_seq, new_muts), new_muts))

        if (use_sem or use_struct_mem or use_acq) and len(cands_sm) > 1:
            seq_b, muts_b = max(
                cands_sm,
                key=lambda sm: self._score_candidate_choice(
                    c_seq=sm[0],
                    c_muts=sm[1],
                    parent=parent,
                    action=action,
                    use_sem=use_sem,
                    use_struct_mem=use_struct_mem,
                    use_acq=use_acq,
                    vid="dn",
                ),
            )
        else:
            seq_b, muts_b = cands_sm[0]
        return self._make_ind(seq_b, muts_b, gen, [parent.id], f"rlae_{action.macro_strategy}")

    def _build_obs(self) -> Tuple[np.ndarray, np.ndarray]:
        assert (
            self.population is not None
            and self.archive_mgr is not None
            and self.diversity_engine is not None
            and self.memory_bridge is not None
        )
        div_m = self.diversity_engine.measure(self.population.individuals)
        self.curr_div = float(div_m["hamming_diversity"])
        all_eval = [ind for ind in self.discovered.values() if ind.is_evaluated]
        self.curr_feas = float(np.mean([1.0 if ind.is_feasible else 0.0 for ind in all_eval])) if all_eval else 1.0
        sem_feats = self.memory_bridge.extract_state_features(len(self.wt_seq))
        _, m_vec, p_vec = self.state_engine.build_observation(
            population=self.population.individuals,
            archive_size=len(self.archive_mgr.archive),
            archive_capacity=self.archive_mgr.capacity,
            archive_stability=self.archive_mgr.stability_since_previous(),
            curr_hv=self.curr_hv,
            best_hv=self.best_hv,
            stagnation_gens=self.stagnant_gens,
            max_generations=self.max_generations,
            budget_used=self.budget_used,
            budget_total=self.budget_evaluations,
            cache_hits=self.typed_eval.cache_hits if self.typed_eval else 0,
            hamming_div=self.curr_div,
            position_entropy=float(div_m.get("position_entropy", 0.0)),
            cluster_count=float(div_m["cluster_count"]),
            diversity_pressure=float(div_m["diversity_pressure"]),
            uncertainty_scale=self.surrogate.score_std,
            sem_features=sem_feats,
        )
        self.last_markov_obs = m_vec
        self.last_pomdp_obs = p_vec
        return p_vec, m_vec

    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Deterministic environment reset initializing Gen 0 population, Pareto archive & SEM."""
        ep_seed = self.seed_val if seed is None else int(seed)
        self.seed_val = ep_seed
        self.t_ep_start = time.perf_counter()
        self.rng = np.random.default_rng(ep_seed)
        self.discovered = {}
        self.by_id = {}
        self.evaluated_hashes = set()
        self.budget_used = 0
        self.generation = 0
        self.curr_hv = 0.0
        self.best_hv = 0.0
        self.curr_div = 0.0
        self.curr_feas = 1.0
        self.stagnant_gens = 0
        self.action_history = []
        self.reward_history = []
        self.state_engine.reset(fn_scale=self.surrogate.score_std)
        if self.evaluation_scheduler is not None:
            self.evaluation_scheduler.reset()

        self.memory_bridge = MemoryRLBridge(
            target_id=self.dataset.dataset_id,
            assay_property=self.dataset.entry.score_semantics.property_name,
            objective_names=["predicted_function", "esm2_plausibility", "stability_solubility", "sequence_novelty"],
            mode=self.memory_mode,
            enable_exact_cache=self.enable_exact_cache,
            seed=ep_seed,
        )
        self.memory_bridge.seed_training(
            self.train_singles,
            wt_baseline=self.surrogate.wt_baseline,
            scale_std=self.surrogate.score_std,
        )
        landscape_mem = self.memory_bridge.sem_orch.landscape_memory if self.memory_bridge.sem_orch else None
        self.typed_eval = TypedMultiObjectiveEvaluator.for_protein_surrogate(
            target_id=self.dataset.dataset_id,
            wt_sequence=self.wt_seq,
            surrogate=self.surrogate,
            train_scores=self.train_scores,
            wt_logprob_table=self.wt_logprob_table,
            landscape_memory=landscape_mem,
            memory=self.memory_bridge.base_memory,
            include_novelty=True,
            structural_adapter=self.structural_adapter,
        )
        self.n_obj = len(self.typed_eval.specs)
        self.ref_point = [-0.5] * self.n_obj
        self.constraint_engine = BiologicalConstraintEngine(
            wildtype_sequence=self.wt_seq,
            max_mutations=4 if self.track == "unconstrained_de_novo" else 6,
            max_hydrophobic_patch_delta=0.70,
            max_abs_charge_delta=3.0,
            max_epistemic_z=2.5,
            uncertainty_scale=self.surrogate.score_std,
        )
        self.diversity_engine = DiversityPreservationEngine()
        self.archive_mgr = ParetoArchiveManager(capacity=40, require_hard_feasible=True)
        self.selector = AdaptiveSelectionController(adaptive=False, seed=ep_seed)
        self.crossover = SinglePointCrossover(reference_sequence=self.wt_seq, seed=ep_seed)
        self.action_executor = ConstraintSafeActionExecutor(
            max_allowed_mutations=4 if self.track == "unconstrained_de_novo" else 6,
            sem_available=self.memory_bridge.is_active,
        )

        prop_api = CandidateProposalAPI(
            operator=UniformRandomMutationGenerator(seed=ep_seed),
            protein_id=self.dataset.dataset_id,
        )
        evo_objs = self.typed_eval.as_evolution_objectives()
        dummy_mo = MultiObjectiveEvaluator(
            objectives=evo_objs,
            evaluators={o.name: (lambda _ind: 0.0) for o in evo_objs},
        )
        self.nsga3_helper = NSGA3Optimizer(dummy_mo, prop_api, self.wt_seq, population_size=self.population_size, max_generations=self.max_generations, seed=ep_seed)
        self.spea2_helper = SPEA2Optimizer(dummy_mo, prop_api, self.wt_seq, population_size=self.population_size, max_generations=self.max_generations, seed=ep_seed)
        self.moead_helper = MOEADOptimizer(dummy_mo, prop_api, self.wt_seq, population_size=self.population_size, max_generations=self.max_generations, seed=ep_seed)

        # Gen 0 matched initialization
        pop_inds: List[Individual] = [self._make_ind(self.wt_seq, [], 0, [], "rlae_wt")]
        if self.track == "blind_library_screening" and self.candidate_library is not None:
            init_idx = self.rng.choice(len(self.candidate_library), size=min(self.population_size - 1, len(self.candidate_library)), replace=False)
            for idx in init_idx:
                lseq, lmuts = self.candidate_library[int(idx)]
                pop_inds.append(self._make_ind(lseq, lmuts, 0, [pop_inds[0].id], "rlae_init"))
        else:
            default_act = resolve_discrete_action(3)
            for _ in range(self.population_size - 1):
                pop_inds.append(self._propose_candidate(pop_inds[0], 0, default_act))

        self._eval_batch(pop_inds, gen=0)
        arch = self.archive_mgr.update(pop_inds)
        self.curr_hv = compute_safe_hypervolume(arch, reference_point=self.ref_point, n_mc_samples=500, seed=ep_seed)
        self.best_hv = self.curr_hv
        self.population = Population(individuals=pop_inds, generation=0)
        self.memory_bridge.observe_archive(arch, 0, pop_inds, self.curr_hv)

        p_obs, m_obs = self._build_obs()
        return p_obs, {"markov_obs": m_obs, "budget_used": self.budget_used, "hv": self.curr_hv}

    def step(
        self,
        action: Union[int, Sequence[float], EvolutionaryAction],
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Executes one evolutionary generation governed by the chosen strategy action."""
        assert (
            self.population is not None
            and self.archive_mgr is not None
            and self.selector is not None
            and self.crossover is not None
            and self.action_executor is not None
            and self.diversity_engine is not None
            and self.memory_bridge is not None
        )
        if isinstance(action, EvolutionaryAction):
            raw_act = action
        elif isinstance(action, (int, np.integer)):
            raw_act = resolve_discrete_action(int(action))
        else:
            raw_act = EvolutionaryAction.from_continuous_vector(
                action,
                sem_available=self.memory_bridge.is_active,
            )

        safe_act = self.action_executor.sanitize(
            raw_act,
            track=self.track,
            remaining_budget=max(0, self.budget_evaluations - self.budget_used),
        )
        self.action_history.append(safe_act.action_id)
        self.generation += 1
        gen = self.generation

        prev_hv = self.curr_hv
        prev_div = self.curr_div
        prev_feas = self.curr_feas

        # Update selection regime explicitly from RL action
        self.selector.current_regime = safe_act.selection_regime
        fronts = constrained_non_dominated_sort(self.population.individuals)
        for fr in fronts:
            calculate_crowding_distance(fr)

        target_offspring = min(self.population_size, max(1, self.budget_evaluations - self.budget_used))
        offspring: List[Individual] = []
        pareto_elites = fronts[0] if fronts else self.population.individuals

        for _ in range(target_offspring):
            if (
                self.track == "unconstrained_de_novo"
                and safe_act.crossover_mode != "off"
                and len(self.population.individuals) >= 2
                and self.rng.random() < safe_act.crossover_prob
            ):
                if safe_act.crossover_mode == "pareto_elites" and len(pareto_elites) >= 2:
                    idx_p = self.rng.choice(len(pareto_elites), size=2, replace=False)
                    p1, p2 = pareto_elites[int(idx_p[0])], pareto_elites[int(idx_p[1])]
                else:
                    p1, p2 = self.selector.select(self.population, n_select=2)
                c1, _ = self.crossover.crossover(p1, p2, generation=gen)
                base_p = c1
            else:
                base_p = self.selector.select(self.population, n_select=1)[0]
            offspring.append(self._propose_candidate(base_p, gen, safe_act))

        new_unique, hard_viol_r, soft_viol_r = self._eval_batch(offspring, gen=gen)
        combined = list({ind.sequence_hash: ind for ind in (self.population.individuals + offspring) if ind.is_evaluated}.values())
        if not combined:
            combined = list(self.population.individuals)

        # Survivor replacement directed by RL action
        if safe_act.replacement_mode == "nsga3_niching" and self.nsga3_helper is not None:
            survivors = self.nsga3_helper.select_survivors(combined, self.population_size)
        elif safe_act.replacement_mode == "spea2_strength" and self.spea2_helper is not None:
            survivors = self.spea2_helper.select_environmental(combined, self.population_size)
        elif safe_act.replacement_mode == "moead_tchebycheff" and self.moead_helper is not None:
            survivors = self.moead_helper.update_subproblems(self.population.individuals, offspring)
        else:
            c_fronts = constrained_non_dominated_sort(combined)
            for fr in c_fronts:
                calculate_crowding_distance(fr)
            survivors = self.diversity_engine.select_diverse_survivors(
                combined,
                target_size=self.population_size,
                preserve_diversity=(safe_act.replacement_mode == "diversity_guarded" or safe_act.diversity_weight >= 0.45),
            )

        self.population = Population(individuals=survivors, generation=gen)
        arch = self.archive_mgr.update(offspring)
        self.curr_hv = compute_safe_hypervolume(arch, reference_point=self.ref_point, n_mc_samples=500, seed=self.seed_val)
        if self.curr_hv > self.best_hv + 1e-4:
            self.best_hv = self.curr_hv
            self.stagnant_gens = 0
        else:
            self.stagnant_gens += 1
        self.memory_bridge.observe_archive(arch, gen, self.population.individuals, self.curr_hv)

        terminated = self.budget_used >= self.budget_evaluations
        truncated = (not terminated) and (self.generation >= self.max_generations)
        done = terminated or truncated

        p_obs, m_obs = self._build_obs()
        final_hv: Optional[float] = self.curr_hv if done else None

        r_trace = self.reward_engine.compute_step_reward(
            prev_hv=prev_hv,
            curr_hv=self.curr_hv,
            prev_div=prev_div,
            curr_div=self.curr_div,
            prev_feas=prev_feas,
            curr_feas=self.curr_feas,
            new_unique_evals=new_unique,
            batch_hard_viol_rate=hard_viol_r,
            batch_soft_viol_rate=soft_viol_r,
            stagnation_gens=self.stagnant_gens,
            is_terminal=done,
            final_hv=final_hv,
        )
        self.reward_history.append(r_trace)

        info: Dict[str, Any] = {
            "markov_obs": m_obs,
            "generation": gen,
            "budget_used": self.budget_used,
            "hv": self.curr_hv,
            "div": self.curr_div,
            "feas": self.curr_feas,
            "action_name": safe_act.name,
            "macro_strategy": safe_act.macro_strategy,
            "reward_trace": r_trace,
            "structural_telemetry": (
                self.structural_memory.extract_rl_telemetry() if self.structural_memory is not None else {}
            ),
            "active_learning_telemetry": (
                self.active_learning_memory.extract_rl_telemetry(
                    remaining_budget_frac=float(max(0, self.budget_evaluations - self.budget_used) / max(self.budget_evaluations, 1))
                )
                if self.active_learning_memory is not None
                else {}
            ),
            "cost_summary": (
                self.evaluation_scheduler.tracker.summary_dict() if self.evaluation_scheduler is not None else {}
            ),
        }
        return p_obs, r_trace.total_reward, terminated, truncated, info

    def finalize_episode_record(
        self,
        condition_name: str,
        experiment_family: Literal["algorithm_benchmark", "ablation"] = "algorithm_benchmark",
    ) -> Tuple["MOSeedMetricRecord", List[Individual]]:
        """Post-hoc ExactMatchExperimentalEvaluator scoring (never seen by RL during episode)."""
        from evanthea.optimization.orchestration import MOSeedMetricRecord
        assert self.archive_mgr is not None and self.diversity_engine is not None and self.population is not None
        final_archive = list(self.archive_mgr.archive)
        all_eval = [ind for ind in self.discovered.values() if ind.is_evaluated]
        if not final_archive and all_eval:
            final_archive = sorted(all_eval, key=lambda x: x.fitness_values.get("predicted_function", -1e9), reverse=True)[:10]

        hv_final = compute_safe_hypervolume(final_archive, reference_point=self.ref_point, n_mc_samples=8000, seed=self.seed_val)
        div_final = self.diversity_engine.measure(self.population.individuals)
        feas_rate = float(np.mean([1.0 if ind.is_feasible else 0.0 for ind in all_eval])) if all_eval else 0.0
        soft_rate = (
            float(np.mean([1.0 if ind.metadata.get("feasibility", {}).get("is_soft_feasible", True) else 0.0 for ind in all_eval]))
            if all_eval
            else 0.0
        )

        measured_vals: List[float] = []
        for ind in final_archive:
            mut_k = ":".join(m.to_string() for m in sorted(ind.mutations, key=lambda x: x.position_1based)) if ind.mutations else "WT"
            hit = self.exact_eval.lookup(ind.sequence_hash, mut_k)
            if hit is not None:
                measured_vals.append(float(hit[0]))

        cov = float(len(measured_vals) / max(len(final_archive), 1))
        m_mean = float(np.mean(measured_vals)) if measured_vals else None
        m_top1 = float(max(measured_vals)) if measured_vals else None
        nov_vals = [ind.fitness_values.get("sequence_novelty", 0.0) for ind in final_archive]
        mo_pol = self.memory_bridge.mo_policy if self.memory_bridge else None

        rec = MOSeedMetricRecord(
            dataset_id=self.dataset.dataset_id,
            target_role=self.target_role,
            track=self.track,
            experiment_family=experiment_family,
            condition_name=condition_name,
            seed=self.seed_val,
            budget_evaluations=self.budget_evaluations,
            unique_evaluations=self.budget_used,
            cache_hits=self.typed_eval.cache_hits if self.typed_eval else 0,
            hypervolume=hv_final,
            hypervolume_per_unique_eval=float(hv_final / max(self.budget_used, 1)),
            archive_size=len(final_archive),
            archive_stability=self.archive_mgr.stability_since_previous(),
            feasible_candidate_rate=feas_rate,
            soft_feasible_rate=soft_rate,
            hamming_diversity=float(div_final["hamming_diversity"]),
            position_entropy=float(div_final.get("position_entropy", 0.0)),
            cluster_count=float(div_final["cluster_count"]),
            measured_coverage=cov,
            measured_function_mean=m_mean,
            measured_function_top1=m_top1,
            predicted_function_mean=float(np.mean([ind.fitness_values.get("predicted_function", 0.0) for ind in final_archive])) if final_archive else 0.0,
            plausibility_mean=float(np.mean([ind.fitness_values.get("esm2_plausibility", 0.0) for ind in final_archive])) if final_archive else 0.0,
            stability_solubility_mean=float(np.mean([ind.fitness_values.get("stability_solubility", 0.0) for ind in final_archive])) if final_archive else 0.0,
            novelty_mean=float(np.mean([v for v in nov_vals if not math.isnan(v)])) if nov_vals else 0.0,
            runtime_sec=float(time.perf_counter() - self.t_ep_start),
            tradeoff_records_learned=len(mo_pol._tradeoffs) if mo_pol is not None else 0,
        )
        return rec, final_archive
