"""Unified Semantic Memory Orchestrator extending EvolutionaryMemory without duplicating storage."""

from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from evanthea.data.schemas import VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.evolution.lineage import LineageTracker
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.policies.interaction_policy import EpistasisInteractionPolicy
from evanthea.memory.policies.lineage_policy import LineageGuidancePolicy
from evanthea.memory.policies.mutation_policy import ContextualMutationPolicy
from evanthea.memory.policies.novelty_policy import NoveltyExplorationPolicy
from evanthea.memory.policies.operator_policy import AdaptiveOperatorSelectionPolicy
from evanthea.memory.semantic.interaction_memory import InteractionEpistasisMemory
from evanthea.memory.semantic.landscape_memory import LandscapeMemory
from evanthea.memory.semantic.lineage_memory import LineageTrajectoryMemory
from evanthea.memory.semantic.mutation_memory import ContextualMutationMemory
from evanthea.memory.semantic.population_memory import PopulationMemory
from evanthea.memory.semantic.retrieval import SemanticRetrievalEngine
from evanthea.memory.semantic.schemas import MemoryRetrievalResult, SemanticMemoryConfig
from evanthea.protein.sequence import compute_sequence_hash


class SemanticMemoryOrchestrator:
    """Integrates existing Sequence/Vector/Lineage memory with semantic subsystems and decision policies."""

    def __init__(
        self,
        config: SemanticMemoryConfig,
        sequence_memory: EvolutionaryMemory,
        lineage_tracker: Optional[LineageTracker] = None,
    ) -> None:
        self.config = config
        self.sequence_memory = sequence_memory
        self.rng = np.random.default_rng(config.seed + 7919)

        # Subsystems extending existing EvolutionaryMemory + LineageTracker
        self.mutation_memory = ContextualMutationMemory(
            uncertainty_discount_alpha=config.uncertainty_discount_alpha
        )
        self.interaction_memory = InteractionEpistasisMemory(
            max_order=config.max_interaction_order,
            epistasis_threshold=config.epistasis_magnitude_threshold,
            min_supporting_singles_fraction=config.min_supporting_singles_fraction,
            min_observations_for_inference=config.min_observations_for_epistasis,
        )
        self.lineage_memory = LineageTrajectoryMemory(lineage_tracker=lineage_tracker)
        self.population_memory = PopulationMemory(
            diversity_collapse_threshold=config.diversity_collapse_threshold,
            entropy_collapse_threshold=config.entropy_collapse_threshold,
            stagnation_trigger=config.stagnation_generations_trigger,
        )
        self.landscape_memory = LandscapeMemory(cluster_radius=config.landscape_cluster_radius)

        self.retrieval = SemanticRetrievalEngine(
            config=config,
            sequence_memory=self.sequence_memory,
            mutation_memory=self.mutation_memory,
            interaction_memory=self.interaction_memory,
            lineage_memory=self.lineage_memory,
            population_memory=self.population_memory,
            landscape_memory=self.landscape_memory,
            rng=self.rng,
        )

        # Decision policies
        self.mutation_policy = ContextualMutationPolicy(config, self.mutation_memory, rng=self.rng)
        self.interaction_policy = EpistasisInteractionPolicy(config, self.interaction_memory, rng=self.rng)
        self.lineage_policy = LineageGuidancePolicy(config, self.lineage_memory, rng=self.rng)
        self.novelty_policy = NoveltyExplorationPolicy(config, self.population_memory, self.landscape_memory, rng=self.rng)
        self.operator_policy = AdaptiveOperatorSelectionPolicy(config, self.lineage_memory, self.population_memory)

        self.total_updates: int = 0
        self.retrieval_time_sec: float = 0.0
        self.last_retrieval_traces: List[MemoryRetrievalResult] = []

    def seed_from_training_variants(
        self,
        train_variants: Sequence[VariantRecord],
        wt_baseline: float,
        scale_std: float,
        data_split_role: str = "train",
    ) -> None:
        """Populates initial semantic priors strictly from measured training variants (NEVER held-out test)."""
        if data_split_role in {"held_out_test", "test", "blind_test"}:
            raise ValueError("Cannot seed semantic memory from held-out test variants.")

        valid = [v for v in train_variants if v.raw_score is not None and not math.isnan(float(v.raw_score))]
        if not valid:
            return

        # Pass 1: single mutants & WT background -> ContextualMutationMemory (MEASURED)
        for v in valid:
            delta = float(v.raw_score) - wt_baseline
            norm_eff = delta / max(scale_std, 1e-4)
            sh = compute_sequence_hash(v.mutated_sequence)
            if len(v.mutations) == 1 and self.config.enable_mutation_memory:
                self.mutation_memory.record_observation(
                    target_id=self.config.target_id,
                    mutation=v.mutations[0],
                    raw_delta=delta,
                    normalized_effect=norm_eff,
                    background_mutations=[],
                    background_hash=sh,
                    evidence_status="MEASURED",
                    source_name="train_experimental",
                    assay_property=self.config.assay_property,
                    data_split_role=data_split_role,
                    uncertainty=0.0,
                    generation=0,
                )

        # Pass 2: multi-mutants in training (e.g. GFP/FireProtDB replicate/position splits) -> Epistasis Memory
        if self.config.enable_interaction_memory:
            for v in valid:
                if len(v.mutations) >= 2:
                    delta = float(v.raw_score) - wt_baseline
                    norm_eff = delta / max(scale_std, 1e-4)
                    sh = compute_sequence_hash(v.mutated_sequence)
                    self.interaction_memory.record_combination(
                        target_id=self.config.target_id,
                        mutations=v.mutations,
                        observed_combined_effect=norm_eff,
                        mutation_memory=self.mutation_memory,
                        background_hash=sh,
                        evidence_status="MEASURED",
                        source_name="train_experimental",
                        assay_property=self.config.assay_property,
                        data_split_role=data_split_role,
                        uncertainty=0.0,
                        generation=0,
                    )

        # M4 negative control: shuffle stored biological effect labels after seeding
        if self.config.control_mode == "shuffled_evidence":
            self.mutation_memory.shuffle_biological_labels(self.config.target_id, self.rng)

    def get_top_hotspot_positions(self, top_k: int = 10) -> List[int]:
        """Returns 1-based hotspot sites conditioned on enabled MutationMemory (empty under M3/M5)."""
        if not self.config.enable_mutation_memory or self.config.control_mode == "random_retrieval":
            return []
        return self.mutation_memory.get_top_hotspot_positions(self.config.target_id, top_k=top_k)

    def observe_evaluated_batch(
        self,
        individuals: Sequence[Individual],
        parent_lookup: Dict[str, Individual],
        baseline_fitness: float,
        scale_std: float,
        generation: int,
        budget_used: int,
    ) -> None:
        """Ingests search-time surrogate evaluations cleanly tagged as PREDICTED (unless online_updates=False)."""
        if not self.config.online_updates:
            return

        # Wait-free negative control: under M4, shuffle step_delta/step_norm across incoming batch items
        perm_idx = self.rng.permutation(len(individuals)) if self.config.control_mode == "shuffled_evidence" else None

        scale = max(scale_std, 1e-4)
        for ind_pos, ind in enumerate(individuals):
            if not ind.is_evaluated:
                continue
            fit = float(ind.objectives.get("predicted_fitness", baseline_fitness))
            unc = float(ind.objectives.get("epistemic_uncertainty", 0.0))
            if perm_idx is not None:
                shuf_ind = individuals[int(perm_idx[ind_pos])]
                fit = float(shuf_ind.objectives.get("predicted_fitness", baseline_fitness))
            delta = fit - baseline_fitness
            norm_eff = delta / scale
            sh = ind.sequence_hash
            op_name = str(ind.variant.metadata.get("origin", "search"))

            # 1. Mutation evidence conditioned on parent background
            if self.config.enable_mutation_memory and ind.mutations:
                parent_ind = parent_lookup.get(ind.parent_ids[0]) if ind.parent_ids else None
                parent_fit = (
                    float(parent_ind.objectives.get("predicted_fitness", baseline_fitness))
                    if parent_ind is not None and parent_ind.is_evaluated
                    else baseline_fitness
                )
                parent_muts = list(parent_ind.mutations) if parent_ind is not None else []
                parent_set = {m.to_string() for m in parent_muts}
                new_muts = [m for m in ind.mutations if m.to_string() not in parent_set] or list(ind.mutations)
                step_delta = (fit - parent_fit) / max(len(new_muts), 1)
                step_norm = step_delta / scale
                bg_hash = parent_ind.sequence_hash if parent_ind is not None else sh

                for m in new_muts:
                    bg = [x for x in ind.mutations if x.position_1based != m.position_1based]
                    self.mutation_memory.record_observation(
                        target_id=self.config.target_id,
                        mutation=m,
                        raw_delta=step_delta,
                        normalized_effect=step_norm,
                        background_mutations=bg,
                        background_hash=bg_hash,
                        evidence_status="PREDICTED",
                        source_name="surrogate_prediction",
                        assay_property=self.config.assay_property,
                        data_split_role="search_time",
                        uncertainty=unc / scale,
                        generation=generation,
                    )

            # 2. Interaction / Epistasis evidence for multi-mutants
            if self.config.enable_interaction_memory and len(ind.mutations) >= 2:
                self.interaction_memory.record_combination(
                    target_id=self.config.target_id,
                    mutations=ind.mutations,
                    observed_combined_effect=norm_eff,
                    mutation_memory=self.mutation_memory,
                    background_hash=sh,
                    evidence_status="PREDICTED",
                    source_name="surrogate_prediction",
                    assay_property=self.config.assay_property,
                    data_split_role="search_time",
                    uncertainty=unc / scale,
                    generation=generation,
                )

            # 3. Lineage trajectory transition
            if self.config.enable_lineage_memory:
                parent_ind = parent_lookup.get(ind.parent_ids[0]) if ind.parent_ids else None
                p_hash = parent_ind.sequence_hash if parent_ind is not None else "WT_ROOT"
                p_muts = parent_ind.mutations if parent_ind is not None else []
                p_fit = (
                    float(parent_ind.objectives.get("predicted_fitness", baseline_fitness))
                    if parent_ind is not None and parent_ind.is_evaluated
                    else baseline_fitness
                )
                self.lineage_memory.record_transition(
                    target_id=self.config.target_id,
                    parent_hash=p_hash,
                    child_hash=sh,
                    parent_mutations=p_muts,
                    child_mutations=ind.mutations,
                    operator_applied=op_name,
                    parent_fitness=p_fit,
                    child_fitness=fit,
                    scale_std=scale,
                    is_feasible=ind.is_feasible,
                    generation=generation,
                    budget_used=budget_used,
                    evidence_status="PREDICTED",
                    source_name="surrogate_prediction",
                    assay_property=self.config.assay_property,
                    uncertainty=unc / scale,
                )

            # 4. Landscape region occupancy
            if self.config.enable_landscape_memory:
                self.landscape_memory.record_visit(
                    target_id=self.config.target_id,
                    sequence_hash=sh,
                    mutations=ind.mutations,
                    fitness=norm_eff,
                    uncertainty=unc / scale,
                    evidence_status="PREDICTED",
                    source_name="surrogate_prediction",
                    assay_property=self.config.assay_property,
                    generation=generation,
                )
            self.total_updates += 1

    def observe_population(
        self,
        generation: int,
        individuals: Sequence[Individual],
        pareto_front_size: int,
        hypervolume: float,
    ) -> None:
        """Records generational population & stagnation snapshot."""
        if not self.config.enable_population_memory:
            return
        self.population_memory.record_generation(
            generation=generation,
            individuals=individuals,
            pareto_front_size=pareto_front_size,
            hypervolume=hypervolume,
        )

    def score_candidate_proposal(
        self,
        candidate_mutations: Sequence[Any],
        parent_background: Sequence[Any] = (),
        candidate_sequence: Optional[str] = None,
    ) -> float:
        """Scores a proposed candidate using all enabled memory-informed decision policies + retrieval timing."""
        t0 = time.perf_counter()

        if self.config.control_mode == "random_retrieval":
            # M3 negative control: pure uninformative random retrieval score
            total = float(self.rng.normal(0.0, 0.35))
            has_ev = (len(self.mutation_memory) + len(self.landscape_memory)) > 0
        else:
            mut_score = self.mutation_policy.score_proposal(candidate_mutations, parent_background)
            epi_score = self.interaction_policy.score_proposal(candidate_mutations)
            lin_score = self.lineage_policy.score_proposal(candidate_mutations)
            nov_score = self.novelty_policy.score_proposal(candidate_mutations)
            op_rec = self.operator_policy.recommend_mode()
            nov_mult = 1.65 if op_rec == "novelty_jump" else 1.0
            epi_mult = 1.25 if op_rec == "epistatic_recombine" else 1.0
            total = (
                mut_score
                + epi_mult * self.config.interaction_policy_weight * epi_score
                + self.config.lineage_success_weight * lin_score
                + nov_mult * nov_score
            )
            has_ev = any(abs(v) > 1e-12 for v in (mut_score, epi_score, lin_score, nov_score))

        dt = time.perf_counter() - t0
        self.retrieval_time_sec += dt
        self.retrieval.total_queries += 1
        if has_ev:
            self.retrieval.queries_with_evidence += 1
        self.retrieval.total_latency_ms += dt * 1000.0
        return float(total)

    def telemetry_summary(self) -> Dict[str, Any]:
        """Returns Phase 12 diagnostics (counts, latency, hit rates, collapse events, provenance)."""
        snap = self.population_memory.latest()
        n_q = max(self.retrieval.total_queries, 1)
        return {
            "mode_label": self.config.mode_label,
            "control_mode": self.config.control_mode,
            "mutation_records": len(self.mutation_memory),
            "interaction_records": len(self.interaction_memory),
            "lineage_transitions": len(self.lineage_memory),
            "population_snapshots": len(self.population_memory.snapshots),
            "landscape_regions": len(self.landscape_memory),
            "retrieval_time_sec": float(self.retrieval_time_sec),
            "retrieval_queries": self.retrieval.total_queries,
            "retrieval_evidence_rate": float(self.retrieval.queries_with_evidence / n_q),
            "mean_retrieval_latency_ms": float(self.retrieval.total_latency_ms / n_q),
            "final_hamming_diversity": snap.mean_hamming_diversity if snap else 0.0,
            "final_position_entropy": snap.position_entropy if snap else 0.0,
            "collapse_events": sum(1 for s in self.population_memory.snapshots if s.collapse_detected),
        }
