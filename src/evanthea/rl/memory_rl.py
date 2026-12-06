"""Phase 14.5 Semantic-Memory-Conditioned RL Bridge with Provenance & Leakage Controls."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional, Sequence, Tuple
import numpy as np

from evanthea.data.schemas import Mutation, VariantRecord
from evanthea.evolution.individual import Individual
from evanthea.memory.manager import EvolutionaryMemory
from evanthea.memory.policies.multi_objective_policy import MultiObjectiveTradeoffPolicy
from evanthea.memory.semantic.memory_orchestrator import SemanticMemoryOrchestrator
from evanthea.memory.semantic.schemas import SemanticMemoryConfig

MemoryRLMode = Literal["enabled", "disabled", "randomized", "shuffled"]


class MemoryRLBridge:
    """Connects Phase 12 SemanticMemoryOrchestrator and Phase 13 trade-off priors cleanly to RL policies.

    Strict invariants:
      - Training variants passed to `seed_from_training_variants` MUST contain only split-qualified
        WT / training singles (never held-out multi-mutants).
      - Online observations are strictly tagged `PREDICTED`.
      - `disabled`, `randomized`, and `shuffled` modes preserve controlled ablation semantics.
    """

    def __init__(
        self,
        target_id: str,
        assay_property: str,
        objective_names: Sequence[str],
        mode: MemoryRLMode = "enabled",
        enable_exact_cache: bool = True,
        seed: int = 42,
    ) -> None:
        self.target_id = target_id
        self.assay_property = assay_property
        self.mode: MemoryRLMode = mode
        self.seed = seed
        self.base_memory: Optional[EvolutionaryMemory] = EvolutionaryMemory() if enable_exact_cache else None
        self.sem_orch: Optional[SemanticMemoryOrchestrator] = None
        self.mo_policy: Optional[MultiObjectiveTradeoffPolicy] = None
        self.cached_hotspots_8: List[int] = []
        self.cached_hotspots_10: List[int] = []
        self.rng = np.random.default_rng(seed + 4141)

        if mode != "disabled":
            group = {
                "enabled": "M2_full_semantic_memory",
                "randomized": "M3_randomized_retrieval",
                "shuffled": "M4_shuffled_evidence",
            }[mode]
            cfg = SemanticMemoryConfig.from_ablation_group(
                group,
                target_id=target_id,
                assay_property=assay_property,
                seed=seed,
            )
            self.sem_orch = SemanticMemoryOrchestrator(
                config=cfg,
                sequence_memory=self.base_memory or EvolutionaryMemory(),
            )
            self.mo_policy = MultiObjectiveTradeoffPolicy(
                semantic_memory=self.sem_orch,
                objective_names=list(objective_names),
                random_control=(mode in {"randomized", "shuffled"}),
                seed=seed,
            )

    @property
    def is_active(self) -> bool:
        return self.sem_orch is not None and self.mode != "disabled"

    def seed_training(
        self,
        train_variants: Sequence[VariantRecord],
        wt_baseline: float,
        scale_std: float,
        split_role: str = "train",
    ) -> None:
        if self.sem_orch is not None:
            self.sem_orch.seed_from_training_variants(
                train_variants,
                wt_baseline=wt_baseline,
                scale_std=scale_std,
                data_split_role=split_role,
            )
            self.refresh_hotspots()

    def refresh_hotspots(self) -> None:
        if self.sem_orch is None or self.mode == "disabled":
            self.cached_hotspots_8 = []
            self.cached_hotspots_10 = []
            return
        if self.mode == "randomized":
            # Random control intentionally yields empty/uninformative hotspot positions
            self.cached_hotspots_8 = []
            self.cached_hotspots_10 = []
            return
        hs10 = self.sem_orch.get_top_hotspot_positions(10)
        self.cached_hotspots_10 = list(hs10)
        self.cached_hotspots_8 = list(hs10[:8])

    def observe_batch(
        self,
        individuals: Sequence[Individual],
        parent_lookup: Dict[str, Individual],
        baseline_fitness: float,
        scale_std: float,
        generation: int,
        budget_used: int,
    ) -> None:
        if self.sem_orch is not None and individuals:
            for ind in individuals:
                ind.objectives["predicted_fitness"] = ind.fitness_values.get("predicted_function", 0.0)
                ind.objectives["epistemic_uncertainty"] = ind.fitness_values.get("predicted_function_uncertainty", 0.0)
            self.sem_orch.observe_evaluated_batch(
                individuals=individuals,
                parent_lookup=parent_lookup,
                baseline_fitness=baseline_fitness,
                scale_std=scale_std,
                generation=generation,
                budget_used=budget_used,
            )
            self.refresh_hotspots()

        if self.mo_policy is not None and individuals:
            for ind in individuals:
                p_ind = parent_lookup.get(ind.parent_ids[0]) if ind.parent_ids else None
                p_objs = p_ind.fitness_values if p_ind is not None else {}
                self.mo_policy.observe_tradeoff(
                    mutations=ind.mutations,
                    child_objectives=ind.fitness_values,
                    parent_objectives=p_objs,
                    is_pareto_member=(ind.sequence_hash in self.mo_policy.pareto_anchor_hashes),
                    evidence_status="PREDICTED",
                    target_id=self.target_id,
                )

    def observe_archive(self, archive: Sequence[Individual], generation: int, population: Sequence[Individual], hv: float) -> None:
        if self.mo_policy is not None:
            self.mo_policy.observe_pareto_archive(archive)
        if self.sem_orch is not None:
            self.sem_orch.observe_population(generation, population, len(archive), hv)

    def score_candidate(
        self,
        mutations: Sequence[Mutation],
        parent_background: Sequence[Mutation],
        candidate_sequence: str,
        sem_trust: float = 1.0,
    ) -> float:
        if self.mo_policy is None or sem_trust <= 1e-6:
            return 0.0
        if self.mode == "randomized":
            return float(self.rng.normal(0.0, 0.35))
        return float(
            sem_trust
            * self.mo_policy.score_candidate(
                mutations,
                parent_background=parent_background,
                candidate_sequence=candidate_sequence,
            )
        )

    def extract_state_features(self, seq_length: int) -> Tuple[float, float, float]:
        """Returns 3 zero-leakage normalized memory telemetry scalars for RL state conditioning."""
        if not self.is_active or self.sem_orch is None or self.mo_policy is None:
            return 0.0, 0.0, 0.0
        if self.mode == "randomized":
            return float(self.rng.uniform(0.0, 0.4)), float(self.rng.uniform(0.0, 0.4)), 0.1
        hotspot_conc = float(min(1.0, len(self.cached_hotspots_10) / max(10.0, 1.0)))
        n_trade = len(self.mo_policy._tradeoffs)
        tradeoff_density = float(min(1.0, n_trade / max(float(seq_length), 20.0)))
        pareto_improving = sum(1 for r in self.mo_policy._tradeoffs.values() if r.is_pareto_improving)
        sem_conf = float(pareto_improving / max(n_trade, 1)) if n_trade > 0 else 0.25
        return hotspot_conc, tradeoff_density, sem_conf
