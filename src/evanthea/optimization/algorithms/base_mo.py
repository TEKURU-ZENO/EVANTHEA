"""Shared base multi-objective algorithm mixin preventing duplication across NSGA-II/III, SPEA2, MOEA/D."""

from __future__ import annotations

from typing import List, Optional, Sequence
import numpy as np

from evanthea.evolution.algorithms.base import EvolutionaryAlgorithm
from evanthea.evolution.crossover import CrossoverOperator, SinglePointCrossover
from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import MultiObjectiveEvaluator
from evanthea.evolution.population import Population
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.constraints.engine import BiologicalConstraintEngine
from evanthea.optimization.diversity.population import DiversityPreservationEngine
from evanthea.optimization.objectives.evaluator import TypedMultiObjectiveEvaluator
from evanthea.optimization.pareto.archive import ParetoArchiveManager
from evanthea.optimization.selection import AdaptiveSelectionController


class MultiObjectiveBaseAlgorithm(EvolutionaryAlgorithm):
    """Common substrate handling constraint checks, typed objective evaluation, archive & diversity."""

    def __init__(
        self,
        name: str,
        evaluator: MultiObjectiveEvaluator,
        proposal_api: CandidateProposalAPI,
        wildtype_sequence: str,
        population_size: int = 20,
        max_generations: int = 9,
        max_evaluations: Optional[int] = None,
        reference_point: Optional[Sequence[float]] = None,
        typed_evaluator: Optional[TypedMultiObjectiveEvaluator] = None,
        constraint_engine: Optional[BiologicalConstraintEngine] = None,
        diversity_engine: Optional[DiversityPreservationEngine] = None,
        archive_manager: Optional[ParetoArchiveManager] = None,
        selector: Optional[AdaptiveSelectionController] = None,
        crossover_operator: Optional[CrossoverOperator] = None,
        crossover_rate: float = 0.5,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            name=name,
            evaluator=evaluator,
            proposal_api=proposal_api,
            wildtype_sequence=wildtype_sequence,
            population_size=population_size,
            max_generations=max_generations,
            max_evaluations=max_evaluations,
            reference_point=reference_point,
            seed=seed,
        )
        self.typed_evaluator = typed_evaluator
        self.constraint_engine = constraint_engine or BiologicalConstraintEngine(wildtype_sequence)
        self.diversity_engine = diversity_engine or DiversityPreservationEngine()
        self.archive_manager = archive_manager or ParetoArchiveManager(capacity=max(20, population_size * 2))
        self.selector = selector or AdaptiveSelectionController(adaptive=True, seed=seed)
        self.crossover_operator = crossover_operator or SinglePointCrossover(
            reference_sequence=wildtype_sequence, seed=seed
        )
        self.crossover_rate = crossover_rate

    def evaluate_population(self, population: Population) -> None:
        """Evaluates novel individuals through TypedMultiObjectiveEvaluator or MultiObjectiveEvaluator + constraints."""
        unevaluated = [ind for ind in population.individuals if not ind.is_evaluated]
        if not unevaluated:
            return
        if self.typed_evaluator is not None:
            before_uniq = self.typed_evaluator.unique_evaluations
            self.typed_evaluator.evaluate_population(unevaluated)
            self.evaluations_count += self.typed_evaluator.unique_evaluations - before_uniq
        else:
            self.evaluator.evaluate_population(unevaluated)
            self.evaluations_count += len(unevaluated)

        self.constraint_engine.assess_population(unevaluated)
        for ind in unevaluated:
            self.lineage_tracker.record_individual(ind, operator=self.name)
        self.archive_manager.update(population.individuals)

    def generate_offspring(self, population: Population, n_offspring: int, gen_idx: int) -> List[Individual]:
        """Standard selection -> crossover -> mutation offspring generation."""
        offspring: List[Individual] = []
        attempts = 0
        max_attempts = max(n_offspring * 5, 20)
        while len(offspring) < n_offspring and attempts < max_attempts:
            attempts += 1
            if self.rng.random() < self.crossover_rate and len(population) >= 2:
                parents = self.selector.select(population, n_select=2)
                c1, c2 = self.crossover_operator.crossover(parents[0], parents[1], generation=gen_idx)
                for ch in (c1, c2):
                    if len(offspring) >= n_offspring:
                        break
                    muts = self.proposal_api.propose_candidates(parent=ch.sequence, n_candidates=1)
                    if muts:
                        offspring.append(
                            Individual(variant=muts[0], generation=gen_idx, parent_ids=[p.id for p in parents])
                        )
            else:
                p = self.selector.select(population, n_select=1)[0]
                muts = self.proposal_api.propose_candidates(parent=p.sequence, n_candidates=1)
                if muts:
                    offspring.append(Individual(variant=muts[0], generation=gen_idx, parent_ids=[p.id]))
        return offspring
