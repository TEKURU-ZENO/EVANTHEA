"""Phase 13.2 Feasibility-Gated NSGA-II extending existing NSGA2Optimizer."""

from __future__ import annotations

from typing import Optional, Sequence

from evanthea.evolution.algorithms.nsga2 import NSGA2Optimizer
from evanthea.evolution.objectives import MultiObjectiveEvaluator
from evanthea.evolution.pareto import calculate_crowding_distance
from evanthea.evolution.population import Population
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.constraints.engine import BiologicalConstraintEngine
from evanthea.optimization.diversity.population import DiversityPreservationEngine
from evanthea.optimization.objectives.evaluator import TypedMultiObjectiveEvaluator
from evanthea.optimization.pareto.archive import ParetoArchiveManager
from evanthea.optimization.pareto.sorting import constrained_non_dominated_sort
from evanthea.optimization.selection import AdaptiveSelectionController


class FeasibilityNSGA2(NSGA2Optimizer):
    """Extends NSGA2Optimizer with hard/soft feasibility dominance, typed objectives, and Pareto archive."""

    def __init__(
        self,
        evaluator: MultiObjectiveEvaluator,
        proposal_api: CandidateProposalAPI,
        wildtype_sequence: str,
        population_size: int = 20,
        max_generations: int = 9,
        max_evaluations: Optional[int] = None,
        crossover_rate: float = 0.5,
        reference_point: Optional[Sequence[float]] = None,
        typed_evaluator: Optional[TypedMultiObjectiveEvaluator] = None,
        constraint_engine: Optional[BiologicalConstraintEngine] = None,
        diversity_engine: Optional[DiversityPreservationEngine] = None,
        archive_manager: Optional[ParetoArchiveManager] = None,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            evaluator=evaluator,
            proposal_api=proposal_api,
            wildtype_sequence=wildtype_sequence,
            population_size=population_size,
            max_generations=max_generations,
            max_evaluations=max_evaluations,
            crossover_rate=crossover_rate,
            selector=AdaptiveSelectionController(adaptive=False, seed=seed),
            reference_point=reference_point,
            seed=seed,
        )
        self.name = "FeasibilityNSGA-II"
        self.typed_evaluator = typed_evaluator
        self.constraint_engine = constraint_engine or BiologicalConstraintEngine(wildtype_sequence)
        self.diversity_engine = diversity_engine or DiversityPreservationEngine()
        self.archive_manager = archive_manager or ParetoArchiveManager(capacity=max(20, population_size * 2))

    def evaluate_population(self, population: Population) -> None:
        unevaluated = [ind for ind in population.individuals if not ind.is_evaluated]
        if not unevaluated:
            return
        if self.typed_evaluator is not None:
            before = self.typed_evaluator.unique_evaluations
            self.typed_evaluator.evaluate_population(unevaluated)
            self.evaluations_count += self.typed_evaluator.unique_evaluations - before
        else:
            super().evaluate_population(population)
        self.constraint_engine.assess_population(unevaluated)
        self.archive_manager.update(population.individuals)

    def step(self, population: Population) -> Population:
        fronts = constrained_non_dominated_sort(population.individuals)
        for front in fronts:
            calculate_crowding_distance(front)

        # Temporarily reuse parent NSGA2Optimizer step logic via constrained fronts for survival
        next_pop = super().step(population)
        r_fronts = constrained_non_dominated_sort(next_pop.individuals)
        survivors = []
        for front in r_fronts:
            calculate_crowding_distance(front)
            needed = self.population_size - len(survivors)
            if len(front) <= needed:
                survivors.extend(front)
            else:
                front.sort(key=lambda x: x.crowding_distance, reverse=True)
                survivors.extend(front[:needed])
                break
        self.archive_manager.update(survivors)
        return Population(individuals=survivors, generation=next_pop.generation)
