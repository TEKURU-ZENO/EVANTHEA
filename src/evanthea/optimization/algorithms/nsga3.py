"""Phase 13.2 NSGA-III Optimizer using structured Das-Dennis reference-point niching."""

from __future__ import annotations

from typing import List, Optional, Sequence

from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import MultiObjectiveEvaluator
from evanthea.evolution.population import Population
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.algorithms.base_mo import MultiObjectiveBaseAlgorithm
from evanthea.optimization.pareto.sorting import (
    constrained_non_dominated_sort,
    generate_das_dennis_reference_points,
    nsga3_niching_select,
)


class NSGA3Optimizer(MultiObjectiveBaseAlgorithm):
    """Reference-point non-dominated sorting GA-III (Deb & Jain 2014) for >= 3 objectives."""

    def __init__(
        self,
        evaluator: MultiObjectiveEvaluator,
        proposal_api: CandidateProposalAPI,
        wildtype_sequence: str,
        population_size: int = 20,
        max_generations: int = 9,
        max_evaluations: Optional[int] = None,
        reference_partitions: int = 4,
        reference_point: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            name="NSGA-III",
            evaluator=evaluator,
            proposal_api=proposal_api,
            wildtype_sequence=wildtype_sequence,
            population_size=population_size,
            max_generations=max_generations,
            max_evaluations=max_evaluations,
            reference_point=reference_point,
            seed=seed,
            **kwargs,
        )
        self.ref_points = generate_das_dennis_reference_points(
            n_objectives=len(evaluator.objectives),
            p_divisions=reference_partitions,
        )

    def select_survivors(self, combined: List[Individual], target_size: int) -> List[Individual]:
        """Performs constrained non-dominated sorting + reference-point niching on last front."""
        fronts = constrained_non_dominated_sort(combined)
        chosen: List[Individual] = []
        last_front: List[Individual] = []

        for front in fronts:
            if len(chosen) + len(front) <= target_size:
                chosen.extend(front)
            else:
                last_front = front
                break

        if len(chosen) < target_size and last_front:
            chosen = nsga3_niching_select(
                already_selected=chosen,
                last_front=last_front,
                target_size=target_size,
                reference_points=self.ref_points,
                seed=self.seed or 42,
            )
        return chosen[:target_size]

    def step(self, population: Population) -> Population:
        gen_idx = population.generation + 1
        offspring = self.generate_offspring(population, self.population_size, gen_idx)
        q_pop = Population(individuals=offspring, generation=gen_idx)
        self.evaluate_population(q_pop)

        combined = population.individuals + offspring
        survivors = self.select_survivors(combined, self.population_size)
        self.archive_manager.update(survivors)
        return Population(individuals=survivors, generation=gen_idx)
