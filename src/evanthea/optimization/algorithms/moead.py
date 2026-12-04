"""Phase 13.7 MOEA/D (Tchebycheff Decomposition) & Fixed Weighted-Sum Scalarized Baseline."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence
import numpy as np

from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import MultiObjectiveEvaluator
from evanthea.evolution.population import Population
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.algorithms.base_mo import MultiObjectiveBaseAlgorithm
from evanthea.optimization.pareto.sorting import generate_das_dennis_reference_points


def _safe_vec(ind: Individual) -> np.ndarray:
    vec = ind.objectives_vector or []
    return np.asarray([0.0 if math.isnan(float(v)) else float(v) for v in vec], dtype=np.float64)


class MOEADOptimizer(MultiObjectiveBaseAlgorithm):
    """Multi-Objective Evolutionary Algorithm based on Tchebycheff Decomposition (Zhang & Li 2007)."""

    def __init__(
        self,
        evaluator: MultiObjectiveEvaluator,
        proposal_api: CandidateProposalAPI,
        wildtype_sequence: str,
        population_size: int = 20,
        max_generations: int = 9,
        max_evaluations: Optional[int] = None,
        neighborhood_size: int = 6,
        reference_point: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            name="MOEA/D",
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
        m_dim = len(evaluator.objectives)
        raw_weights = generate_das_dennis_reference_points(n_objectives=m_dim, p_divisions=3)
        if len(raw_weights) >= population_size:
            idx = np.linspace(0, len(raw_weights) - 1, population_size, dtype=int)
            self.weights = raw_weights[idx]
        else:
            repeats = (population_size + len(raw_weights) - 1) // len(raw_weights)
            self.weights = np.tile(raw_weights, (repeats, 1))[:population_size]

        self.neighborhood_size = min(max(2, neighborhood_size), population_size)
        # Neighbor weight indices per subproblem i
        dist_w = np.linalg.norm(self.weights[:, None, :] - self.weights[None, :, :], axis=2)
        self.neighbors = [np.argsort(dist_w[i])[: self.neighborhood_size].tolist() for i in range(population_size)]
        self.ideal_point: Optional[np.ndarray] = None

    def tchebycheff(self, ind: Individual, weight: np.ndarray, ideal: np.ndarray) -> float:
        """Evaluates g^te(x | lambda, z*) where lower is strictly better."""
        feas_pen = 0.0 if ind.is_feasible else 100.0
        f = _safe_vec(ind)
        diff = np.abs(ideal - f)
        w = np.maximum(weight, 1e-4)
        return float(np.max(w * diff) + feas_pen)

    def _update_ideal(self, individuals: Sequence[Individual]) -> np.ndarray:
        pts = np.asarray([_safe_vec(ind) for ind in individuals], dtype=np.float64)
        cur_max = np.max(pts, axis=0)
        self.ideal_point = cur_max if self.ideal_point is None else np.maximum(self.ideal_point, cur_max)
        return self.ideal_point

    def update_subproblems(self, subpop: List[Individual], offspring: Sequence[Individual]) -> List[Individual]:
        """Updates subproblem neighborhoods with offspring improving Tchebycheff scalarization."""
        ideal = self._update_ideal(list(subpop) + list(offspring))
        updated = list(subpop[: len(self.weights)])
        while len(updated) < len(self.weights):
            updated.append(updated[len(updated) % len(subpop)])

        for i in range(len(self.weights)):
            cand = offspring[i % len(offspring)]
            for n_idx in self.neighbors[i]:
                if self.tchebycheff(cand, self.weights[n_idx], ideal) < self.tchebycheff(
                    updated[n_idx], self.weights[n_idx], ideal
                ):
                    updated[n_idx] = cand
        return updated

    def step(self, population: Population) -> Population:
        gen_idx = population.generation + 1
        offspring = self.generate_offspring(population, self.population_size, gen_idx)
        q_pop = Population(individuals=offspring, generation=gen_idx)
        self.evaluate_population(q_pop)

        survivors = self.update_subproblems(population.individuals, offspring)
        self.archive_manager.update(survivors + offspring)
        return Population(individuals=survivors, generation=gen_idx)


class WeightedSumBaseline(MultiObjectiveBaseAlgorithm):
    """Fixed linear weighted-sum scalarizer baseline (contrasts Pareto fronts vs fixed scalarization)."""

    def __init__(
        self,
        evaluator: MultiObjectiveEvaluator,
        proposal_api: CandidateProposalAPI,
        wildtype_sequence: str,
        population_size: int = 20,
        max_generations: int = 9,
        max_evaluations: Optional[int] = None,
        objective_weights: Optional[Sequence[float]] = None,
        reference_point: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            name="WeightedSum",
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
        ws = list(objective_weights) if objective_weights else [o.weight for o in evaluator.objectives]
        s = sum(ws) or 1.0
        self.weights = np.asarray([w / s for w in ws], dtype=np.float64)

    def scalar_score(self, ind: Individual) -> float:
        feas_pen = 0.0 if ind.is_feasible else -100.0
        return float(np.dot(self.weights, _safe_vec(ind)) + feas_pen)

    def step(self, population: Population) -> Population:
        gen_idx = population.generation + 1
        offspring = self.generate_offspring(population, self.population_size, gen_idx)
        q_pop = Population(individuals=offspring, generation=gen_idx)
        self.evaluate_population(q_pop)

        pool = list({ind.sequence_hash: ind for ind in (population.individuals + offspring)}.values())
        pool.sort(key=self.scalar_score, reverse=True)
        survivors = pool[: self.population_size]
        self.archive_manager.update(survivors)
        return Population(individuals=survivors, generation=gen_idx)
