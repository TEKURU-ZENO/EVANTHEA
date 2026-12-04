"""Phase 13.7 SPEA2 Optimizer (Strength Pareto Evolutionary Algorithm 2)."""

from __future__ import annotations

import math
from typing import List, Optional, Sequence
import numpy as np

from evanthea.evolution.individual import Individual
from evanthea.evolution.objectives import MultiObjectiveEvaluator
from evanthea.evolution.population import Population
from evanthea.mutation.proposals import CandidateProposalAPI
from evanthea.optimization.algorithms.base_mo import MultiObjectiveBaseAlgorithm
from evanthea.optimization.pareto.dominance import constraint_dominates


def _spea2_fitness_scores(individuals: Sequence[Individual], k_nearest: int = 4) -> np.ndarray:
    """Computes exact SPEA2 fitness F(i) = R(i) + D(i), where lower F(i) is strictly better."""
    n = len(individuals)
    if n == 0:
        return np.empty(0, dtype=np.float64)

    dom_mat = np.zeros((n, n), dtype=bool)
    strength = np.zeros(n, dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j and constraint_dominates(individuals[i], individuals[j]):
                dom_mat[i, j] = True
                strength[i] += 1.0

    raw_fit = np.zeros(n, dtype=np.float64)
    for i in range(n):
        raw_fit[i] = float(np.sum(strength[dom_mat[:, i]]))

    pts = np.asarray(
        [
            [0.0 if math.isnan(float(v)) else float(v) for v in (ind.objectives_vector or [])]
            for ind in individuals
        ],
        dtype=np.float64,
    )
    if pts.ndim != 2 or pts.shape[0] <= 1:
        return raw_fit

    diff = pts[:, None, :] - pts[None, :, :]
    dist_mat = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(dist_mat, np.inf)
    sorted_dists = np.sort(dist_mat, axis=1)
    k_idx = min(max(1, k_nearest) - 1, max(0, sorted_dists.shape[1] - 1))
    sigma_k = sorted_dists[:, k_idx]
    density = 1.0 / (sigma_k + 2.0)
    return raw_fit + density


class SPEA2Optimizer(MultiObjectiveBaseAlgorithm):
    """Strength Pareto EA 2 maintaining strength/density fitness & distance-truncated archive."""

    def __init__(
        self,
        evaluator: MultiObjectiveEvaluator,
        proposal_api: CandidateProposalAPI,
        wildtype_sequence: str,
        population_size: int = 20,
        max_generations: int = 9,
        max_evaluations: Optional[int] = None,
        archive_size: Optional[int] = None,
        k_nearest: int = 4,
        reference_point: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
        **kwargs,
    ) -> None:
        super().__init__(
            name="SPEA2",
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
        self.archive_size = archive_size or population_size
        self.k_nearest = k_nearest

    def select_environmental(self, combined: List[Individual], archive_size: int) -> List[Individual]:
        """Selects exact archive members via SPEA2 fitness (<1.0 non-dominated) + k-NN truncation."""
        uniq = list({ind.sequence_hash: ind for ind in combined}.values())
        if len(uniq) <= archive_size:
            return uniq

        scores = _spea2_fitness_scores(uniq, k_nearest=self.k_nearest)
        for ind, sc in zip(uniq, scores):
            ind.rank = 0 if sc < 1.0 else int(sc)
            ind.crowding_distance = float(1.0 / (sc + 1e-6))

        non_dom = [ind for ind, sc in zip(uniq, scores) if sc < 1.0]
        if len(non_dom) == archive_size:
            return non_dom

        if len(non_dom) < archive_size:
            ordered = sorted(zip(uniq, scores), key=lambda x: x[1])
            return [ind for ind, _ in ordered[:archive_size]]

        # Archive truncation: iteratively drop the most crowded member (smallest nearest-neighbor distance)
        remaining = list(non_dom)
        while len(remaining) > archive_size:
            pts = np.asarray(
                [
                    [0.0 if math.isnan(float(v)) else float(v) for v in (ind.objectives_vector or [])]
                    for ind in remaining
                ],
                dtype=np.float64,
            )
            diff = pts[:, None, :] - pts[None, :, :]
            dmat = np.linalg.norm(diff, axis=2)
            np.fill_diagonal(dmat, np.inf)
            min_d = np.min(dmat, axis=1)
            drop_i = int(np.argmin(min_d))
            remaining.pop(drop_i)
        return remaining

    def step(self, population: Population) -> Population:
        gen_idx = population.generation + 1
        offspring = self.generate_offspring(population, self.population_size, gen_idx)
        q_pop = Population(individuals=offspring, generation=gen_idx)
        self.evaluate_population(q_pop)

        combined = population.individuals + offspring
        survivors = self.select_environmental(combined, self.archive_size)
        self.archive_manager.update(survivors)
        return Population(individuals=survivors, generation=gen_idx)
