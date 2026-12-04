"""Phase 13.5 Adaptive Selection Pressure Controller integrating fitness, Pareto rank & diversity."""

from __future__ import annotations

from typing import List, Literal, Optional
import numpy as np

from evanthea.evolution.individual import Individual
from evanthea.evolution.population import Population
from evanthea.evolution.selection import ParentSelector, TournamentSelector
from evanthea.optimization.pareto.dominance import constraint_dominates

SelectionRegime = Literal["pareto_crowded", "feasible_fitness", "diversity_exploratory", "uniform_random"]


class AdaptiveSelectionController(ParentSelector):
    """Dynamically adapts parent selection regime to convergence state and population diversity."""

    def __init__(
        self,
        adaptive: bool = True,
        tournament_size: int = 2,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(seed=seed)
        self.adaptive = adaptive
        self.tournament_size = max(1, tournament_size)
        self.current_regime: SelectionRegime = "pareto_crowded"
        self.diversity_pressure: float = 0.0
        self.stagnation_generations: int = 0
        self._crowded_selector = TournamentSelector(
            tournament_size=self.tournament_size,
            use_crowding=True,
            seed=seed,
        )

    def update_state(
        self,
        diversity_pressure: float,
        stagnation_generations: int,
    ) -> SelectionRegime:
        """Updates active selection pressure regime based on search telemetry."""
        self.diversity_pressure = float(np.clip(diversity_pressure, 0.0, 1.0))
        self.stagnation_generations = max(0, stagnation_generations)

        if not self.adaptive:
            self.current_regime = "pareto_crowded"
            return self.current_regime

        if self.diversity_pressure >= 0.60 or self.stagnation_generations >= 3:
            self.current_regime = "diversity_exploratory"
        elif self.stagnation_generations == 0 and self.diversity_pressure < 0.20:
            self.current_regime = "pareto_crowded"
        else:
            self.current_regime = "feasible_fitness"
        return self.current_regime

    def select(self, population: Population, n_select: int = 2) -> List[Individual]:
        if len(population) == 0:
            raise ValueError("Cannot select from empty population.")
        inds = population.individuals

        if self.current_regime == "uniform_random":
            chosen = self.rng.choice(len(inds), size=n_select, replace=True)
            return [inds[int(i)] for i in chosen]

        selected: List[Individual] = []
        for _ in range(n_select):
            k = min(self.tournament_size, len(inds))
            cand_idx = self.rng.choice(len(inds), size=k, replace=False)
            cands = [inds[int(i)] for i in cand_idx]

            if self.current_regime == "diversity_exploratory":
                # Balance Pareto feasibility with rare sequence novelty (higher Hamming distance + crowding)
                winner = max(
                    cands,
                    key=lambda x: (
                        1.0 if x.is_feasible else -2.0,
                        -(x.rank if x.rank is not None else 99),
                        len(x.mutations),
                        x.crowding_distance if np.isfinite(x.crowding_distance) else 5.0,
                    ),
                )
            elif self.current_regime == "feasible_fitness":
                # Tight constrained Pareto comparison favoring Rank 0 & primary predicted_function
                winner = cands[0]
                for ch in cands[1:]:
                    if constraint_dominates(ch, winner):
                        winner = ch
                    elif not constraint_dominates(winner, ch):
                        f_ch = float(ch.fitness_values.get("predicted_function", 0.0))
                        f_w = float(winner.fitness_values.get("predicted_function", 0.0))
                        if f_ch > f_w:
                            winner = ch
            else:
                # Strict constrained crowded comparison
                winner = cands[0]
                for ch in cands[1:]:
                    if constraint_dominates(ch, winner):
                        winner = ch
                    elif not constraint_dominates(winner, ch) and ch.crowding_distance > winner.crowding_distance:
                        winner = ch

            selected.append(winner)
        return selected
