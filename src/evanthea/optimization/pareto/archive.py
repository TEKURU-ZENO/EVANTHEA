"""Phase 13.2 Feasibility-Gated Pareto Archive Manager."""

from __future__ import annotations

from typing import List, Sequence

from evanthea.evolution.individual import Individual
from evanthea.evolution.pareto import calculate_crowding_distance
from evanthea.optimization.pareto.sorting import constrained_non_dominated_sort


class ParetoArchiveManager:
    """Maintains a bounded, hard-feasible non-dominated Pareto archive preserving diverse trade-offs."""

    def __init__(self, capacity: int = 50, require_hard_feasible: bool = True) -> None:
        self.capacity = max(1, capacity)
        self.require_hard_feasible = require_hard_feasible
        self.archive: List[Individual] = []
        self.history_hashes: List[set[str]] = []

    def update(self, candidates: Sequence[Individual]) -> List[Individual]:
        """Merges novel candidates into the Pareto archive, rejecting infeasible & dominated variants."""
        pool_map: dict[str, Individual] = {}
        for ind in list(self.archive) + list(candidates):
            if self.require_hard_feasible and not ind.is_feasible:
                continue
            if ind.objectives_vector is None:
                continue
            pool_map[ind.sequence_hash] = ind

        if not pool_map:
            self.history_hashes.append(set())
            return []

        pool = list(pool_map.values())
        fronts = constrained_non_dominated_sort(pool)
        front0 = fronts[0] if fronts else []
        if front0:
            calculate_crowding_distance(front0)
            front0.sort(key=lambda x: x.crowding_distance, reverse=True)
            self.archive = front0[: self.capacity]
        else:
            self.archive = []

        self.history_hashes.append({ind.sequence_hash for ind in self.archive})
        return list(self.archive)

    def stability_since_previous(self) -> float:
        """Jaccard stability [0, 1] between consecutive Pareto archive generations."""
        if len(self.history_hashes) < 2:
            return 0.0
        a, b = self.history_hashes[-2], self.history_hashes[-1]
        union = len(a | b)
        return float(len(a & b) / union) if union else 1.0
