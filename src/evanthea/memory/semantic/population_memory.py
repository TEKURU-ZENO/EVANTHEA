"""Phase 12.5A: Population Memory tracking diversity, Shannon entropy, Pareto movement & collapse."""

from __future__ import annotations

import math
from typing import Dict, List, Sequence
import numpy as np

from evanthea.evolution.individual import Individual
from evanthea.memory.semantic.schemas import PopulationSnapshot


def compute_mean_hamming_diversity(sequences: Sequence[str]) -> float:
    """Computes normalized pairwise Hamming distance across unique/population sequences."""
    n = len(sequences)
    if n < 2 or not sequences[0]:
        return 0.0
    L = len(sequences[0])
    # Cap O(N^2) pairwise checks at 40 representatives cleanly
    sample = list(sequences[:40])
    m = len(sample)
    total = 0.0
    pairs = 0
    for i in range(m):
        si = sample[i]
        for j in range(i + 1, m):
            sj = sample[j]
            diff = sum(1 for a, b in zip(si, sj) if a != b)
            total += diff / float(L)
            pairs += 1
    return float(total / pairs) if pairs else 0.0


def compute_mutated_position_entropy(individuals: Sequence[Individual]) -> float:
    """Computes normalized Shannon entropy across mutated residue positions in the population."""
    counts: Dict[int, int] = {}
    total = 0
    for ind in individuals:
        for m in ind.mutations:
            counts[m.position_1based] = counts.get(m.position_1based, 0) + 1
            total += 1
    if total == 0 or len(counts) <= 1:
        return 0.0
    probs = np.array([c / float(total) for c in counts.values()], dtype=np.float64)
    ent = float(-np.sum(probs * np.log(probs + 1e-12)))
    max_ent = math.log(len(counts))
    return float(ent / max_ent) if max_ent > 1e-12 else 0.0


class PopulationMemory:
    """Records generational snapshots and detects stagnation or diversity collapse."""

    def __init__(
        self,
        diversity_collapse_threshold: float = 0.025,
        entropy_collapse_threshold: float = 0.35,
        stagnation_trigger: int = 2,
    ) -> None:
        self.diversity_collapse_threshold = diversity_collapse_threshold
        self.entropy_collapse_threshold = entropy_collapse_threshold
        self.stagnation_trigger = stagnation_trigger
        self.snapshots: List[PopulationSnapshot] = []
        self._best_so_far: float = -1e18
        self._stagnation_streak: int = 0

    def record_generation(
        self,
        generation: int,
        individuals: Sequence[Individual],
        pareto_front_size: int = 0,
        hypervolume: float = 0.0,
        fitness_key: str = "predicted_fitness",
    ) -> PopulationSnapshot:
        """Captures population structure, diversity, entropy, and collapse state."""
        n = len(individuals)
        if n == 0:
            snap = PopulationSnapshot(generation=generation, population_size=0)
            self.snapshots.append(snap)
            return snap

        uniq_hashes = {ind.sequence_hash for ind in individuals}
        uniq_frac = float(len(uniq_hashes) / n)
        ham_div = compute_mean_hamming_diversity([ind.sequence for ind in individuals])
        pos_ent = compute_mutated_position_entropy(individuals)
        fits = [float(ind.objectives.get(fitness_key, 0.0)) for ind in individuals]
        best_f = float(max(fits))
        mean_f = float(np.mean(fits))
        std_f = float(np.std(fits))

        if best_f > self._best_so_far + 1e-6:
            self._best_so_far = best_f
            self._stagnation_streak = 0
        else:
            self._stagnation_streak += 1

        collapse = (
            (ham_div < self.diversity_collapse_threshold and generation >= 1)
            or (pos_ent < self.entropy_collapse_threshold and generation >= 2)
            or (self._stagnation_streak >= self.stagnation_trigger)
        )

        snap = PopulationSnapshot(
            generation=generation,
            population_size=n,
            unique_fraction=uniq_frac,
            mean_hamming_diversity=ham_div,
            position_entropy=pos_ent,
            best_fitness=best_f,
            mean_fitness=mean_f,
            fitness_std=std_f,
            pareto_front_size=pareto_front_size,
            hypervolume=float(hypervolume),
            stagnation_streak=self._stagnation_streak,
            collapse_detected=bool(collapse),
        )
        self.snapshots.append(snap)
        return snap

    def latest(self) -> PopulationSnapshot | None:
        return self.snapshots[-1] if self.snapshots else None
