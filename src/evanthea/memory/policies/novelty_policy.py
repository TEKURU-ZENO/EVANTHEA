"""Phase 12.6: Population-collapse-aware novelty & landscape exploration policy."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic.landscape_memory import LandscapeMemory
from evanthea.memory.semantic.population_memory import PopulationMemory
from evanthea.memory.semantic.schemas import SemanticMemoryConfig


class NoveltyExplorationPolicy:
    """Boosts underexplored landscape neighborhoods when PopulationMemory detects diversity collapse."""

    def __init__(
        self,
        config: SemanticMemoryConfig,
        population_memory: PopulationMemory,
        landscape_memory: LandscapeMemory,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.population_memory = population_memory
        self.landscape_memory = landscape_memory
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)

    def score_proposal(self, mutations: Sequence[Mutation]) -> float:
        if not self.config.enable_landscape_memory and not self.config.enable_population_memory:
            return 0.0
        if not mutations:
            return 0.0

        nov_score = 0.0
        if self.config.enable_landscape_memory:
            nov_score, _ = self.landscape_memory.query_novelty_priority(
                target_id=self.config.target_id,
                mutations=mutations,
            )

        weight = 0.15
        if self.config.enable_population_memory:
            latest = self.population_memory.latest()
            if latest is not None and latest.collapse_detected:
                weight += self.config.novelty_boost_on_collapse

        return float(weight * nov_score)
