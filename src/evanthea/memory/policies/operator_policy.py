"""Phase 12.6: Adaptive search-operator selection policy driven by trajectory yield & population state."""

from __future__ import annotations

from typing import Literal

from evanthea.memory.semantic.lineage_memory import LineageTrajectoryMemory
from evanthea.memory.semantic.population_memory import PopulationMemory
from evanthea.memory.semantic.schemas import SemanticMemoryConfig

RecommendedOperatorMode = Literal["exploit_mutation", "epistatic_recombine", "novelty_jump"]


class AdaptiveOperatorSelectionPolicy:
    """Selects between local contextual exploitation, epistatic recombination & novelty jumping."""

    def __init__(
        self,
        config: SemanticMemoryConfig,
        lineage_memory: LineageTrajectoryMemory,
        population_memory: PopulationMemory,
    ) -> None:
        self.config = config
        self.lineage_memory = lineage_memory
        self.population_memory = population_memory

    def recommend_mode(self) -> RecommendedOperatorMode:
        if self.config.enable_population_memory:
            snap = self.population_memory.latest()
            if snap is not None and snap.collapse_detected:
                return "novelty_jump"

        if self.config.enable_lineage_memory:
            summary = self.lineage_memory.operator_success_summary(self.config.target_id)
            if summary:
                # Prefer epistatic recombination if crossover trajectories yield higher gains
                cross_stats = summary.get("semantic_recombine") or summary.get("adaptive_closed_loop")
                if cross_stats and cross_stats.get("improving_rate", 0.0) >= 0.35:
                    return "epistatic_recombine"

        return "exploit_mutation"
