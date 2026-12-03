"""Phase 12.6: Interaction-aware proposal ranking policy exploiting positive epistasis & avoiding deadlocks."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic.interaction_memory import InteractionEpistasisMemory
from evanthea.memory.semantic.schemas import SemanticMemoryConfig


class EpistasisInteractionPolicy:
    """Scores multi-mutant combinations using learned pairwise/higher-order epistatic residuals."""

    def __init__(
        self,
        config: SemanticMemoryConfig,
        interaction_memory: InteractionEpistasisMemory,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.interaction_memory = interaction_memory
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)

    def score_proposal(self, mutations: Sequence[Mutation]) -> float:
        if not self.config.enable_interaction_memory or len(mutations) < 2:
            return 0.0

        est_residual, conf, matches = self.interaction_memory.query_combination(
            target_id=self.config.target_id,
            mutations=mutations,
        )
        if not matches or conf <= 0.0:
            return 0.0
        # Reward sign / magnitude_positive epistasis; penalize magnitude_negative
        return float(conf * est_residual)
