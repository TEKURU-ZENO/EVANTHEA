"""Phase 12.6: Lineage-informed evolutionary trajectory & crossover guidance policy."""

from __future__ import annotations

from typing import Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic.lineage_memory import LineageTrajectoryMemory
from evanthea.memory.semantic.schemas import SemanticMemoryConfig


class LineageGuidancePolicy:
    """Scores mutation proposals by historical trajectory fitness progression & feasibility."""

    def __init__(
        self,
        config: SemanticMemoryConfig,
        lineage_memory: LineageTrajectoryMemory,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.lineage_memory = lineage_memory
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)

    def score_proposal(self, mutations: Sequence[Mutation]) -> float:
        if not self.config.enable_lineage_memory or not mutations:
            return 0.0

        signal, conf, recs = self.lineage_memory.query_similar_trajectories(
            target_id=self.config.target_id,
            mutations=mutations,
            top_k=5,
        )
        if not recs:
            return 0.0
        # Down-weight directions whose recent trajectories frequently stalled or turned deleterious
        n_bad = sum(1 for r in recs if r.outcome_label in {"deleterious", "infeasible"})
        penalty = self.config.lineage_stagnation_penalty * (n_bad / float(len(recs)))
        return float(conf * signal - penalty)
