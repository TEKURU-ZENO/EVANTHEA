"""Phase 12.6: Context-dependent mutation recommendation policy."""

from __future__ import annotations

import math
from typing import Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic.mutation_memory import ContextualMutationMemory
from evanthea.memory.semantic.schemas import SemanticMemoryConfig
from evanthea.mutation.point_mutations import BLOSUM62_MATRIX


class ContextualMutationPolicy:
    """Scores candidate mutations using background-conditioned MutationEvidence + UCB exploration."""

    def __init__(
        self,
        config: SemanticMemoryConfig,
        mutation_memory: ContextualMutationMemory,
        rng: np.random.Generator | None = None,
    ) -> None:
        self.config = config
        self.mutation_memory = mutation_memory
        self.rng = rng if rng is not None else np.random.default_rng(config.seed)

    def score_proposal(
        self,
        mutations: Sequence[Mutation],
        parent_background: Sequence[Mutation] = (),
    ) -> float:
        if not self.config.enable_mutation_memory or not mutations:
            return 0.0

        total = 0.0
        n_mem = max(len(self.mutation_memory), 1)
        log_n = math.log(n_mem + 2.0)

        for m in mutations:
            bg = [x for x in mutations if x.position_1based != m.position_1based] or list(parent_background)
            eff, conf, matched = self.mutation_memory.query_context(
                target_id=self.config.target_id,
                mutation=m,
                parent_background=bg,
                top_k=6,
            )
            blosum = float(BLOSUM62_MATRIX.get((m.ref_residue, m.mut_residue), -3.0))
            if matched and conf > 0.0:
                cnt = sum(r.evidence_count for r, _ in matched)
                ucb = self.config.mutation_ucb_weight * math.sqrt(log_n / (cnt + 1.0))
                total += conf * eff + 0.05 * blosum + 0.12 * ucb
            else:
                total += 0.08 * blosum + 0.20 * self.config.mutation_ucb_weight * math.sqrt(log_n)

        return float(total / math.sqrt(max(len(mutations), 1)))
