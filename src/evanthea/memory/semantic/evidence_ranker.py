"""Provenance-aware evidence ranking and M3/M4 negative-control transformations."""

from __future__ import annotations

from typing import List
import numpy as np

from evanthea.memory.semantic.ontology import MemoryControlMode
from evanthea.memory.semantic.schemas import MemoryRetrievalItem


def rank_evidence_items(
    items: List[MemoryRetrievalItem],
    top_k: int = 8,
    control_mode: MemoryControlMode = "none",
    rng: np.random.Generator | None = None,
) -> List[MemoryRetrievalItem]:
    """Ranks retrieval items by combined biological relevance and provenance weight, or applies controls."""
    if not items:
        return []

    gen = rng if rng is not None else np.random.default_rng(42)

    if control_mode == "random_retrieval":
        # M3 control: sample randomly and break relevance correlation with a non-informative zero-mean signal
        perm = gen.permutation(len(items))
        chosen: List[MemoryRetrievalItem] = []
        for idx in perm[:top_k]:
            it = items[int(idx)]
            chosen.append(
                it.model_copy(
                    update={
                        "score": float(gen.normal(0.0, 0.35)),
                        "relevance": float(gen.uniform(0.05, 0.5)),
                        "summary": f"[RANDOMIZED_CONTROL] {it.summary}",
                    }
                )
            )
        return chosen

    if control_mode == "shuffled_evidence":
        # M4 control: permute observed biological effect scores across retrieved records
        scores = [it.score for it in items]
        perm = gen.permutation(len(scores))
        shuffled = [
            it.model_copy(
                update={
                    "score": float(scores[int(perm[i])]),
                    "summary": f"[SHUFFLED_BIOLOGY_CONTROL] {it.summary}",
                }
            )
            for i, it in enumerate(items)
        ]
        shuffled.sort(key=lambda x: x.relevance, reverse=True)
        return shuffled[:top_k]

    ordered = sorted(items, key=lambda x: x.relevance, reverse=True)
    return ordered[:top_k]
