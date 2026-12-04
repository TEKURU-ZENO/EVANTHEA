"""Phase 13.4 Sequence-level diversity & connected-cluster metrics reusing population_memory."""

from __future__ import annotations

from typing import List, Sequence

from evanthea.memory.semantic.population_memory import compute_mean_hamming_diversity


def count_sequence_clusters(sequences: Sequence[str], radius: int = 2) -> int:
    """Counts connected components under Hamming radius <= radius across unique sequences."""
    uniq = list(dict.fromkeys(sequences))
    n = len(uniq)
    if n == 0:
        return 0
    visited = [False] * n
    clusters = 0

    for i in range(n):
        if visited[i]:
            continue
        clusters += 1
        stack = [i]
        visited[i] = True
        while stack:
            curr = stack.pop()
            sc = uniq[curr]
            for j in range(n):
                if not visited[j]:
                    diff = 0
                    sj = uniq[j]
                    for a, b in zip(sc, sj):
                        if a != b:
                            diff += 1
                            if diff > radius:
                                break
                    if diff <= radius:
                        visited[j] = True
                        stack.append(j)
    return clusters


__all__ = ["compute_mean_hamming_diversity", "count_sequence_clusters"]
