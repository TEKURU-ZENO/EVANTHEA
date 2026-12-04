"""Phase 13.4 Representation / objective-space diversity metrics."""

from __future__ import annotations

from typing import Sequence
import numpy as np


def compute_embedding_cosine_diversity(vectors: Sequence[Sequence[float]]) -> float:
    """Computes mean pairwise cosine distance (1 - cosine_similarity) across vectors."""
    n = len(vectors)
    if n < 2:
        return 0.0
    mat = np.asarray(vectors, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[1] == 0:
        return 0.0
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = np.where(norms > 1e-12, mat / np.where(norms > 1e-12, norms, 1.0), 0.0)
    sim = safe @ safe.T
    iu = np.triu_indices(n, k=1)
    if len(iu[0]) == 0:
        return 0.0
    dists = 1.0 - np.clip(sim[iu], -1.0, 1.0)
    return float(np.mean(dists))
