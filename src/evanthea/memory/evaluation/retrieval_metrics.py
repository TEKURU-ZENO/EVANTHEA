"""Phase 12.7 Retrieval diagnostics, explainability, and latency telemetry."""

from __future__ import annotations

from typing import Any, Dict, Sequence
import numpy as np

from evanthea.memory.semantic.schemas import MemoryRetrievalResult


def summarize_retrieval_diagnostics(results: Sequence[MemoryRetrievalResult]) -> Dict[str, Any]:
    """Computes retrieval coverage, average relevance, provenance breakdown, and latency."""
    if not results:
        return {
            "total_queries": 0,
            "hit_rate": 0.0,
            "mean_items_per_query": 0.0,
            "mean_confidence": 0.0,
            "mean_latency_ms": 0.0,
            "provenance_counts": {},
        }

    hits = sum(1 for r in results if len(r.items) > 0)
    n_items = [len(r.items) for r in results]
    confs = [r.confidence for r in results]
    lats = [r.latency_ms for r in results]
    prov: Dict[str, int] = {}
    for r in results:
        for k, v in r.provenance_counts.items():
            prov[k] = prov.get(k, 0) + int(v)

    return {
        "total_queries": len(results),
        "hit_rate": float(hits / len(results)),
        "mean_items_per_query": float(np.mean(n_items)),
        "mean_confidence": float(np.mean(confs)),
        "mean_latency_ms": float(np.mean(lats)),
        "provenance_counts": prov,
    }
