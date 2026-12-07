"""Phase 16.5 Diverse Batch Candidate Selector & Exact Deduplicator."""

from __future__ import annotations

from typing import List, Sequence, Set, Tuple
import numpy as np


class BatchDiversitySelector:
    """Selects non-duplicate, diverse top-k batches balancing acquisition score and sequence spread."""

    def __init__(self, diversity_weight: float = 0.25) -> None:
        self.diversity_weight = float(np.clip(diversity_weight, 0.0, 0.95))

    def select_batch(
        self,
        candidate_indices: Sequence[int],
        candidate_sequences: Sequence[str],
        candidate_hashes: Sequence[str],
        acquisition_scores: Sequence[float],
        evaluated_hashes: Set[str],
        batch_size: int,
    ) -> List[int]:
        """Greedily picks `batch_size` deduplicated candidates with score + MinDist dispersion."""
        eligible = [
            i
            for i in range(len(candidate_indices))
            if candidate_hashes[i] not in evaluated_hashes
        ]
        if not eligible or batch_size <= 0:
            return []

        raw_s = np.asarray([float(acquisition_scores[i]) for i in eligible], dtype=np.float64)
        s_span = float(np.max(raw_s) - np.min(raw_s))
        norm_s = (raw_s - np.min(raw_s)) / s_span if s_span > 1e-12 else np.ones_like(raw_s)

        if self.diversity_weight <= 1e-6 or len(eligible) <= batch_size:
            order = np.argsort(-norm_s)[:batch_size]
            return [candidate_indices[eligible[int(idx)]] for idx in order]

        chosen_local: List[int] = [int(np.argmax(norm_s))]
        chosen_arrs: List[np.ndarray] = [
            np.frombuffer(candidate_sequences[eligible[chosen_local[0]]].encode("ascii", errors="ignore"), dtype=np.uint8)
        ]
        cand_arrs = {
            pos: np.frombuffer(candidate_sequences[eligible[pos]].encode("ascii", errors="ignore"), dtype=np.uint8)
            for pos in range(len(eligible))
        }
        remaining = set(range(len(eligible))) - {chosen_local[0]}

        while len(chosen_local) < min(batch_size, len(eligible)) and remaining:
            best_pos = -1
            best_val = -1e18
            for pos in remaining:
                q_arr = cand_arrs[pos]
                seq_len = max(len(q_arr), 1)
                min_dist = min(
                    float(np.count_nonzero(q_arr != c_arr) / seq_len)
                    if q_arr.shape == c_arr.shape
                    else 1.0
                    for c_arr in chosen_arrs
                )
                # Normalize Hamming scale ~ [0, 0.15] -> [0, 1] for 1-4 mutations
                div_norm = min(1.0, min_dist * 25.0)
                val = (1.0 - self.diversity_weight) * float(norm_s[pos]) + self.diversity_weight * div_norm
                if val > best_val:
                    best_val = val
                    best_pos = pos
            if best_pos < 0:
                break
            chosen_local.append(best_pos)
            chosen_arrs.append(cand_arrs[best_pos])
            remaining.remove(best_pos)

        return [candidate_indices[eligible[pos]] for pos in chosen_local]
