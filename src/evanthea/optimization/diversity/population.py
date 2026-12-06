"""Phase 13.4 Population Diversity & Novelty Preservation Engine."""

from __future__ import annotations

from typing import Dict, List, Sequence

from evanthea.evolution.individual import Individual
from evanthea.memory.semantic.population_memory import compute_mutated_position_entropy
from evanthea.optimization.diversity.embedding import compute_embedding_cosine_diversity
from evanthea.optimization.diversity.sequence import compute_mean_hamming_diversity, count_sequence_clusters


class DiversityPreservationEngine:
    """Monitors sequence, site-entropy, cluster, and objective spread and recommends diversity pressure."""

    def __init__(self, collapse_hamming_threshold: float = 0.012, cluster_radius: int = 2) -> None:
        self.collapse_hamming_threshold = collapse_hamming_threshold
        self.cluster_radius = cluster_radius

    def measure(self, population: Sequence[Individual]) -> Dict[str, float]:
        if not population:
            return {
                "hamming_diversity": 0.0,
                "position_entropy": 0.0,
                "cluster_count": 0.0,
                "objective_spread_diversity": 0.0,
                "diversity_pressure": 0.0,
            }

        seqs = [ind.sequence for ind in population]
        ham = compute_mean_hamming_diversity(seqs)
        ent = compute_mutated_position_entropy(population)
        clusters = float(count_sequence_clusters(seqs, radius=self.cluster_radius))
        obj_vecs = [
            [0.0 if (x != x) else float(x) for x in ind.objectives_vector]
            for ind in population
            if ind.objectives_vector is not None
        ]
        obj_div = compute_embedding_cosine_diversity(obj_vecs) if len(obj_vecs) >= 2 else 0.0

        pressure = 0.0
        if ham < self.collapse_hamming_threshold or clusters <= 2.0:
            pressure = min(1.0, 0.5 + 0.5 * (1.0 - min(ham / max(self.collapse_hamming_threshold, 1e-6), 1.0)))
        elif ent < 0.45:
            pressure = 0.35

        return {
            "hamming_diversity": float(ham),
            "position_entropy": float(ent),
            "cluster_count": clusters,
            "objective_spread_diversity": float(obj_div),
            "diversity_pressure": float(pressure),
        }

    def select_diverse_survivors(
        self,
        candidates: Sequence[Individual],
        target_size: int,
        preserve_diversity: bool = True,
    ) -> List[Individual]:
        """Deduplicates identical sequences and balances Pareto rank with Hamming diversity spacing."""
        unique_pool = list({ind.sequence_hash: ind for ind in candidates}.values())
        if len(unique_pool) <= target_size or not preserve_diversity:
            ordered = sorted(
                unique_pool,
                key=lambda x: (
                    0 if x.is_feasible else 1,
                    x.rank if x.rank is not None else 999999,
                    -x.crowding_distance,
                ),
            )
            return ordered[:target_size]

        # Keep rank-0 feasible archive leaders first, then greedily maximize min Hamming distance among remainder
        ordered = sorted(
            unique_pool,
            key=lambda x: (
                0 if x.is_feasible else 1,
                x.rank if x.rank is not None else 999999,
                -x.crowding_distance,
            ),
        )
        m_len = len(ordered)
        seq_len = len(ordered[0].sequence)
        import numpy as np

        same_len = all(len(ind.sequence) == seq_len for ind in ordered)
        rank_pens = np.asarray(
            [(ind.rank if ind.rank is not None else 50) + (0 if ind.is_feasible else 25) for ind in ordered],
            dtype=np.float64,
        )
        if same_len and seq_len > 0:
            seq_mat = np.vstack([np.frombuffer(ind.sequence.encode("ascii"), dtype=np.uint8) for ind in ordered])
            chosen_idx = [0]
            remaining_mask = np.ones(m_len, dtype=bool)
            remaining_mask[0] = False
            min_h = np.sum(seq_mat != seq_mat[0], axis=1).astype(np.float64)

            while len(chosen_idx) < target_size and np.any(remaining_mask):
                scores = np.where(remaining_mask, -rank_pens + 0.40 * min_h, -1e18)
                best_idx = int(np.argmax(scores))
                chosen_idx.append(best_idx)
                remaining_mask[best_idx] = False
                d_new = np.sum(seq_mat != seq_mat[best_idx], axis=1).astype(np.float64)
                min_h = np.minimum(min_h, d_new)
            return [ordered[i] for i in chosen_idx]

        chosen: List[Individual] = [ordered[0]]
        remaining = ordered[1:]
        while len(chosen) < target_size and remaining:
            best_idx = 0
            best_score = -1e18
            for idx, cand in enumerate(remaining):
                rank_pen = (cand.rank if cand.rank is not None else 50) + (0 if cand.is_feasible else 25)
                min_d = min(
                    sum(1 for a, b in zip(cand.sequence, sel.sequence) if a != b) for sel in chosen
                )
                sc = -rank_pen + 0.40 * float(min_d)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
            chosen.append(remaining.pop(best_idx))
        return chosen
