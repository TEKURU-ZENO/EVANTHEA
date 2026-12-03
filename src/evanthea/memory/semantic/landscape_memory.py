"""Phase 12.5B: Fitness Landscape Memory clustering explored neighborhoods & unexplored regions."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from evanthea.data.schemas import Mutation
from evanthea.memory.semantic.ontology import MemoryEvidenceStatus
from evanthea.memory.semantic.provenance import MemoryEvidenceProvenance, make_evidence_id
from evanthea.memory.semantic.schemas import LandscapeRegion


class LandscapeMemory:
    """Tracks explored landscape clusters, sample density, and high-potential underexplored regions."""

    def __init__(self, cluster_radius: int = 2) -> None:
        self.cluster_radius = max(1, cluster_radius)
        self._regions: Dict[Tuple[str, str], LandscapeRegion] = {}
        self._by_target: Dict[str, List[LandscapeRegion]] = {}
        self._position_visit_counts: Dict[Tuple[str, int], int] = {}

    def __len__(self) -> int:
        return len(self._regions)

    def all_regions(self, target_id: Optional[str] = None) -> List[LandscapeRegion]:
        if target_id is None:
            return list(self._regions.values())
        return list(self._by_target.get(target_id, []))

    @staticmethod
    def _region_key(mutations: Sequence[Mutation]) -> Tuple[str, List[int]]:
        if not mutations:
            return "WT", []
        ordered_pos = sorted({m.position_1based for m in mutations})
        # Anchor cluster by primary sorted mutated sites (neighborhood basin)
        return ":".join(str(p) for p in ordered_pos), ordered_pos

    def record_visit(
        self,
        target_id: str,
        sequence_hash: str,
        mutations: Sequence[Mutation],
        fitness: float,
        uncertainty: float,
        evidence_status: MemoryEvidenceStatus = "PREDICTED",
        source_name: str = "landscape_cluster",
        assay_property: str = "fitness",
        generation: int = 0,
    ) -> LandscapeRegion:
        """Assigns an evaluated variant to its landscape neighborhood cluster and updates density/priority."""
        for m in mutations:
            pk = (target_id, m.position_1based)
            self._position_visit_counts[pk] = self._position_visit_counts.get(pk, 0) + 1

        reg_id_raw, anchors = self._region_key(mutations)
        reg_key = (target_id, reg_id_raw)
        mut_strs = [m.to_string() for m in sorted(mutations, key=lambda x: x.position_1based)]
        ev_id = make_evidence_id("lnd", target_id, reg_id_raw)
        prov = MemoryEvidenceProvenance(
            evidence_id=ev_id,
            evidence_status=evidence_status,
            source_name=source_name,
            target_id=target_id,
            assay_property=assay_property,
            sequence_background_hash=sequence_hash,
            data_split_role="search_time",
            measurement_uncertainty=float(uncertainty),
            generation=generation,
        )

        if reg_key in self._regions:
            prev = self._regions[reg_key]
            n_new = prev.sample_count + 1
            best_f = max(prev.best_fitness, float(fitness))
            mean_f = (prev.mean_fitness * prev.sample_count + float(fitness)) / n_new
            unc_m = (prev.uncertainty_mean * prev.sample_count + float(uncertainty)) / n_new
            improved = float(fitness) > prev.best_fitness + 1e-6
            stag = 0.0 if improved else (prev.stagnation_score + 1.0)
            # Novelty & potential balance: penalize over-sampled stagnant basins
            priority = float((best_f + 0.5 * unc_m) / (1.0 + 0.25 * n_new + 0.20 * stag))
            upd = prev.model_copy(
                update={
                    "sample_count": n_new,
                    "best_fitness": best_f,
                    "mean_fitness": float(mean_f),
                    "uncertainty_mean": float(unc_m),
                    "stagnation_score": stag,
                    "exploration_priority": priority,
                }
            )
            self._regions[reg_key] = upd
            self._sync_list(target_id, upd)
            return upd

        priority = float(fitness + 0.5 * uncertainty)
        reg = LandscapeRegion(
            region_id=reg_id_raw,
            centroid_mutations=mut_strs,
            centroid_hash=sequence_hash,
            anchor_positions=anchors,
            sample_count=1,
            best_fitness=float(fitness),
            mean_fitness=float(fitness),
            uncertainty_mean=float(uncertainty),
            stagnation_score=0.0,
            exploration_priority=priority,
            provenance=prov,
        )
        self._regions[reg_key] = reg
        self._by_target.setdefault(target_id, []).append(reg)
        return reg

    def _sync_list(self, target_id: str, updated: LandscapeRegion) -> None:
        lst = self._by_target.get(target_id, [])
        for i, item in enumerate(lst):
            if item.region_id == updated.region_id:
                lst[i] = updated
                return

    def query_novelty_priority(
        self,
        target_id: str,
        mutations: Sequence[Mutation],
    ) -> Tuple[float, List[LandscapeRegion]]:
        """Scores how underexplored yet promising a variant's neighborhood is."""
        reg_raw, pos_list = self._region_key(mutations)
        exact = self._regions.get((target_id, reg_raw))

        # Mean site visitation density
        visit_counts = [self._position_visit_counts.get((target_id, p), 0) for p in pos_list]
        mean_visits = sum(visit_counts) / float(len(visit_counts)) if visit_counts else 0.0
        unexplored_bonus = 1.0 / math.sqrt(1.0 + mean_visits)

        if exact is not None:
            # Penalize heavily saturated or stagnant regions relative to fresh sites
            density_penalty = min(0.85, 0.15 * exact.sample_count + 0.10 * exact.stagnation_score)
            score = float(unexplored_bonus - density_penalty)
            return score, [exact]

        # Neighborhood matching within cluster_radius over anchor positions
        pos_set = set(pos_list)
        nearby: List[LandscapeRegion] = []
        for reg in self._by_target.get(target_id, []):
            if pos_set and reg.anchor_positions:
                sym_diff = len(pos_set.symmetric_difference(reg.anchor_positions))
                if sym_diff <= self.cluster_radius:
                    nearby.append(reg)
        nearby.sort(key=lambda r: r.exploration_priority, reverse=True)
        return float(unexplored_bonus), nearby[:5]
