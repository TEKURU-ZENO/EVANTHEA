"""Phase 12.4: Lineage & Evolutionary Trajectory Memory extending existing LineageTracker."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.evolution.lineage import LineageTracker
from evanthea.memory.semantic.ontology import MemoryEvidenceStatus
from evanthea.memory.semantic.provenance import MemoryEvidenceProvenance, make_evidence_id
from evanthea.memory.semantic.schemas import LineageEvidence


class LineageTrajectoryMemory:
    """Extends LineageTracker with transition outcomes, operators applied, and trajectory retrieval."""

    def __init__(self, lineage_tracker: Optional[LineageTracker] = None) -> None:
        self.tracker = lineage_tracker if lineage_tracker is not None else LineageTracker()
        self._transitions: List[LineageEvidence] = []
        self._by_operator: Dict[Tuple[str, str], List[LineageEvidence]] = {}
        self._by_position: Dict[Tuple[str, int], List[LineageEvidence]] = {}

    def __len__(self) -> int:
        return len(self._transitions)

    def record_transition(
        self,
        target_id: str,
        parent_hash: str,
        child_hash: str,
        parent_mutations: Sequence[Mutation],
        child_mutations: Sequence[Mutation],
        operator_applied: str,
        parent_fitness: float,
        child_fitness: float,
        scale_std: float,
        is_feasible: bool,
        generation: int,
        budget_used: int,
        evidence_status: MemoryEvidenceStatus = "PREDICTED",
        source_name: str = "orchestrator_trajectory",
        assay_property: str = "fitness",
        uncertainty: float = 0.0,
    ) -> LineageEvidence:
        """Records a parent -> child transition along with fitness gain, operator & feasibility."""
        p_set = {m.to_string() for m in parent_mutations}
        added = [m for m in child_mutations if m.to_string() not in p_set]
        if not added:
            added = list(child_mutations)

        delta = float(child_fitness - parent_fitness)
        norm_delta = float(delta / max(scale_std, 1e-4))
        if not is_feasible:
            outcome = "infeasible"
        elif norm_delta > 0.05:
            outcome = "improving"
        elif norm_delta < -0.05:
            outcome = "deleterious"
        else:
            outcome = "neutral"

        traj_id = make_evidence_id("lin", target_id, parent_hash[:12], child_hash[:12], generation)
        prov = MemoryEvidenceProvenance(
            evidence_id=traj_id,
            evidence_status=evidence_status,
            source_name=source_name,
            target_id=target_id,
            assay_property=assay_property,
            sequence_background_hash=parent_hash,
            data_split_role="search_time",
            measurement_uncertainty=float(uncertainty),
            generation=generation,
        )
        ev = LineageEvidence(
            trajectory_id=traj_id,
            parent_hash=parent_hash,
            child_hash=child_hash,
            parent_mutations=sorted(p_set),
            added_mutations=[m.to_string() for m in added],
            operator_applied=operator_applied,
            parent_fitness=float(parent_fitness),
            child_fitness=float(child_fitness),
            delta_fitness=delta,
            normalized_delta=norm_delta,
            is_feasible=is_feasible,
            generation=generation,
            budget_used=budget_used,
            outcome_label=outcome,
            provenance=prov,
        )
        self._transitions.append(ev)
        self._by_operator.setdefault((target_id, operator_applied), []).append(ev)
        for m in added:
            self._by_position.setdefault((target_id, m.position_1based), []).append(ev)
        return ev

    def operator_success_summary(self, target_id: str) -> Dict[str, Dict[str, float]]:
        """Summarizes historical yield, feasibility rate, and mean normalized step gain per operator."""
        out: Dict[str, Dict[str, float]] = {}
        for (t_id, op), items in self._by_operator.items():
            if t_id != target_id or not items:
                continue
            gains = np.array([it.normalized_delta for it in items], dtype=np.float64)
            imp_rate = float(np.mean([1.0 if it.outcome_label == "improving" else 0.0 for it in items]))
            feas_rate = float(np.mean([1.0 if it.is_feasible else 0.0 for it in items]))
            out[op] = {
                "count": float(len(items)),
                "mean_normalized_delta": float(np.mean(gains)),
                "improving_rate": imp_rate,
                "feasibility_rate": feas_rate,
            }
        return out

    def query_similar_trajectories(
        self,
        target_id: str,
        mutations: Sequence[Mutation],
        top_k: int = 5,
    ) -> Tuple[float, float, List[LineageEvidence]]:
        """Retrieves historical transitions sharing mutated positions or context."""
        if not mutations:
            return 0.0, 0.0, []

        pos_set = {m.position_1based for m in mutations}
        mut_strs = {m.to_string() for m in mutations}
        cands_by_id: Dict[str, Tuple[LineageEvidence, float]] = {}

        for p in pos_set:
            for ev in self._by_position.get((target_id, p), []):
                if ev.trajectory_id in cands_by_id:
                    continue
                ev_muts = set(ev.parent_mutations) | set(ev.added_mutations)
                overlap = len(mut_strs & ev_muts)
                pos_overlap = len(pos_set & {int(s[1:-1]) for s in ev.added_mutations if len(s) >= 3 and s[1:-1].isdigit()})
                rel = float(0.65 * overlap + 0.35 * pos_overlap) * ev.provenance.provenance_weight
                if ev.is_feasible and rel > 0.0:
                    cands_by_id[ev.trajectory_id] = (ev, rel)

        if not cands_by_id:
            return 0.0, 0.0, []

        ranked = sorted(cands_by_id.values(), key=lambda x: x[1], reverse=True)[:top_k]
        denom = sum(w for _, w in ranked)
        if denom <= 1e-12:
            return 0.0, 0.0, [ev for ev, _ in ranked]
        signal = sum(w * ev.normalized_delta for ev, w in ranked) / denom
        max_w = ranked[0][1]
        conf = min(1.0, max_w * (1.0 - math.exp(-0.5 * len(ranked))))
        return float(signal), float(conf), [ev for ev, _ in ranked]
