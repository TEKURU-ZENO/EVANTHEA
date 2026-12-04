"""Phase 13.6 Semantic Memory Policy for Multi-Objective Trade-Off Learning & Pareto Guidance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple
import numpy as np
from pydantic import BaseModel, Field

from evanthea.data.schemas import Mutation
from evanthea.evolution.individual import Individual
from evanthea.memory.semantic.ontology import MemoryEvidenceStatus

if TYPE_CHECKING:
    from evanthea.memory.semantic.memory_orchestrator import SemanticMemoryOrchestrator


class TradeoffRecord(BaseModel):
    """Tracks how a mutation/combination alters competing objectives, explicitly preserving provenance."""

    mutation_key: str
    target_id: str
    evidence_status: MemoryEvidenceStatus
    objective_deltas: Dict[str, float] = Field(default_factory=dict)
    n_observations: int = 1
    is_pareto_improving: bool = False
    is_tradeoff: bool = False


class MultiObjectiveTradeoffPolicy:
    """Connects Phase 12 SemanticMemoryOrchestrator to multi-objective Pareto & trade-off guidance."""

    def __init__(
        self,
        semantic_memory: Optional[SemanticMemoryOrchestrator],
        objective_names: Sequence[str],
        random_control: bool = False,
        seed: int = 42,
    ) -> None:
        self.semantic_memory = semantic_memory
        self.objective_names = list(objective_names)
        self.random_control = random_control
        self.rng = np.random.default_rng(seed + 1313)
        # Keyed by canonical mutation key (e.g. "A42V") -> TradeoffRecord
        self._tradeoffs: Dict[str, TradeoffRecord] = {}
        self.pareto_anchor_hashes: set[str] = set()

    def observe_tradeoff(
        self,
        mutations: Sequence[Mutation],
        child_objectives: Dict[str, float],
        parent_objectives: Dict[str, float],
        is_pareto_member: bool,
        evidence_status: MemoryEvidenceStatus = "PREDICTED",
        target_id: str = "TARGET_PROTEIN",
    ) -> None:
        """Records whether mutations created a multi-objective win or trade-off (PREDICTED != MEASURED)."""
        if not mutations:
            return
        deltas: Dict[str, float] = {}
        for name in self.objective_names:
            c_val = child_objectives.get(name)
            p_val = parent_objectives.get(name)
            if c_val is not None and p_val is not None and c_val == c_val and p_val == p_val:
                deltas[name] = float(c_val - p_val)

        if not deltas:
            return

        vals = list(deltas.values())
        pos_any = any(v > 0.02 for v in vals)
        neg_any = any(v < -0.02 for v in vals)
        is_joint = pos_any and not neg_any
        is_tradeoff = pos_any and neg_any

        for m in mutations:
            mk = m.to_string()
            prev = self._tradeoffs.get(mk)
            if prev is None:
                self._tradeoffs[mk] = TradeoffRecord(
                    mutation_key=mk,
                    target_id=target_id,
                    evidence_status=evidence_status,
                    objective_deltas=deltas,
                    n_observations=1,
                    is_pareto_improving=(is_joint or is_pareto_member),
                    is_tradeoff=is_tradeoff,
                )
            else:
                n_new = prev.n_observations + 1
                merged = {
                    k: (prev.objective_deltas.get(k, 0.0) * prev.n_observations + deltas.get(k, 0.0)) / n_new
                    for k in set(prev.objective_deltas) | set(deltas)
                }
                # Never downgrade MEASURED status
                status = prev.evidence_status if prev.evidence_status == "MEASURED" else evidence_status
                self._tradeoffs[mk] = prev.model_copy(
                    update={
                        "objective_deltas": merged,
                        "n_observations": n_new,
                        "evidence_status": status,
                        "is_pareto_improving": prev.is_pareto_improving or is_joint or is_pareto_member,
                        "is_tradeoff": prev.is_tradeoff or is_tradeoff,
                    }
                )

    def observe_pareto_archive(self, archive: Sequence[Individual]) -> None:
        self.pareto_anchor_hashes = {ind.sequence_hash for ind in archive}

    def score_candidate(
        self,
        mutations: Sequence[Mutation],
        parent_background: Sequence[Mutation] = (),
        candidate_sequence: Optional[str] = None,
        preference_weights: Optional[Sequence[float]] = None,
    ) -> float:
        """Scores candidate using Phase 12 semantic memory + learned multi-objective trade-offs."""
        if self.random_control:
            return float(self.rng.normal(0.0, 0.35))

        base_sem = (
            self.semantic_memory.score_candidate_proposal(
                mutations,
                parent_background=parent_background,
                candidate_sequence=candidate_sequence,
            )
            if self.semantic_memory is not None
            else 0.0
        )

        # Combine with multi-objective trade-off priors conditioned on preference direction
        if not mutations or not self._tradeoffs:
            return float(base_sem)

        ws = list(preference_weights) if preference_weights else [1.0 / max(len(self.objective_names), 1)] * len(self.objective_names)
        to_score = 0.0
        for m in mutations:
            rec = self._tradeoffs.get(m.to_string())
            if rec is None:
                continue
            weighted_gain = sum(
                w * rec.objective_deltas.get(name, 0.0) for w, name in zip(ws, self.objective_names)
            )
            # Provenance reliability weight (MEASURED > PREDICTED/INFERRED)
            prov_w = 1.0 if rec.evidence_status == "MEASURED" else 0.65
            pareto_bonus = 0.25 if rec.is_pareto_improving else 0.0
            to_score += prov_w * (weighted_gain + pareto_bonus)

        return float(base_sem + 0.50 * (to_score / max(len(mutations), 1)))

    def get_tradeoff_summary(self, limit: int = 12) -> List[Dict[str, object]]:
        """Exports explainable trade-off diagnostics distinguishing MEASURED vs PREDICTED."""
        ordered = sorted(
            self._tradeoffs.values(),
            key=lambda r: (r.is_pareto_improving, r.n_observations),
            reverse=True,
        )[:limit]
        return [r.model_dump() for r in ordered]
