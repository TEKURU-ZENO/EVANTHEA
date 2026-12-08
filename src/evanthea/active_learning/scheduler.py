"""Phase 16.6 Cost-Aware Evaluation Scheduler, Cost Accounting & Stopping Controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Set
from pydantic import BaseModel, Field


class EvaluationCostModel(BaseModel):
    """Explicit compute unit cost model across EVANTHEA evaluation backends."""

    exact_cache_hit: float = 0.05
    tabular_surrogate_eval: float = 1.0
    plm_esm2_inference: float = 4.0
    structural_wt_context: float = 1.5
    structural_interaction_ensemble: float = 2.5
    structural_openmm_amber14_relax: float = 25.0

    def estimate_candidate_cost(
        self,
        use_cache_hit: bool = False,
        use_plm: bool = False,
        use_structural_wt: bool = False,
        use_structural_ensemble: bool = False,
        use_openmm_relax: bool = False,
    ) -> float:
        if use_cache_hit:
            return self.exact_cache_hit
        total = self.tabular_surrogate_eval
        if use_plm:
            total += self.plm_esm2_inference
        if use_structural_wt:
            total += self.structural_wt_context
        if use_structural_ensemble:
            total += self.structural_interaction_ensemble
        if use_openmm_relax:
            total += self.structural_openmm_amber14_relax
        return float(total)


@dataclass
class EvaluationCostTracker:
    """Auditable ledger preventing hidden uncounted inference or structural precomputation."""

    unique_candidates_evaluated: int = 0
    exact_cache_hits: int = 0
    surrogate_calls: int = 0
    plm_calls: int = 0
    structural_calls: int = 0
    openmm_calls: int = 0
    failed_evaluations: int = 0
    compute_units_total: float = 0.0
    wall_time_sec: float = 0.0

    def record(
        self,
        cost_model: EvaluationCostModel,
        is_cache_hit: bool = False,
        plm_used: bool = False,
        structural_mode: str = "none",
        openmm_used: bool = False,
        failed: bool = False,
    ) -> float:
        if is_cache_hit:
            self.exact_cache_hits += 1
            c = cost_model.exact_cache_hit
            self.compute_units_total += c
            return c
        if failed:
            self.failed_evaluations += 1
        else:
            self.unique_candidates_evaluated += 1
        self.surrogate_calls += 1
        if plm_used:
            self.plm_calls += 1
        use_wt = structural_mode in {"wt_context", "mutation_aware"}
        use_ens = structural_mode in {"interaction_network", "ensemble_aware", "full_si"}
        if use_wt or use_ens:
            self.structural_calls += 1
        if openmm_used:
            self.openmm_calls += 1
        c = cost_model.estimate_candidate_cost(
            use_cache_hit=False,
            use_plm=plm_used,
            use_structural_wt=use_wt,
            use_structural_ensemble=use_ens,
            use_openmm_relax=openmm_used,
        )
        self.compute_units_total += c
        return c

    def summary_dict(self) -> Dict[str, float]:
        return {
            "unique_candidates": float(self.unique_candidates_evaluated),
            "cache_hits": float(self.exact_cache_hits),
            "surrogate_calls": float(self.surrogate_calls),
            "plm_calls": float(self.plm_calls),
            "structural_calls": float(self.structural_calls),
            "openmm_calls": float(self.openmm_calls),
            "failed_evaluations": float(self.failed_evaluations),
            "compute_units_total": float(self.compute_units_total),
        }


class StoppingController:
    """Enforces hard unique-candidate budgets and optional compute/stagnation stops."""

    def __init__(self, max_unique_candidates: int = 180, max_compute_units: Optional[float] = None) -> None:
        self.max_unique_candidates = int(max_unique_candidates)
        self.max_compute_units = float(max_compute_units) if max_compute_units is not None else None

    def should_stop(self, tracker: EvaluationCostTracker) -> bool:
        if tracker.unique_candidates_evaluated >= self.max_unique_candidates:
            return True
        if self.max_compute_units is not None and tracker.compute_units_total >= self.max_compute_units:
            return True
        return False

    def remaining_unique_budget(self, tracker: EvaluationCostTracker) -> int:
        return max(0, self.max_unique_candidates - tracker.unique_candidates_evaluated)


class AdaptiveEvaluationScheduler:
    """Coordinates unique candidate deduplication, cost tracking, and batch scheduling."""

    def __init__(
        self,
        max_unique_candidates: int = 180,
        max_compute_units: Optional[float] = None,
        cost_model: Optional[EvaluationCostModel] = None,
        event_hook: Optional[Callable[[str, str, bool, bool, int, float], None]] = None,
    ) -> None:
        self.cost_model = cost_model or EvaluationCostModel()
        self.tracker = EvaluationCostTracker()
        self.stopper = StoppingController(max_unique_candidates=max_unique_candidates, max_compute_units=max_compute_units)
        self.evaluated_hashes: Set[str] = set()
        self.event_hook: Optional[Callable[[str, str, bool, bool, int, float], None]] = event_hook

    def reset(self) -> None:
        self.tracker = EvaluationCostTracker()
        self.evaluated_hashes.clear()

    def allowed_batch_size(self, requested_size: int) -> int:
        rem = self.stopper.remaining_unique_budget(self.tracker)
        return max(0, min(int(requested_size), rem))

    def mark_evaluated(
        self,
        seq_hash: str,
        plm_used: bool = False,
        structural_mode: str = "none",
        openmm_used: bool = False,
        failed: bool = False,
        candidate_id: str = "",
        generation: int = 0,
        emit_hook: bool = True,
    ) -> float:
        is_hit = seq_hash in self.evaluated_hashes
        if not is_hit and not failed:
            self.evaluated_hashes.add(seq_hash)
        cost_delta = self.tracker.record(
            self.cost_model,
            is_cache_hit=is_hit,
            plm_used=plm_used,
            structural_mode=structural_mode,
            openmm_used=openmm_used,
            failed=failed,
        )
        if emit_hook and self.event_hook is not None:
            self.event_hook(candidate_id or seq_hash[:12], seq_hash, is_hit, failed, generation, cost_delta)
        return cost_delta
