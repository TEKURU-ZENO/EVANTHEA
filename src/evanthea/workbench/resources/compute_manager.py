"""Phase 17.7 Compute Resource Manager Reusing Phase 16 AdaptiveEvaluationScheduler & Cost Accounting."""

from __future__ import annotations

import gc
import time
from typing import Any, Callable, Dict, List, Optional, TypeVar
import torch

from evanthea.active_learning.scheduler import (
    AdaptiveEvaluationScheduler,
    EvaluationCostModel,
    EvaluationCostTracker,
)
from evanthea.workbench.resources.resource_monitor import ResourceMonitor

T = TypeVar("T")


class ComputeResourceManager:
    """Unified compute governance layer wrapping AdaptiveEvaluationScheduler (no duplicate budget ledger)."""

    def __init__(
        self,
        max_unique_candidates: int = 180,
        max_compute_units: Optional[float] = None,
        max_wall_time_sec: Optional[float] = None,
        execution_profile: str = "gpu_full",
        cost_model: Optional[EvaluationCostModel] = None,
        max_retries: int = 2,
        allow_gpu_oom_fallback: bool = True,
    ) -> None:
        self.scheduler = AdaptiveEvaluationScheduler(
            max_unique_candidates=max_unique_candidates,
            max_compute_units=max_compute_units,
            cost_model=cost_model,
        )
        self.max_wall_time_sec = max_wall_time_sec
        self.max_retries = max(0, int(max_retries))
        self.allow_gpu_oom_fallback = allow_gpu_oom_fallback
        self.monitor = ResourceMonitor(active_profile=execution_profile)
        self.start_time = time.perf_counter()
        self.degraded_events: List[str] = []
        self.duplicate_submissions_prevented: int = 0

    @property
    def tracker(self) -> EvaluationCostTracker:
        return self.scheduler.tracker

    def elapsed_sec(self) -> float:
        return float(time.perf_counter() - self.start_time)

    def should_stop(self) -> tuple[bool, str]:
        if self.scheduler.tracker.unique_candidates_evaluated >= self.scheduler.stopper.max_unique_candidates:
            return True, "unique_candidate_budget_exhausted"
        if (
            self.scheduler.stopper.max_compute_units is not None
            and self.scheduler.tracker.compute_units_total >= self.scheduler.stopper.max_compute_units
        ):
            return True, "compute_budget_exhausted"
        if self.max_wall_time_sec is not None and self.elapsed_sec() >= self.max_wall_time_sec:
            return True, "wall_time_timeout_exhausted"
        return False, ""

    def is_already_evaluated(self, sequence_hash: str) -> bool:
        return sequence_hash in self.scheduler.evaluated_hashes

    def record_submission_check(self, sequence_hash: str) -> bool:
        """Returns True if candidate is novel; increments duplicate prevention counter & cache hit if already evaluated."""
        if sequence_hash in self.scheduler.evaluated_hashes:
            self.duplicate_submissions_prevented += 1
            self.scheduler.mark_evaluated(sequence_hash)
            return False
        return True

    def run_with_safeguards(self, task_name: str, fn: Callable[[], T], fallback_fn: Optional[Callable[[], T]] = None) -> T:
        """Executes a compute step with transient retry and CUDA OOM -> CPU fallback recovery."""
        last_exc: Optional[ BaseException ] = None
        for attempt in range(self.max_retries + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                is_oom = isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) or "out of memory" in str(exc).lower()
                if is_oom and self.allow_gpu_oom_fallback:
                    self.release_memory()
                    self.monitor.active_profile = "cpu_fallback"
                    self.monitor.degraded_mode = True
                    msg = f"GPU_OOM_CPU_FALLBACK during {task_name}: {exc}"
                    self.degraded_events.append(msg)
                    if fallback_fn is not None:
                        return fallback_fn()
                if attempt < self.max_retries:
                    time.sleep(0.05)
                    continue
                if fallback_fn is not None:
                    self.degraded_events.append(f"TASK_FALLBACK during {task_name}: {exc}")
                    return fallback_fn()
                raise
        assert last_exc is not None
        raise last_exc

    def release_memory(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def export_state(self) -> Dict[str, Any]:
        t = self.scheduler.tracker
        return {
            "evaluated_hashes": sorted(self.scheduler.evaluated_hashes),
            "unique_candidates_evaluated": t.unique_candidates_evaluated,
            "exact_cache_hits": t.exact_cache_hits,
            "surrogate_calls": t.surrogate_calls,
            "plm_calls": t.plm_calls,
            "structural_calls": t.structural_calls,
            "openmm_calls": t.openmm_calls,
            "failed_evaluations": t.failed_evaluations,
            "compute_units_total": t.compute_units_total,
            "wall_time_sec": t.wall_time_sec + self.elapsed_sec(),
            "duplicate_submissions_prevented": self.duplicate_submissions_prevented,
            "active_profile": self.monitor.active_profile,
            "degraded_mode": self.monitor.degraded_mode,
            "degraded_events": list(self.degraded_events),
        }

    def restore_state(self, state: Dict[str, Any]) -> None:
        self.scheduler.evaluated_hashes = set(state.get("evaluated_hashes", []))
        t = self.scheduler.tracker
        t.unique_candidates_evaluated = int(state.get("unique_candidates_evaluated", 0))
        t.exact_cache_hits = int(state.get("exact_cache_hits", 0))
        t.surrogate_calls = int(state.get("surrogate_calls", 0))
        t.plm_calls = int(state.get("plm_calls", 0))
        t.structural_calls = int(state.get("structural_calls", 0))
        t.openmm_calls = int(state.get("openmm_calls", 0))
        t.failed_evaluations = int(state.get("failed_evaluations", 0))
        t.compute_units_total = float(state.get("compute_units_total", 0.0))
        t.wall_time_sec = float(state.get("wall_time_sec", 0.0))
        self.duplicate_submissions_prevented = int(state.get("duplicate_submissions_prevented", 0))
        self.monitor.active_profile = str(state.get("active_profile", self.monitor.active_profile))
        self.monitor.degraded_mode = bool(state.get("degraded_mode", False))
        self.degraded_events = list(state.get("degraded_events", []))
        self.start_time = time.perf_counter()
