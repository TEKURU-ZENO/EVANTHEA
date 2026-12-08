"""Phase 17.7 Close-Out Hardened Compute Resource Manager & Direct Evaluation Event Ledger."""

from __future__ import annotations

import gc
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, TypeVar
import torch

from evanthea.active_learning.scheduler import (
    AdaptiveEvaluationScheduler,
    EvaluationCostModel,
    EvaluationCostTracker,
)
from evanthea.workbench.resources.resource_monitor import ResourceMonitor, compute_directory_size_mb
from evanthea.workbench.schemas.execution_state import EvaluationEventStatus, EvaluationLedgerEvent

T = TypeVar("T")


class ComputeResourceManager:
    """Unified compute governance wrapping AdaptiveEvaluationScheduler + explicit EvaluationEventLedger."""

    def __init__(
        self,
        max_unique_candidates: int = 180,
        max_compute_units: Optional[float] = None,
        max_wall_time_sec: Optional[float] = None,
        max_memory_gb: Optional[float] = None,
        max_gpu_memory_gb: Optional[float] = None,
        execution_profile: str = "gpu_full",
        cost_model: Optional[EvaluationCostModel] = None,
        max_retries: int = 2,
        allow_gpu_oom_fallback: bool = True,
    ) -> None:
        self.scheduler = AdaptiveEvaluationScheduler(
            max_unique_candidates=max_unique_candidates,
            max_compute_units=max_compute_units,
            cost_model=cost_model,
            event_hook=self._on_scheduler_event,
        )
        self.max_wall_time_sec = max_wall_time_sec
        self.max_memory_gb = max_memory_gb
        self.max_gpu_memory_gb = max_gpu_memory_gb
        self.max_retries = max(0, int(max_retries))
        self.allow_gpu_oom_fallback = allow_gpu_oom_fallback
        self.monitor = ResourceMonitor(active_profile=execution_profile)

        self.start_time = time.perf_counter()
        self.start_cpu_time = time.process_time()
        self._accum_wall_sec: float = 0.0
        self._accum_cpu_sec: float = 0.0
        self.gpu_time_sec: float = 0.0
        self.model_loading_time_sec: float = 0.0
        self.structural_eval_time_sec: float = 0.0
        self.embedding_time_sec: float = 0.0
        self.cpu_fallback_events: int = 0

        self.degraded_events: List[str] = []
        self.duplicate_submissions_prevented: int = 0
        self.evaluation_ledger: List[EvaluationLedgerEvent] = []
        self._submission_seq: int = 0
        self._request_seq: int = 0
        self._result_seq: int = 0

    @property
    def tracker(self) -> EvaluationCostTracker:
        return self.scheduler.tracker

    def elapsed_sec(self) -> float:
        return float(self._accum_wall_sec + (time.perf_counter() - self.start_time))

    def cpu_time_sec(self) -> float:
        return float(self._accum_cpu_sec + (time.process_time() - self.start_cpu_time))

    def record_ledger_event(
        self,
        candidate_id: str,
        cache_key: str,
        status: EvaluationEventStatus,
        generation: int = 0,
        attempt: int = 1,
        compute_units_delta: float = 0.0,
    ) -> EvaluationLedgerEvent:
        self._submission_seq += 1
        self._request_seq += 1
        if status in {"EVALUATED_NOVEL", "CACHE_HIT", "REPEATED_LEGITIMATE_EVALUATION"}:
            self._result_seq += 1
            res_id = f"res_{self._result_seq:06d}"
        else:
            res_id = f"nores_{self._request_seq:06d}"

        ev = EvaluationLedgerEvent(
            submission_id=f"sub_{self._submission_seq:06d}",
            evaluation_request_id=f"req_{self._request_seq:06d}",
            candidate_id=candidate_id,
            cache_key=cache_key,
            evaluation_attempt=attempt,
            evaluation_status=status,
            result_id=res_id,
            generation=generation,
            compute_units_delta=round(float(compute_units_delta), 4),
        )
        self.evaluation_ledger.append(ev)
        return ev

    def ledger_status_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {
            "EVALUATED_NOVEL": 0,
            "DUPLICATE_SUBMISSION": 0,
            "DUPLICATE_EVALUATION_REQUEST": 0,
            "CACHE_HIT": 0,
            "REPEATED_LEGITIMATE_EVALUATION": 0,
            "FAILED_EVALUATION": 0,
            "RETRY_ATTEMPT": 0,
        }
        for ev in self.evaluation_ledger:
            counts[ev.evaluation_status] = counts.get(ev.evaluation_status, 0) + 1
        return counts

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
        if self.max_gpu_memory_gb is not None and (self.monitor.peak_gpu_vram_mb / 1024.0) > self.max_gpu_memory_gb:
            return True, "gpu_memory_limit_exhausted"
        return False, ""

    def is_already_evaluated(self, sequence_hash: str) -> bool:
        return sequence_hash in self.scheduler.evaluated_hashes

    def _on_scheduler_event(
        self,
        candidate_id: str,
        seq_hash: str,
        is_hit: bool,
        failed: bool,
        generation: int,
        cost_delta: float,
    ) -> None:
        if failed:
            status: EvaluationEventStatus = "FAILED_EVALUATION"
        elif is_hit:
            status = "CACHE_HIT"
        else:
            status = "EVALUATED_NOVEL"
        self.record_ledger_event(
            candidate_id=candidate_id,
            cache_key=seq_hash,
            status=status,
            generation=generation,
            compute_units_delta=cost_delta,
        )

    def record_submission_check(self, sequence_hash: str, candidate_id: str = "cand", generation: int = 0) -> bool:
        """Returns True if candidate is novel; logs explicit DUPLICATE_SUBMISSION event if already evaluated."""
        if sequence_hash in self.scheduler.evaluated_hashes:
            self.duplicate_submissions_prevented += 1
            c_Before = self.scheduler.tracker.compute_units_total
            self.scheduler.mark_evaluated(
                sequence_hash,
                candidate_id=candidate_id,
                generation=generation,
                emit_hook=False,
            )
            c_delta = self.scheduler.tracker.compute_units_total - c_Before
            self.record_ledger_event(
                candidate_id=candidate_id,
                cache_key=sequence_hash,
                status="DUPLICATE_SUBMISSION",
                generation=generation,
                compute_units_delta=c_delta,
            )
            return False
        return True

    def run_with_safeguards(
        self,
        task_name: str,
        fn: Callable[[], T],
        fallback_fn: Optional[Callable[[], T]] = None,
        timing_bucket: Optional[str] = None,
    ) -> T:
        """Executes a compute step with timing, retry tracking, and CUDA OOM -> CPU fallback recovery."""
        last_exc: Optional[BaseException] = None
        for attempt in range(1, self.max_retries + 2):
            t0 = time.perf_counter()
            use_gpu_timer = self.monitor.active_profile == "gpu_full" and torch.cuda.is_available()
            try:
                out = fn()
                dt = time.perf_counter() - t0
                self._accumulate_bucket(timing_bucket, dt, use_gpu_timer)
                return out
            except Exception as exc:
                dt = time.perf_counter() - t0
                self._accumulate_bucket(timing_bucket, dt, use_gpu_timer)
                last_exc = exc
                is_oom = isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)) and (
                    isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ())) or "out of memory" in str(exc).lower()
                )
                if not is_oom and "out of memory" in str(exc).lower():
                    is_oom = True
                if is_oom and self.allow_gpu_oom_fallback:
                    self.release_memory()
                    self.monitor.active_profile = "cpu_fallback"
                    self.monitor.degraded_mode = True
                    self.cpu_fallback_events += 1
                    msg = f"GPU_OOM_CPU_FALLBACK during {task_name}: {exc}"
                    self.degraded_events.append(msg)
                    if fallback_fn is not None:
                        t_fb = time.perf_counter()
                        res_fb = fallback_fn()
                        self._accumulate_bucket(timing_bucket, time.perf_counter() - t_fb, False)
                        return res_fb
                if attempt <= self.max_retries:
                    self.record_ledger_event(
                        candidate_id=task_name,
                        cache_key=task_name,
                        status="RETRY_ATTEMPT",
                        attempt=attempt,
                    )
                    time.sleep(0.02)
                    continue
                if fallback_fn is not None:
                    self.degraded_events.append(f"TASK_FALLBACK during {task_name}: {exc}")
                    return fallback_fn()
                self.record_ledger_event(
                    candidate_id=task_name,
                    cache_key=task_name,
                    status="FAILED_EVALUATION",
                    attempt=attempt,
                )
                raise
        assert last_exc is not None
        raise last_exc

    def _accumulate_bucket(self, bucket: Optional[str], dt: float, used_gpu: bool) -> None:
        if used_gpu:
            self.gpu_time_sec += dt
        if bucket == "model_loading":
            self.model_loading_time_sec += dt
        elif bucket == "structural":
            self.structural_eval_time_sec += dt
        elif bucket == "embedding":
            self.embedding_time_sec += dt

    def complete_resource_report(self, output_dir: Optional[Path] = None) -> Dict[str, float]:
        self.monitor.snapshot(output_dir or Path("."))
        disk_mb = compute_directory_size_mb(output_dir) if output_dir is not None else 0.0
        base = self.scheduler.tracker.summary_dict()
        counts = self.ledger_status_counts()
        return {
            **base,
            "peak_ram_used_gb": round(self.monitor.peak_ram_used_gb, 4),
            "min_ram_avail_gb": round(self.monitor.min_ram_avail_gb if self.monitor.min_ram_avail_gb < 9000 else 0.0, 4),
            "peak_gpu_vram_mb": round(self.monitor.peak_gpu_vram_mb, 4),
            "cpu_time_sec": round(self.cpu_time_sec(), 4),
            "gpu_time_sec": round(self.gpu_time_sec, 4),
            "wall_time_sec": round(self.elapsed_sec(), 4),
            "model_loading_time_sec": round(self.model_loading_time_sec, 4),
            "structural_eval_time_sec": round(self.structural_eval_time_sec, 4),
            "embedding_time_sec": round(self.embedding_time_sec, 4),
            "disk_consumed_mb": round(disk_mb, 4),
            "cpu_fallback_events": float(self.cpu_fallback_events),
            "ledger_evaluated_novel": float(counts["EVALUATED_NOVEL"]),
            "ledger_duplicate_submissions": float(counts["DUPLICATE_SUBMISSION"]),
            "ledger_duplicate_eval_requests": float(counts["DUPLICATE_EVALUATION_REQUEST"]),
            "ledger_cache_hits": float(counts["CACHE_HIT"]),
            "ledger_failed_evaluations": float(counts["FAILED_EVALUATION"]),
            "ledger_retries": float(counts["RETRY_ATTEMPT"]),
        }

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
            "wall_time_sec": self.elapsed_sec(),
            "cpu_time_sec": self.cpu_time_sec(),
            "gpu_time_sec": self.gpu_time_sec,
            "model_loading_time_sec": self.model_loading_time_sec,
            "structural_eval_time_sec": self.structural_eval_time_sec,
            "embedding_time_sec": self.embedding_time_sec,
            "cpu_fallback_events": self.cpu_fallback_events,
            "peak_ram_used_gb": self.monitor.peak_ram_used_gb,
            "peak_gpu_vram_mb": self.monitor.peak_gpu_vram_mb,
            "duplicate_submissions_prevented": self.duplicate_submissions_prevented,
            "active_profile": self.monitor.active_profile,
            "degraded_mode": self.monitor.degraded_mode,
            "degraded_events": list(self.degraded_events),
            "submission_seq": self._submission_seq,
            "request_seq": self._request_seq,
            "result_seq": self._result_seq,
            "evaluation_ledger": [ev.model_dump(mode="json") for ev in self.evaluation_ledger],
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
        self._accum_wall_sec = float(state.get("wall_time_sec", 0.0))
        self._accum_cpu_sec = float(state.get("cpu_time_sec", 0.0))
        self.gpu_time_sec = float(state.get("gpu_time_sec", 0.0))
        self.model_loading_time_sec = float(state.get("model_loading_time_sec", 0.0))
        self.structural_eval_time_sec = float(state.get("structural_eval_time_sec", 0.0))
        self.embedding_time_sec = float(state.get("embedding_time_sec", 0.0))
        self.cpu_fallback_events = int(state.get("cpu_fallback_events", 0))
        self.monitor.peak_ram_used_gb = float(state.get("peak_ram_used_gb", 0.0))
        self.monitor.peak_gpu_vram_mb = float(state.get("peak_gpu_vram_mb", 0.0))
        self.duplicate_submissions_prevented = int(state.get("duplicate_submissions_prevented", 0))
        self.monitor.active_profile = str(state.get("active_profile", self.monitor.active_profile))
        self.monitor.degraded_mode = bool(state.get("degraded_mode", False))
        self.degraded_events = list(state.get("degraded_events", []))
        self._submission_seq = int(state.get("submission_seq", 0))
        self._request_seq = int(state.get("request_seq", 0))
        self._result_seq = int(state.get("result_seq", 0))
        self.evaluation_ledger = [EvaluationLedgerEvent(**x) for x in state.get("evaluation_ledger", [])]
        self.start_time = time.perf_counter()
        self.start_cpu_time = time.process_time()
