"""Phase 12.7 Per-seed memory-evaluation metrics and AblationRecord Pydantic contracts."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class AblationSeedMetric(BaseModel):
    """Metrics from a single (dataset, experiment_type, group, seed) search run."""

    dataset_id: str
    target_role: Literal["development", "confirmatory_frozen"]
    experiment_type: Literal["blind_library_screening", "unconstrained_de_novo"]
    surrogate_name: str
    ablation_group: str
    seed: int
    budget_evaluations: int
    unique_evaluations: int
    total_proposals: int
    cache_hits: int
    cache_hit_rate: float = 0.0
    measured_coverage: float = Field(0.0, ge=0.0, le=1.0)
    measured_top1: Optional[float] = None
    measured_archive_mean: Optional[float] = None
    quality_per_unique_eval: Optional[float] = None
    top5pct_hit_rate: float = 0.0
    beats_best_single_rate: float = 0.0
    hypervolume: float = 0.0
    hamming_diversity: float = 0.0
    position_entropy: float = 0.0
    landscape_regions_explored: int = 0
    unique_candidate_rate: float = 0.0
    retrieval_evidence_rate: float = 0.0
    mean_retrieval_latency_ms: float = 0.0
    retrieval_time_sec: float = 0.0
    model_eval_time_sec: float = 0.0
    total_runtime_sec: float = 0.0


class AblationGroupSummary(BaseModel):
    """Aggregated statistics across paired seeds for one ablation arm."""

    dataset_id: str
    target_role: Literal["development", "confirmatory_frozen"]
    experiment_type: Literal["blind_library_screening", "unconstrained_de_novo"]
    surrogate_name: str
    ablation_group: str
    n_seeds: int
    budget_evaluations: int
    mean_unique_evaluations: float
    mean_total_proposals: float
    mean_cache_hits: float
    measured_coverage: float
    measured_top1_mean: Optional[float] = None
    measured_top1_ci95: Optional[float] = None
    measured_archive_mean: Optional[float] = None
    measured_archive_ci95: Optional[float] = None
    quality_per_unique_eval_mean: Optional[float] = None
    top5pct_hit_rate: float = 0.0
    beats_best_single_rate: float = 0.0
    hypervolume_mean: float = 0.0
    hamming_diversity_mean: float = 0.0
    position_entropy_mean: float = 0.0
    landscape_regions_mean: float = 0.0
    unique_candidate_rate_mean: float = 0.0
    retrieval_evidence_rate_mean: float = 0.0
    mean_retrieval_latency_ms: float = 0.0
    mean_retrieval_time_sec: float = 0.0
    mean_model_eval_time_sec: float = 0.0
    mean_total_runtime_sec: float = 0.0
    comparison_scope: str = "unconditional_100pct_measured"
