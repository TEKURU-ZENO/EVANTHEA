"""Phase 12.7 Controlled Memory Ablation, Retrieval Diagnostics & Statistical Comparison."""

from evanthea.memory.evaluation.ablation import DEFAULT_ABLATION_GROUPS, run_controlled_memory_ablation
from evanthea.memory.evaluation.comparison import compute_paired_ablation_contrasts, summarize_ablation_groups
from evanthea.memory.evaluation.memory_metrics import AblationGroupSummary, AblationSeedMetric
from evanthea.memory.evaluation.retrieval_metrics import summarize_retrieval_diagnostics

__all__ = [
    "AblationGroupSummary",
    "AblationSeedMetric",
    "DEFAULT_ABLATION_GROUPS",
    "compute_paired_ablation_contrasts",
    "run_controlled_memory_ablation",
    "summarize_ablation_groups",
    "summarize_retrieval_diagnostics",
]
