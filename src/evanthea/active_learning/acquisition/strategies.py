"""Phase 16.5 Active Learning Acquisition Functions & Strategy Registry."""

from __future__ import annotations

import math
from typing import Callable, Dict, Literal, Optional, Sequence
import numpy as np

from evanthea.data.schemas import Mutation
from evanthea.uncertainty.schemas import MultiSourceUncertaintyReport

AcquisitionStrategyName = Literal[
    "random",
    "greedy",
    "uncertainty_sampling",
    "query_by_committee",
    "expected_improvement",
    "upper_confidence_bound",
    "information_gain",
    "diversity_sampling",
    "cost_aware",
    "pareto_acquisition",
    "hybrid_ucal",
]


def _normal_ei(mean: float, std: float, best_incumbent: float, xi: float = 0.01) -> float:
    if std <= 1e-9:
        return max(0.0, mean - best_incumbent - xi)
    imp = mean - best_incumbent - xi
    z = imp / std
    cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
    pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return float(max(0.0, imp * cdf + std * pdf))


def _sequence_distance_to_set(seq: str, ref_sequences: Sequence[str]) -> float:
    if not ref_sequences:
        return 1.0
    sample_refs = ref_sequences if len(ref_sequences) <= 32 else ref_sequences[-32:]
    L = max(len(seq), 1)
    q_arr = np.frombuffer(seq.encode("ascii", errors="ignore"), dtype=np.uint8)
    min_d = 1.0
    for r in sample_refs:
        r_arr = np.frombuffer(r.encode("ascii", errors="ignore"), dtype=np.uint8)
        if q_arr.shape == r_arr.shape:
            d = float(np.count_nonzero(q_arr != r_arr) / L)
        else:
            d = float(sum(1 for a, b in zip(seq, r) if a != b) / L)
        if d < min_d:
            min_d = d
            if min_d == 0.0:
                return 0.0
    return float(min_d)


def score_candidate_acquisition(
    strategy: AcquisitionStrategyName,
    report: MultiSourceUncertaintyReport,
    sequence: str,
    mutations: Sequence[Mutation],
    best_incumbent: float,
    score_std: float,
    seen_sequences: Sequence[str],
    eval_cost: float = 1.0,
    structural_plausibility: Optional[float] = None,
    ucb_beta: float = 1.5,
    budget_fraction_used: float = 0.0,
    rng: Optional[np.random.Generator] = None,
) -> float:
    """Computes decision-time acquisition utility score using ONLY pre-oracle quantities."""
    scale = max(float(score_std), 1e-4)
    mean_v = float(report.calibrated_mean)
    std_v = float(max(report.calibrated_std, 1e-6))
    cost = max(float(eval_cost), 0.1)

    if strategy == "random":
        return float(rng.random()) if rng is not None else 0.5

    if strategy == "greedy":
        return mean_v

    if strategy == "uncertainty_sampling":
        return float(report.overall_epistemic_score)

    if strategy == "query_by_committee":
        dis = report.uncertainty_vector.get("model_disagreement")
        return float(dis if dis is not None else report.overall_epistemic_score)

    ei = _normal_ei(mean_v, std_v, best_incumbent, xi=0.01 * scale)
    if strategy == "expected_improvement":
        return ei

    if strategy == "upper_confidence_bound":
        return float(mean_v + ucb_beta * std_v)

    if strategy == "information_gain":
        epi = float(report.uncertainty_vector.get("epistemic") or 0.0)
        ale = float(max(report.uncertainty_vector.get("aleatoric") or 0.05, 0.03))
        st_u = float(report.uncertainty_vector.get("structural_uncertainty") or 0.0)
        return float(0.5 * math.log1p((epi**2) / (ale**2)) + 0.25 * st_u)

    div_d = _sequence_distance_to_set(sequence, seen_sequences)
    if strategy == "diversity_sampling":
        return div_d

    if strategy == "cost_aware":
        epi_term = float(report.overall_epistemic_score)
        return float((ei / scale + 0.5 * epi_term) / cost)

    if strategy == "pareto_acquisition":
        sp = 0.5 if structural_plausibility is None else float(structural_plausibility)
        z_m = (mean_v - best_incumbent) / scale
        return float(0.45 * z_m + 0.30 * sp + 0.25 * report.overall_epistemic_score + 0.25 * div_d)

    # hybrid_ucal: exploration-early -> utility-exploitation-late + diversity + structural plausibility + log cost penalty
    w_explore = max(0.20, 0.65 * (1.0 - 0.65 * budget_fraction_used))
    w_exploit = 1.0 - w_explore
    ei_norm = ei / scale
    epi = float(report.overall_epistemic_score)
    sp = 0.5 if structural_plausibility is None else float(structural_plausibility)
    cost_pen = 1.0 / (1.0 + 0.15 * max(0.0, cost - 1.0))
    return float(
        (w_exploit * (ei_norm + 0.20 * sp) + w_explore * (0.65 * epi + 0.50 * div_d)) * cost_pen
    )


ACQUISITION_STRATEGIES: Sequence[AcquisitionStrategyName] = (
    "random",
    "greedy",
    "uncertainty_sampling",
    "query_by_committee",
    "expected_improvement",
    "upper_confidence_bound",
    "information_gain",
    "diversity_sampling",
    "cost_aware",
    "pareto_acquisition",
    "hybrid_ucal",
)
