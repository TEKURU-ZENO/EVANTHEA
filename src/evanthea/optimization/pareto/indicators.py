"""Phase 13.2 Multi-Objective Pareto Quality Indicators (HV, IGD+, Epsilon, GD, Spacing, Stability)."""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence
import numpy as np

from evanthea.evolution.individual import Individual
from evanthea.evolution.pareto import compute_hypervolume, compute_spacing_metric


def _clean_points(inds: Sequence[Individual], fallback: float = 0.0) -> np.ndarray:
    pts: List[List[float]] = []
    for ind in inds:
        if ind.objectives_vector is None:
            continue
        pts.append([fallback if math.isnan(float(v)) else float(v) for v in ind.objectives_vector])
    return np.asarray(pts, dtype=np.float64) if pts else np.empty((0, 0), dtype=np.float64)


def compute_safe_hypervolume(
    front: Sequence[Individual],
    reference_point: Sequence[float],
    n_mc_samples: int = 8000,
    seed: int = 42,
) -> float:
    """Computes hypervolume over feasible finite front members using evolution.pareto.compute_hypervolume."""
    feasible = [
        ind
        for ind in front
        if ind.is_feasible
        and ind.objectives_vector is not None
        and all(not math.isnan(float(v)) for v in ind.objectives_vector)
    ]
    if not feasible:
        return 0.0
    return float(
        compute_hypervolume(
            feasible,
            reference_point=reference_point,
            n_mc_samples=n_mc_samples,
            seed=seed,
        )
    )


def compute_igd_plus(approx_front: Sequence[Individual], reference_front: Sequence[Individual]) -> Optional[float]:
    """Modified Inverted Generational Distance (IGD+, Ishibuchi et al. 2015) for MAXIMIZATION vectors.

    For each reference point z in R and solution a in A, modified distance is:
      d^+(z, a) = sqrt(sum_m max(z_m - a_m, 0)^2). Lower values are strictly better (0 = exact/dominating).
    """
    A = _clean_points(approx_front)
    R = _clean_points(reference_front)
    if A.size == 0 or R.size == 0 or A.shape[1] != R.shape[1]:
        return None
    dists = []
    for z in R:
        # max(z - a, 0) for maximization objectives
        diff = np.maximum(z[None, :] - A, 0.0)
        d = np.sqrt(np.sum(diff ** 2, axis=1))
        dists.append(float(np.min(d)))
    return float(np.mean(dists))


def compute_epsilon_indicator(approx_front: Sequence[Individual], reference_front: Sequence[Individual]) -> Optional[float]:
    """Additive epsilon-indicator for MAXIMIZATION: smallest eps >= 0 such that A + eps weakly dominates R."""
    A = _clean_points(approx_front)
    R = _clean_points(reference_front)
    if A.size == 0 or R.size == 0 or A.shape[1] != R.shape[1]:
        return None
    per_z = []
    for z in R:
        # To shift A so a + eps >= z for some a in A: eps_a = max_m (z_m - a_m)
        req_eps = np.max(z[None, :] - A, axis=1)
        per_z.append(float(np.min(req_eps)))
    return float(max(per_z))


def compute_generational_distance(approx_front: Sequence[Individual], reference_front: Sequence[Individual]) -> Optional[float]:
    """Generational Distance (GD): mean Euclidean distance from approx_front to reference_front (lower=better)."""
    A = _clean_points(approx_front)
    R = _clean_points(reference_front)
    if A.size == 0 or R.size == 0 or A.shape[1] != R.shape[1]:
        return None
    dists = []
    for a in A:
        d = np.linalg.norm(R - a[None, :], axis=1)
        dists.append(float(np.min(d)))
    return float(np.mean(dists))


def evaluate_pareto_indicators(
    approx_front: Sequence[Individual],
    reference_point: Sequence[float],
    reference_front: Optional[Sequence[Individual]] = None,
    seed: int = 42,
) -> Dict[str, Optional[float]]:
    """Computes HV, spacing, IGD+, epsilon-indicator, and GD cleanly in one call."""
    feasible = [ind for ind in approx_front if ind.is_feasible and ind.objectives_vector is not None]
    hv = compute_safe_hypervolume(feasible, reference_point=reference_point, seed=seed)
    spacing = float(compute_spacing_metric(feasible)) if len(feasible) > 1 else 0.0
    igd = compute_igd_plus(feasible, reference_front) if reference_front else None
    eps = compute_epsilon_indicator(feasible, reference_front) if reference_front else None
    gd = compute_generational_distance(feasible, reference_front) if reference_front else None
    return {
        "hypervolume": hv,
        "spacing": spacing,
        "igd_plus": igd,
        "epsilon_indicator": eps,
        "generational_distance": gd,
    }
