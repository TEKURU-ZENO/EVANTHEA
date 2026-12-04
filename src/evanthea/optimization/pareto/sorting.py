"""Phase 13.2 Constrained Non-Dominated Sorting & NSGA-III Das-Dennis Reference Niching."""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Sequence, Tuple
import numpy as np

from evanthea.evolution.individual import Individual
from evanthea.evolution.pareto import calculate_crowding_distance, fast_non_dominated_sort
from evanthea.optimization.pareto.dominance import constraint_dominates


def constrained_non_dominated_sort(individuals: List[Individual]) -> List[List[Individual]]:
    """Partitions population into ranked fronts respecting feasibility constraints & missing dimensions."""
    if not individuals:
        return []

    all_feasible_complete = all(
        ind.is_feasible
        and ind.objectives_vector is not None
        and all(not math.isnan(float(x)) for x in ind.objectives_vector)
        for ind in individuals
    )
    if all_feasible_complete:
        return fast_non_dominated_sort(individuals)

    n = len(individuals)
    n_p: Dict[int, int] = {i: 0 for i in range(n)}
    s_p: Dict[int, List[int]] = {i: [] for i in range(n)}
    fronts: List[List[Individual]] = [[]]
    idx_map = {id(ind): i for i, ind in enumerate(individuals)}

    for i in range(n):
        p = individuals[i]
        for j in range(n):
            if i == j:
                continue
            q = individuals[j]
            if constraint_dominates(p, q):
                s_p[i].append(j)
            elif constraint_dominates(q, p):
                n_p[i] += 1
        if n_p[i] == 0:
            p.rank = 0
            fronts[0].append(p)

    curr = 0
    while fronts[curr]:
        nxt: List[Individual] = []
        for p in fronts[curr]:
            p_i = idx_map[id(p)]
            for q_i in s_p[p_i]:
                n_p[q_i] -= 1
                if n_p[q_i] == 0:
                    q = individuals[q_i]
                    q.rank = curr + 1
                    nxt.append(q)
        curr += 1
        fronts.append(nxt)

    if len(fronts) > 1 and not fronts[-1]:
        fronts.pop()
    return fronts


def generate_das_dennis_reference_points(n_objectives: int, p_divisions: int = 4) -> np.ndarray:
    """Generates structured simplex reference directions via Das & Dennis (1998) recursive lattice."""
    if n_objectives < 1 or p_divisions < 1:
        raise ValueError("n_objectives and p_divisions must be >= 1.")
    if n_objectives == 1:
        return np.ones((1, 1), dtype=np.float64)

    pts: List[Tuple[float, ...]] = []
    # Stars-and-bars integer compositions summing to p_divisions across n_objectives
    for cuts in itertools.combinations(range(p_divisions + n_objectives - 1), n_objectives - 1):
        prev = -1
        vec = []
        for c in cuts:
            vec.append((c - prev - 1) / float(p_divisions))
            prev = c
        vec.append((p_divisions + n_objectives - 1 - prev - 1) / float(p_divisions))
        pts.append(tuple(vec))
    return np.asarray(pts, dtype=np.float64)


def _safe_obj_matrix(inds: Sequence[Individual]) -> np.ndarray:
    rows = []
    for ind in inds:
        vec = ind.objectives_vector or []
        rows.append([0.0 if math.isnan(float(v)) else float(v) for v in vec])
    return np.asarray(rows, dtype=np.float64)


def nsga3_niching_select(
    already_selected: List[Individual],
    last_front: List[Individual],
    target_size: int,
    reference_points: np.ndarray,
    seed: int = 42,
) -> List[Individual]:
    """Selects remaining survivors from last_front preserving NSGA-III reference-point niche diversity."""
    needed = target_size - len(already_selected)
    if needed <= 0 or not last_front:
        return list(already_selected[:target_size])
    if len(last_front) <= needed:
        return list(already_selected) + list(last_front)

    rng = np.random.default_rng(seed)
    combined = list(already_selected) + list(last_front)
    F = _safe_obj_matrix(combined)
    # NSGA-III distance uses normalized [0, 1] scale; align maximization vectors by negating vs ideal max
    ideal = np.max(F, axis=0)
    nadir = np.min(F, axis=0)
    span = np.where((ideal - nadir) > 1e-8, ideal - nadir, 1.0)
    # Normalized distance from ideal point (0 = at ideal point, >= 0 everywhere)
    F_norm = (ideal - F) / span

    # Associate every point with nearest reference direction via perpendicular distance
    ref_norms = np.linalg.norm(reference_points, axis=1, keepdims=True)
    ref_unit = reference_points / np.where(ref_norms > 1e-12, ref_norms, 1.0)

    proj = F_norm @ ref_unit.T  # (N, R)
    perp_dists = np.zeros_like(proj)
    for r_i in range(len(ref_unit)):
        vec_diff = F_norm - np.outer(proj[:, r_i], ref_unit[r_i])
        perp_dists[:, r_i] = np.linalg.norm(vec_diff, axis=1)

    closest_ref = np.argmin(perp_dists, axis=1)
    closest_dist = np.min(perp_dists, axis=1)

    n_sel = len(already_selected)
    niche_counts = np.zeros(len(reference_points), dtype=int)
    for i in range(n_sel):
        niche_counts[closest_ref[i]] += 1

    # Track remaining indices inside last_front [n_sel .. len(combined)-1]
    avail_mask = np.zeros(len(combined), dtype=bool)
    avail_mask[n_sel:] = True
    chosen = list(already_selected)

    excluded_refs = np.zeros(len(reference_points), dtype=bool)

    while len(chosen) < target_size:
        active_refs = np.where(~excluded_refs)[0]
        if len(active_refs) == 0:
            break
        min_count = np.min(niche_counts[active_refs])
        cand_refs = active_refs[niche_counts[active_refs] == min_count]
        chosen_ref = int(cand_refs[int(rng.integers(0, len(cand_refs)))])

        cands_in_niche = [
            idx for idx in range(n_sel, len(combined)) if avail_mask[idx] and closest_ref[idx] == chosen_ref
        ]
        if not cands_in_niche:
            excluded_refs[chosen_ref] = True
            continue

        if min_count == 0:
            pick = min(cands_in_niche, key=lambda idx: float(closest_dist[idx]))
        else:
            pick = int(cands_in_niche[int(rng.integers(0, len(cands_in_niche)))])

        chosen.append(combined[pick])
        avail_mask[pick] = False
        niche_counts[chosen_ref] += 1

    return chosen


__all__ = [
    "calculate_crowding_distance",
    "constrained_non_dominated_sort",
    "generate_das_dennis_reference_points",
    "nsga3_niching_select",
]
