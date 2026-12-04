"""Phase 13.2 Constrained & Missing-Objective-Safe Pareto Dominance."""

from __future__ import annotations

import math
from evanthea.evolution.individual import Individual


def _hard_violation(ind: Individual) -> float:
    feas = ind.metadata.get("feasibility")
    if isinstance(feas, dict) and "hard_violation_score" in feas:
        return float(feas["hard_violation_score"])
    return 0.0 if ind.is_feasible else float(max(len(ind.feasibility_violations), 1))


def constraint_dominates(ind1: Individual, ind2: Individual) -> bool:
    """Constrained Pareto dominance (Deb 2002) with explicit missing-objective safety.

    Rules:
      1. Hard-feasible always dominates hard-infeasible.
      2. Between two hard-infeasible variants, strictly lower hard violation wins.
      3. Between two hard-feasible variants, Pareto dominance runs over shared non-NaN objectives.
    """
    if ind1.is_feasible and not ind2.is_feasible:
        return True
    if not ind1.is_feasible and ind2.is_feasible:
        return False
    if not ind1.is_feasible and not ind2.is_feasible:
        return _hard_violation(ind1) < _hard_violation(ind2) - 1e-9

    if ind1.objectives_vector is None or ind2.objectives_vector is None:
        raise ValueError("Cannot evaluate dominance before objectives_vector is populated.")

    v1 = ind1.objectives_vector
    v2 = ind2.objectives_vector
    n = min(len(v1), len(v2))

    shared = 0
    all_ge = True
    any_gt = False
    for i in range(n):
        a, b = float(v1[i]), float(v2[i])
        if math.isnan(a) or math.isnan(b):
            continue
        shared += 1
        if a < b - 1e-9:
            all_ge = False
            break
        if a > b + 1e-9:
            any_gt = True

    if shared == 0:
        return False
    return bool(all_ge and any_gt)
