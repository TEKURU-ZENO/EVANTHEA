"""Phase 13.2 Pareto Dominance, Constrained Sorting, NSGA-III Niching, Archive & Indicators."""

from evanthea.optimization.pareto.archive import ParetoArchiveManager
from evanthea.optimization.pareto.dominance import constraint_dominates
from evanthea.optimization.pareto.indicators import (
    compute_epsilon_indicator,
    compute_generational_distance,
    compute_igd_plus,
    compute_safe_hypervolume,
    evaluate_pareto_indicators,
)
from evanthea.optimization.pareto.sorting import (
    constrained_non_dominated_sort,
    generate_das_dennis_reference_points,
    nsga3_niching_select,
)

__all__ = [
    "ParetoArchiveManager",
    "compute_epsilon_indicator",
    "compute_generational_distance",
    "compute_igd_plus",
    "compute_safe_hypervolume",
    "constrained_non_dominated_sort",
    "constraint_dominates",
    "evaluate_pareto_indicators",
    "generate_das_dennis_reference_points",
    "nsga3_niching_select",
]
