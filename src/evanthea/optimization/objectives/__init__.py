"""Typed multi-objective evaluation schemas, registry, normalization, and cached evaluator."""

from evanthea.optimization.objectives.evaluator import (
    TypedMultiObjectiveEvaluator,
    compute_stability_solubility_score,
)
from evanthea.optimization.objectives.normalization import DirectionAwareNormalizer
from evanthea.optimization.objectives.registry import ObjectiveCompatibilityRegistry
from evanthea.optimization.objectives.schemas import (
    EvaluatedObjectiveValue,
    MissingObjectivePolicy,
    ObjectiveAvailability,
    ObjectiveProvenance,
    ObjectiveSpec,
    ObjectiveVectorResult,
)

__all__ = [
    "DirectionAwareNormalizer",
    "EvaluatedObjectiveValue",
    "MissingObjectivePolicy",
    "ObjectiveAvailability",
    "ObjectiveCompatibilityRegistry",
    "ObjectiveProvenance",
    "ObjectiveSpec",
    "ObjectiveVectorResult",
    "TypedMultiObjectiveEvaluator",
    "compute_stability_solubility_score",
]
