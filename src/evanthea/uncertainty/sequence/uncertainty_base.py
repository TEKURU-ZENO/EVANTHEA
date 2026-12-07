"""Phase 16.1 Base Predictive Uncertainty Estimator Contract & Registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional, Sequence, Type

from evanthea.data.schemas import Mutation
from evanthea.uncertainty.schemas import PredictiveUncertaintyEstimate


class BasePredictiveUncertaintyEstimator(ABC):
    """Unified interface over bootstrap, multi-model ensembles, MC-dropout, and residual estimators."""

    name: str = "base_uncertainty_estimator"

    @abstractmethod
    def estimate(
        self,
        mutations: Sequence[Mutation],
        sequence: Optional[str] = None,
    ) -> PredictiveUncertaintyEstimate:
        raise NotImplementedError


class UncertaintyEstimatorRegistry:
    """Typed registry of predictive uncertainty estimators."""

    def __init__(self) -> None:
        self._builders: Dict[str, Type[BasePredictiveUncertaintyEstimator]] = {}

    def register(self, name: str, cls: Type[BasePredictiveUncertaintyEstimator]) -> None:
        self._builders[name] = cls

    def get(self, name: str) -> Type[BasePredictiveUncertaintyEstimator]:
        if name not in self._builders:
            raise KeyError(f"Unknown uncertainty estimator '{name}'. Registered: {sorted(self._builders)}")
        return self._builders[name]

    def list_names(self) -> Sequence[str]:
        return sorted(self._builders)
