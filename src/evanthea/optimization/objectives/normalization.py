"""Phase 13.1 Direction-aware normalization and missing-objective handling."""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

from evanthea.evolution.objectives import ObjectiveDirection
from evanthea.optimization.objectives.schemas import MissingObjectivePolicy, ObjectiveSpec


class DirectionAwareNormalizer:
    """Aligns mixed maximize/minimize objectives onto [0, 1]-centered comparable scales using fixed bounds."""

    def __init__(self, specs: Sequence[ObjectiveSpec]) -> None:
        self.specs: Dict[str, ObjectiveSpec] = {s.name: s for s in specs}

    def update_bounds_from_training(self, name: str, raw_values: Sequence[float]) -> None:
        """Sets normalization bounds exclusively from training/reference samples (never test leakage)."""
        if name not in self.specs:
            raise KeyError(f"Unknown objective '{name}'")
        finite = [float(v) for v in raw_values if v is not None and not math.isnan(float(v)) and math.isfinite(float(v))]
        if not finite:
            return
        lo = float(np.quantile(finite, 0.02))
        hi = float(np.quantile(finite, 0.98))
        if hi <= lo + 1e-9:
            lo = float(min(finite))
            hi = float(max(finite)) + 1.0
        self.specs[name] = self.specs[name].model_copy(update={"ref_low": lo, "ref_high": hi})

    def normalize(
        self,
        name: str,
        raw_value: Optional[float],
        fallback_penalty: float = -1.0,
    ) -> Tuple[Optional[float], bool]:
        """Normalizes a single objective so higher is ALWAYS better; detects NaN/missing values cleanly.

        Returns:
            (normalized_value_or_None, is_missing)
        """
        spec = self.specs[name]
        if raw_value is None or math.isnan(float(raw_value)) or not math.isfinite(float(raw_value)):
            policy: MissingObjectivePolicy = spec.missing_policy
            if policy == "penalize":
                return float(fallback_penalty), True
            return None, True

        val = float(raw_value)
        span = max(spec.ref_high - spec.ref_low, 1e-6)
        unit = (val - spec.ref_low) / span
        aligned = unit if spec.direction == ObjectiveDirection.MAXIMIZE else (1.0 - unit)
        return float(np.clip(aligned, -0.5, 2.0)), False
