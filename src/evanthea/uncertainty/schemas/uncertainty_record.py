"""Phase 16.0–16.4 Typed Seven-Dimension Uncertainty & Multi-Source Aggregation Schemas."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

UncertaintyType = Literal[
    "aleatoric",
    "epistemic",
    "model_disagreement",
    "structural_uncertainty",
    "distributional_ood",
    "data_missingness",
    "calibration_uncertainty",
]

SourceAvailabilityStatus = Literal["available", "partial", "unavailable"]


class PredictionInterval(BaseModel):
    """Calibrated predictive interval without silently assuming Gaussianity unless specified."""

    lower: float
    upper: float
    nominal_coverage: float = 0.90
    method: str = "uncalibrated_normal"

    @property
    def width(self) -> float:
        return float(max(0.0, self.upper - self.lower))


class PredictiveUncertaintyEstimate(BaseModel):
    """Sequence/surrogate uncertainty decomposition separating epistemic, aleatoric, disagreement & OOD."""

    mean: float
    epistemic_std: float
    aleatoric_std: float = 0.0
    total_std: float
    disagreement_std: float = 0.0
    ood_score: float = 0.0
    in_applicability_domain: bool = True
    missingness_rate: float = 0.0
    member_predictions: List[float] = Field(default_factory=list)
    interval: Optional[PredictionInterval] = None
    evidence_status: str = "PREDICTED"
    method_name: str = "unknown"


class StructuralUncertaintyReport(BaseModel):
    """Typed structural uncertainty breakdown anchored to Phase 15 structural evidence."""

    overall_structural_uncertainty: Optional[float]
    coverage_uncertainty: float = 1.0
    ensemble_rmsf_uncertainty: Optional[float] = None
    cross_model_disagreement: Optional[float] = None
    confidence_uncertainty: Optional[float] = None
    mutation_impact_uncertainty: Optional[float] = None
    evidence_status: str = "UNAVAILABLE"
    source_availability: SourceAvailabilityStatus = "unavailable"
    limitations: List[str] = Field(default_factory=list)


class MultiSourceUncertaintyReport(BaseModel):
    """Primary structured uncertainty vector across all EVANTHEA evidence subsystems."""

    variant_id: str
    sequence_hash: str
    source_status: Dict[str, SourceAvailabilityStatus] = Field(default_factory=dict)
    uncertainty_vector: Dict[UncertaintyType, Optional[float]] = Field(default_factory=dict)
    calibrated_mean: float
    calibrated_std: float
    prediction_interval: PredictionInterval
    overall_epistemic_score: float
    out_of_distribution: bool = False
    evidence_coverage: float = 1.0
    notes: List[str] = Field(default_factory=list)
