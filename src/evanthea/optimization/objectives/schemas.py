"""Phase 13.0 & 13.1 Pydantic V2 objective contracts, provenance, and missing-value schemas."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, model_validator

from evanthea.evolution.objectives import ObjectiveDirection
from evanthea.memory.semantic.ontology import MemoryEvidenceStatus


MissingObjectivePolicy = Literal["explicit_missing", "penalize", "exclude_from_dominance"]


class ObjectiveProvenance(BaseModel):
    """Explicit biological provenance preventing surrogate predictions from masquerading as measured truth."""

    objective_name: str
    evidence_status: MemoryEvidenceStatus
    source_name: str = Field(..., min_length=1)
    target_id: str = Field(..., min_length=1)
    units: str = "unitless"
    data_split_role: str = "search_time"
    uncertainty: Optional[float] = None
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @model_validator(mode="after")
    def prevent_heldout_and_surrogate_confusion(self) -> "ObjectiveProvenance":
        if self.data_split_role in {"held_out_test", "test", "blind_test"}:
            raise ValueError("Held-out experimental test labels cannot populate search-time objective provenance.")
        if self.evidence_status == "MEASURED" and "surrogate" in self.source_name.lower():
            raise ValueError("Surrogate outputs must not carry evidence_status='MEASURED'.")
        return self


class ObjectiveSpec(BaseModel):
    """Configuration contract for one evolutionary objective."""

    name: str = Field(..., min_length=1)
    direction: ObjectiveDirection = ObjectiveDirection.MAXIMIZE
    weight: float = 1.0
    units: str = "unitless"
    evidence_status: MemoryEvidenceStatus = "PREDICTED"
    source_name: str = "surrogate_model"
    missing_policy: MissingObjectivePolicy = "explicit_missing"
    ref_low: float = 0.0
    ref_high: float = 1.0
    description: str = ""


class ObjectiveAvailability(BaseModel):
    """Compatibility declaration indicating whether an objective endpoint exists for a target/track."""

    target_id: str
    track: Literal["blind_library_screening", "unconstrained_de_novo"]
    objective_name: str
    is_available: bool
    evidence_status: MemoryEvidenceStatus
    reason: str = ""


class EvaluatedObjectiveValue(BaseModel):
    """One scalar objective evaluation with normalized value, missingness flag, and provenance."""

    name: str
    raw_value: Optional[float] = None
    normalized_value: Optional[float] = None
    is_missing: bool = False
    uncertainty: Optional[float] = None
    provenance: ObjectiveProvenance


class ObjectiveVectorResult(BaseModel):
    """Full typed multi-objective evaluation packet for one variant."""

    variant_id: str
    sequence_hash: str
    values: Dict[str, EvaluatedObjectiveValue] = Field(default_factory=dict)
    ordered_names: List[str] = Field(default_factory=list)
    normalized_vector: List[float] = Field(default_factory=list)
    missing_objectives: List[str] = Field(default_factory=list)
    provenance_summary: Dict[str, int] = Field(default_factory=dict)

    @property
    def has_missing(self) -> bool:
        return len(self.missing_objectives) > 0

    def as_tuple(self) -> Tuple[float, ...]:
        return tuple(self.normalized_vector)
