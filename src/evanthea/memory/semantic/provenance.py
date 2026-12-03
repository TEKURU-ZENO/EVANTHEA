"""Provenance tracking and leakage-prevention guards for Semantic Evolutionary Memory."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Optional
from pydantic import BaseModel, Field, model_validator

from evanthea.memory.semantic.ontology import DEFAULT_PROVENANCE_WEIGHTS, MemoryEvidenceStatus


class MemoryEvidenceProvenance(BaseModel):
    """Tracks origin, measurement status, sequence background, and uncertainty for every memory item."""

    evidence_id: str = Field(..., min_length=1)
    evidence_status: MemoryEvidenceStatus
    source_name: str = Field(..., min_length=1, description="e.g. train_experimental, surrogate_prediction, blosum_prior")
    target_id: str = Field(..., min_length=1)
    assay_property: str = "fitness"
    sequence_background_hash: str = Field(..., min_length=1)
    data_split_role: str = Field(
        "search_time",
        description="Must be 'train', 'validation', 'search_time', or 'prior'; NEVER 'held_out_test'.",
    )
    measurement_uncertainty: Optional[float] = None
    generation: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @model_validator(mode="after")
    def prevent_heldout_contamination_and_status_confusion(self) -> "MemoryEvidenceProvenance":
        if self.data_split_role in {"held_out_test", "test", "blind_test"}:
            raise ValueError(
                "Held-out test measurements are strictly forbidden inside semantic memory construction or updates."
            )
        if self.evidence_status == "MEASURED" and "surrogate" in self.source_name.lower():
            raise ValueError("Surrogate predictions cannot be tagged as MEASURED experimental evidence.")
        return self

    @property
    def provenance_weight(self) -> float:
        """Returns scalar reliability prior determined by evidence_status."""
        return float(DEFAULT_PROVENANCE_WEIGHTS[self.evidence_status])

    @property
    def is_experimental_measured(self) -> bool:
        """Returns True iff evidence comes from a real experimental observation (never surrogate)."""
        return self.evidence_status == "MEASURED"


def make_evidence_id(prefix: str, *parts: object) -> str:
    """Builds a deterministic compact ID from semantic coordinates."""
    raw = "|".join(str(p) for p in parts)
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}_{digest}"
