"""Phase 18.1E Validation-Layer Provenance Wrapper Reusing Phase 17 Close-Out 12-Dimension Auditor."""

from __future__ import annotations

from typing import Sequence

from evanthea.workbench.reporting.provenance_auditor import (
    PROVENANCE_DIMENSIONS_12,
    ProvenanceAuditSummary,
    ScientificProvenanceAuditor,
)
from evanthea.workbench.schemas.execution_state import CandidateDossierRecord
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec


class ValidationProvenanceAuditor:
    """Audits Phase 18 candidate dossiers across all 12 scientific provenance dimensions."""

    DIMENSIONS = PROVENANCE_DIMENSIONS_12

    @staticmethod
    def audit_dossiers(
        experiment_id: str,
        spec: ExperimentSpec,
        dossiers: Sequence[CandidateDossierRecord],
        known_variant_ids: set[str],
    ) -> ProvenanceAuditSummary:
        return ScientificProvenanceAuditor.audit_experiment(
            experiment_id=experiment_id,
            spec=spec,
            dossiers=dossiers,
            known_variant_ids=known_variant_ids,
        )
