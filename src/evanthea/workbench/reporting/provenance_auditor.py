"""Phase 17 Close-Out Audit 3: 12-Dimension Scientific Provenance Completeness Auditor."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Sequence
from pydantic import BaseModel, ConfigDict, Field

from evanthea.structure.schemas import StructuralEvidenceClass
from evanthea.workbench.schemas.execution_state import CandidateDossierRecord
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec

ProvenanceDimensionStatus = Literal[
    "VALID",
    "LEGITIMATE_UNAVAILABLE",
    "INCOMPLETE_DEFECT",
    "INVALID_DEFECT",
]

PROVENANCE_DIMENSIONS_12: tuple[str, ...] = (
    "sequence",
    "dataset",
    "split",
    "model",
    "training",
    "prediction",
    "structure",
    "uncertainty",
    "calibration",
    "acquisition",
    "evaluation",
    "lineage",
)

VALID_STRUCTURAL_CLASSES = frozenset(c.value for c in StructuralEvidenceClass)
REQUIRED_UNCERTAINTY_KEYS_7 = (
    "aleatoric",
    "epistemic",
    "model_disagreement",
    "structural_uncertainty",
    "distributional_ood",
    "data_missingness",
    "calibration_uncertainty",
)


class CandidateProvenanceAuditRecord(BaseModel):
    """Per-candidate 12-dimension provenance audit result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    variant_id: str
    sequence_hash: str
    dimension_status: Dict[str, ProvenanceDimensionStatus]
    defect_reasons: List[str] = Field(default_factory=list)

    @property
    def has_defects(self) -> bool:
        return any(s in {"INCOMPLETE_DEFECT", "INVALID_DEFECT"} for s in self.dimension_status.values())


class ProvenanceAuditSummary(BaseModel):
    """Experiment-level summary across all 12 provenance dimensions."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str
    candidates_audited: int
    total_defects: int
    incomplete_defects: int
    invalid_defects: int
    legitimate_unavailable_counts: Dict[str, int]
    valid_counts: Dict[str, int]
    defect_registry: List[Dict[str, str]] = Field(default_factory=list)
    passed: bool


class ScientificProvenanceAuditor:
    """Audits every candidate dossier across all 12 required scientific provenance dimensions."""

    @staticmethod
    def audit_candidate(
        dossier: CandidateDossierRecord,
        spec: ExperimentSpec,
        known_variant_ids: set[str],
    ) -> CandidateProvenanceAuditRecord:
        statuses: Dict[str, ProvenanceDimensionStatus] = {}
        defects: List[str] = []

        # 1. Sequence provenance
        if len(dossier.sequence_hash) == 64 and len(dossier.sequence) > 0 and (
            dossier.num_mutations == 0 or dossier.canonical_mutations != ""
        ):
            statuses["sequence"] = "VALID"
        else:
            statuses["sequence"] = "INVALID_DEFECT"
            defects.append("sequence: missing sequence, invalid SHA-256 length, or empty canonical_mutations")

        # 2. Dataset provenance
        if dossier.target_id == spec.target.dataset_id and len(dossier.dataset_sha256) == 64:
            statuses["dataset"] = "VALID"
        elif not dossier.dataset_sha256:
            statuses["dataset"] = "INCOMPLETE_DEFECT"
            defects.append("dataset: missing dataset_sha256")
        else:
            statuses["dataset"] = "INVALID_DEFECT"
            defects.append("dataset: target_id mismatch or malformed dataset_sha256")

        # 3. Split provenance
        if dossier.split_protocol == spec.target.split_protocol and len(dossier.split_manifest_sha256) == 64:
            statuses["split"] = "VALID"
        elif not dossier.split_manifest_sha256:
            statuses["split"] = "INCOMPLETE_DEFECT"
            defects.append("split: missing split_manifest_sha256")
        else:
            statuses["split"] = "INVALID_DEFECT"
            defects.append("split: split_protocol mismatch or malformed split_manifest_sha256")

        # 4. Model provenance
        if dossier.surrogate_model_id and dossier.prediction_interval.model_version:
            statuses["model"] = "VALID"
        else:
            statuses["model"] = "INCOMPLETE_DEFECT"
            defects.append("model: missing surrogate_model_id or prediction_interval.model_version")

        # 5. Training & role provenance
        if dossier.target_role == spec.target.target_role and len(dossier.spec_sha256) == 64:
            statuses["training"] = "VALID"
        else:
            statuses["training"] = "INVALID_DEFECT"
            defects.append("training: target_role mismatch or invalid spec_sha256")

        # 6. Prediction & objective evidence provenance
        if (
            "predicted_function" in dossier.computational_objectives
            and set(dossier.computational_objectives.keys()) == set(dossier.objective_evidence_classes.keys())
        ):
            # Ensure computational predictions are never labeled as wet-lab measurements
            bad_ev = [
                k
                for k, v in dossier.objective_evidence_classes.items()
                if "EXPERIMENTAL" in v and not v.startswith("STRUCTURAL_INFERENCE:")
            ]
            if bad_ev:
                statuses["prediction"] = "INVALID_DEFECT"
                defects.append(f"prediction: computational objectives mislabeled as experimental ({bad_ev})")
            else:
                statuses["prediction"] = "VALID"
        else:
            statuses["prediction"] = "INCOMPLETE_DEFECT"
            defects.append("prediction: missing predicted_function or unmapped objective_evidence_classes")

        # 7. Structural provenance (6 Phase 15 evidence classes)
        st_cls = dossier.structural_evidence_class
        si_mode = spec.optimization.structural_intelligence_mode
        if st_cls not in VALID_STRUCTURAL_CLASSES:
            statuses["structure"] = "INVALID_DEFECT"
            defects.append(f"structure: unknown structural_evidence_class '{st_cls}'")
        elif si_mode == "none":
            if st_cls == StructuralEvidenceClass.UNAVAILABLE.value and all(
                v is None for k, v in dossier.structural_metrics.items() if k != "structural_uncertainty"
            ):
                statuses["structure"] = "LEGITIMATE_UNAVAILABLE"
            else:
                statuses["structure"] = "INVALID_DEFECT"
                defects.append("structure: si_mode='none' must report UNAVAILABLE and None structural scores")
        else:
            if st_cls == StructuralEvidenceClass.UNAVAILABLE.value:
                # Allowed if residue unmapped or fault degraded, PROVIDED metrics are None (never fake 0.0!)
                non_null = [
                    k
                    for k, v in dossier.structural_metrics.items()
                    if k != "structural_uncertainty" and v is not None
                ]
                if non_null:
                    statuses["structure"] = "INVALID_DEFECT"
                    defects.append(f"structure: UNAVAILABLE evidence has non-null fabricated scores {non_null}")
                else:
                    statuses["structure"] = "LEGITIMATE_UNAVAILABLE"
            else:
                if dossier.structural_source_id and dossier.structural_metrics.get("structural_plausibility") is not None:
                    statuses["structure"] = "VALID"
                else:
                    statuses["structure"] = "INCOMPLETE_DEFECT"
                    defects.append("structure: active structural class missing structural_source_id or plausibility")

        # 8. Uncertainty provenance (all 7 dimensions explicitly present in dict)
        u_keys = set(dossier.uncertainty_vector.keys())
        if not set(REQUIRED_UNCERTAINTY_KEYS_7).issubset(u_keys):
            statuses["uncertainty"] = "INCOMPLETE_DEFECT"
            defects.append(f"uncertainty: missing 7D keys {sorted(set(REQUIRED_UNCERTAINTY_KEYS_7) - u_keys)}")
        elif not spec.optimization.ucal_enabled:
            statuses["uncertainty"] = "LEGITIMATE_UNAVAILABLE"
        elif dossier.uncertainty_vector.get("epistemic") is None or dossier.uncertainty_vector.get("aleatoric") is None:
            statuses["uncertainty"] = "INCOMPLETE_DEFECT"
            defects.append("uncertainty: ucal_enabled=True but epistemic/aleatoric is None")
        else:
            statuses["uncertainty"] = "VALID"

        # 9. Calibration provenance (Audit 5 honest calibration status)
        pi = dossier.prediction_interval
        if pi.calibration_status == "CALIBRATED":
            if (
                not spec.optimization.ucal_enabled
                or spec.optimization.calibration_method == "uncalibrated"
                or pi.calibration_method in {"uncalibrated", "uncalibrated_surrogate_std", "none"}
            ):
                statuses["calibration"] = "INVALID_DEFECT"
                defects.append("calibration: interval falsely labeled CALIBRATED under uncalibrated configuration")
            elif pi.lower_bound is None or pi.upper_bound is None or pi.lower_bound > pi.upper_bound:
                statuses["calibration"] = "INVALID_DEFECT"
                defects.append("calibration: malformed CALIBRATED bounds")
            else:
                statuses["calibration"] = "VALID"
        elif pi.calibration_status in {"UNCALIBRATED", "INSUFFICIENT_DATA"}:
            if pi.lower_bound is not None and pi.upper_bound is not None and pi.lower_bound <= pi.upper_bound:
                statuses["calibration"] = (
                    "LEGITIMATE_UNAVAILABLE"
                    if (not spec.optimization.ucal_enabled or spec.optimization.calibration_method == "uncalibrated")
                    else "VALID"
                )
            else:
                statuses["calibration"] = "INVALID_DEFECT"
                defects.append("calibration: malformed UNCALIBRATED/INSUFFICIENT_DATA bounds")
        elif pi.calibration_status == "UNAVAILABLE":
            statuses["calibration"] = "LEGITIMATE_UNAVAILABLE" if not spec.optimization.ucal_enabled else "INCOMPLETE_DEFECT"
            if spec.optimization.ucal_enabled:
                defects.append("calibration: UNAVAILABLE despite ucal_enabled=True")
        else:
            statuses["calibration"] = "INVALID_DEFECT"
            defects.append(f"calibration: unknown status '{pi.calibration_status}'")

        # 10. Acquisition provenance
        if not spec.optimization.ucal_enabled:
            if dossier.acquisition_decision_id is None:
                statuses["acquisition"] = "LEGITIMATE_UNAVAILABLE"
            else:
                statuses["acquisition"] = "VALID"
        else:
            if dossier.acquisition_decision_id and dossier.acquisition_strategy and dossier.acquisition_rationale:
                statuses["acquisition"] = "VALID"
            else:
                statuses["acquisition"] = "INCOMPLETE_DEFECT"
                defects.append("acquisition: ucal_enabled=True but missing decision_id, strategy, or rationale")

        # 11. Evaluation & assay separation provenance
        if dossier.evaluation_cost_units > 0.0 and (
            (dossier.experimental_verification_status == "UNMEASURED" and dossier.posthoc_experimental_score is None)
            or (
                dossier.experimental_verification_status == "EXACT_MATCH_POSTHOC_VERIFIED"
                and dossier.posthoc_experimental_score is not None
            )
        ):
            statuses["evaluation"] = "VALID"
        else:
            statuses["evaluation"] = "INVALID_DEFECT"
            defects.append("evaluation: inconsistent experimental_verification_status vs posthoc_experimental_score")

        # 12. Lineage provenance
        if dossier.generation_discovered == 0:
            if all(pid in known_variant_ids for pid in dossier.parent_ids) and dossier.origin_operator:
                statuses["lineage"] = "VALID"
            else:
                statuses["lineage"] = "INVALID_DEFECT"
                defects.append("lineage: gen-0 candidate has unknown parent_ids or empty origin_operator")
        else:
            if (
                len(dossier.parent_ids) >= 1
                and all(pid in known_variant_ids for pid in dossier.parent_ids)
                and dossier.origin_operator
            ):
                statuses["lineage"] = "VALID"
            elif not dossier.parent_ids:
                statuses["lineage"] = "INCOMPLETE_DEFECT"
                defects.append(f"lineage: gen-{dossier.generation_discovered} candidate missing parent_ids")
            else:
                statuses["lineage"] = "INVALID_DEFECT"
                defects.append(f"lineage: parent_ids {dossier.parent_ids} missing from known lineage graph")

        return CandidateProvenanceAuditRecord(
            variant_id=dossier.variant_id,
            sequence_hash=dossier.sequence_hash,
            dimension_status=statuses,
            defect_reasons=defects,
        )

    @classmethod
    def audit_experiment(
        cls,
        experiment_id: str,
        spec: ExperimentSpec,
        dossiers: Sequence[CandidateDossierRecord],
        known_variant_ids: set[str],
    ) -> ProvenanceAuditSummary:
        valid_counts = {dim: 0 for dim in PROVENANCE_DIMENSIONS_12}
        legit_unavail_counts = {dim: 0 for dim in PROVENANCE_DIMENSIONS_12}
        incomplete_cnt = 0
        invalid_cnt = 0
        defect_rows: List[Dict[str, str]] = []

        for d in dossiers:
            rec = cls.audit_candidate(d, spec, known_variant_ids)
            for dim, st in rec.dimension_status.items():
                if st == "VALID":
                    valid_counts[dim] += 1
                elif st == "LEGITIMATE_UNAVAILABLE":
                    legit_unavail_counts[dim] += 1
                elif st == "INCOMPLETE_DEFECT":
                    incomplete_cnt += 1
                elif st == "INVALID_DEFECT":
                    invalid_cnt += 1
            for reason in rec.defect_reasons:
                dim_name = reason.split(":", 1)[0]
                defect_rows.append(
                    {
                        "experiment_id": experiment_id,
                        "variant_id": d.variant_id,
                        "sequence_hash": d.sequence_hash,
                        "dimension": dim_name,
                        "status": rec.dimension_status.get(dim_name, "INVALID_DEFECT"),
                        "reason": reason,
                    }
                )

        total_defects = incomplete_cnt + invalid_cnt
        return ProvenanceAuditSummary(
            experiment_id=experiment_id,
            candidates_audited=len(dossiers),
            total_defects=total_defects,
            incomplete_defects=incomplete_cnt,
            invalid_defects=invalid_cnt,
            legitimate_unavailable_counts=legit_unavail_counts,
            valid_counts=valid_counts,
            defect_registry=defect_rows,
            passed=(total_defects == 0 and len(dossiers) > 0),
        )
