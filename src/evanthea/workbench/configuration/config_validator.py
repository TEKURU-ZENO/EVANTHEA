"""Phase 17.1 Close-Out Hardened Scientific, Role-Governance & Resource-Limit Validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec


class ConfigurationValidationError(ValueError):
    """Raised when an ExperimentSpec violates scientific, schema, governance, or resource rules."""


@dataclass
class ValidationReport:
    """Structured result of ExperimentSpec validation including restricted-action flags."""

    is_valid: bool
    spec_sha256: str
    restricted_operations_detected: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class ExperimentConfigValidator:
    """Enforces schema version, role governance (Audit 4), split rules, and explicit resource limits (Audit 6)."""

    def __init__(self, registry_path: Path = DEFAULT_REGISTRY_PATH) -> None:
        self.registry_path = Path(registry_path)

    def validate(
        self,
        spec: ExperimentSpec,
        registry: Optional[DatasetRegistry] = None,
        strict_raise: bool = True,
    ) -> ValidationReport:
        errors: List[str] = []
        warnings: List[str] = []
        restricted: List[str] = []

        if not (spec.schema_version.startswith("17.") or spec.schema_version.startswith("18.")):
            errors.append(
                f"Incompatible ExperimentSpec schema_version '{spec.schema_version}' (expected '17.x.y' or '18.x.y')."
            )

        if spec.budget.unique_candidates < spec.optimization.population_size:
            errors.append(
                f"budget.unique_candidates ({spec.budget.unique_candidates}) must be >= "
                f"optimization.population_size ({spec.optimization.population_size})."
            )

        # Audit 6: Require explicit compute, wall-time, RAM, and GPU memory limits when mandated
        if spec.budget.require_explicit_resource_limits or spec.target.target_role == "final_validation":
            missing_limits = []
            if spec.budget.max_compute_units is None:
                missing_limits.append("budget.max_compute_units")
            if spec.budget.max_wall_time_sec is None:
                missing_limits.append("budget.max_wall_time_sec")
            if spec.budget.max_memory_gb is None:
                missing_limits.append("budget.max_memory_gb")
            if spec.budget.max_gpu_memory_gb is None:
                missing_limits.append("budget.max_gpu_memory_gb")
            if missing_limits:
                errors.append(
                    f"Explicit resource limits required for role='{spec.target.target_role}' "
                    f"(missing: {', '.join(missing_limits)})."
                )

        # Resolve FireProtDB subset syntax e.g. "FireProtDB_ddG_v2__P00648"
        base_ds_id = spec.target.dataset_id.split("__")[0]
        try:
            reg = registry or DatasetRegistry.load(self.registry_path)
            entry = reg.get(base_ds_id)
            if entry.dataset_id == "YAP1_HUMAN_Araya_2012" and spec.target.target_role == "development":
                restricted.append("reclassify_confirmatory_frozen_target")
                errors.append(
                    "YAP1_HUMAN_Araya_2012 is locked as 'confirmatory_frozen' and cannot be run with target_role='development'."
                )
            if entry.dataset_id == "BLAT_ECOLX_Firnberg_2014" and spec.target.target_role == "development":
                restricted.append("reclassify_external_evaluation_target")
                errors.append(
                    "BLAT_ECOLX_Firnberg_2014 is locked for external evaluation and cannot be reclassified as 'development'."
                )
            if entry.dataset_id == "P53_HUMAN_Giacomelli_NULL_Nutlin_2018" and spec.target.target_role == "development":
                restricted.append("reclassify_independent_validation_target")
                errors.append(
                    "P53_HUMAN_Giacomelli_NULL_Nutlin_2018 is locked as an untouched Phase 18 independent validation target and cannot be used as 'development'."
                )
            if spec.target.split_protocol not in entry.supported_split_protocols:
                errors.append(
                    f"Split protocol '{spec.target.split_protocol}' is not supported by '{entry.dataset_id}' "
                    f"(supported: {entry.supported_split_protocols})."
                )
        except Exception as exc:
            errors.append(f"Dataset registry verification failed for '{spec.target.dataset_id}': {exc}")

        # Audit 4: Unified Execution Authorization Policy across ALL non-development roles
        if (
            spec.target.target_role in {"confirmatory_frozen", "external_evaluation", "reproduction", "final_validation"}
            and spec.execution.human_approval_mode == "autonomous_unrestricted_dev_only"
        ):
            errors.append(
                f"human_approval_mode='autonomous_unrestricted_dev_only' is strictly prohibited for "
                f"target_role='{spec.target.target_role}'."
            )

        if spec.optimization.disable_hard_biological_constraints:
            restricted.append("disable_hard_biological_constraints")
            warnings.append("Hard biological constraints disabled: explicit experiment-bound human approval required.")

        if spec.budget.unique_candidates > 5000:
            restricted.append("high_budget_override")
            warnings.append("High evaluation budget (>5000 unique candidates) requires explicit approval.")

        rep = ValidationReport(
            is_valid=(len(errors) == 0),
            spec_sha256=spec.compute_spec_sha256(),
            restricted_operations_detected=restricted,
            warnings=warnings,
            errors=errors,
        )
        if strict_raise and not rep.is_valid:
            raise ConfigurationValidationError("; ".join(errors))
        return rep
