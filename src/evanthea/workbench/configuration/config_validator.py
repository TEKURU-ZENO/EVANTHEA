"""Phase 17.1 Strict Scientific & Operational Configuration Validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from evanthea.benchmark.registry import DEFAULT_REGISTRY_PATH, DatasetRegistry
from evanthea.workbench.schemas.experiment_spec import ExperimentSpec


class ConfigurationValidationError(ValueError):
    """Raised when an ExperimentSpec violates scientific, schema, or split-leakage rules."""


@dataclass
class ValidationReport:
    """Structured result of ExperimentSpec validation including restricted-action flags."""

    is_valid: bool
    spec_sha256: str
    restricted_operations_detected: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


class ExperimentConfigValidator:
    """Enforces schema version, dataset role boundaries, budget consistency, and oversight policies."""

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

        if not spec.schema_version.startswith("17."):
            errors.append(f"Incompatible ExperimentSpec schema_version '{spec.schema_version}' (expected '17.x.y').")

        if spec.budget.unique_candidates < spec.optimization.population_size:
            errors.append(
                f"budget.unique_candidates ({spec.budget.unique_candidates}) must be >= "
                f"optimization.population_size ({spec.optimization.population_size})."
            )

        try:
            reg = registry or DatasetRegistry.load(self.registry_path)
            entry = reg.get(spec.target.dataset_id)
            # Prevent confirmatory frozen dataset from being reclassified as development
            if entry.dataset_id == "YAP1_HUMAN_Araya_2012" and spec.target.target_role == "development":
                restricted.append("reclassify_confirmatory_frozen_target")
                errors.append(
                    "YAP1_HUMAN_Araya_2012 is locked as 'confirmatory_frozen' and cannot be run with target_role='development'."
                )
            if spec.target.split_protocol not in entry.supported_split_protocols:
                errors.append(
                    f"Split protocol '{spec.target.split_protocol}' is not supported by '{entry.dataset_id}' "
                    f"(supported: {entry.supported_split_protocols})."
                )
        except Exception as exc:
            errors.append(f"Dataset registry verification failed for '{spec.target.dataset_id}': {exc}")

        if (
            spec.target.target_role == "confirmatory_frozen"
            and spec.execution.human_approval_mode == "autonomous_unrestricted_dev_only"
        ):
            errors.append("human_approval_mode='autonomous_unrestricted_dev_only' is forbidden on confirmatory_frozen targets.")

        if spec.optimization.disable_hard_biological_constraints:
            restricted.append("disable_hard_biological_constraints")
            warnings.append("Hard biological constraints disabled: explicit human approval required.")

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
