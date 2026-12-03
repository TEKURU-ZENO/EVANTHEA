"""Phase 11.0 Pydantic V2 data contracts for the unified multi-protein benchmark registry.

Enforces:
  1. Immutable raw score semantics and explicit sign conventions (e.g., ddG vs. dTm separation).
  2. Honest provenance locking (`YAP1_HUMAN_Araya_2012` marked as FROZEN_BENCHMARK_REFERENCE).
  3. Protocol-specific split-leakage verification rules (never forcing contradictory cross-protocol rules).
  4. Explicit model capability declarations and coverage-aware evaluation records.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Final, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field, model_validator

from evanthea.constants import DDG_SIGN_STABILIZING_NEGATIVE


SplitProtocolName = Literal[
    "random",
    "replicate_grouped",
    "mutation_order",
    "position_held_out",
    "family_held_out",
    "external_frozen_reference",
]

# Protocol-specific prohibited leakage keys that must equal 0 inside BenchmarkSplitManifest.leakage_verification
PROTOCOL_LEAKAGE_REQUIREMENTS: Final[Dict[SplitProtocolName, Tuple[str, ...]]] = {
    "random": (
        "train_val_id_overlap",
        "train_test_id_overlap",
        "val_test_id_overlap",
        "train_val_hash_overlap",
        "train_test_hash_overlap",
        "val_test_hash_overlap",
    ),
    "replicate_grouped": (
        "train_val_hash_overlap",
        "train_test_hash_overlap",
        "val_test_hash_overlap",
        "replicate_key_overlap",
    ),
    "mutation_order": (
        "train_val_hash_overlap",
        "train_test_hash_overlap",
        "val_test_hash_overlap",
        "order_boundary_overlap",
    ),
    "position_held_out": (
        "train_val_hash_overlap",
        "train_test_hash_overlap",
        "val_test_hash_overlap",
        "position_overlap",
    ),
    "family_held_out": (
        "train_val_hash_overlap",
        "train_test_hash_overlap",
        "val_test_hash_overlap",
        "family_overlap",
    ),
    "external_frozen_reference": (
        "train_val_hash_overlap",
        "train_test_hash_overlap",
        "val_test_hash_overlap",
    ),
}


class ScoreSemantics(BaseModel):
    """Explicit biological score definition preventing cross-assay conflation and silent sign flips."""

    score_column: str = Field(..., min_length=1)
    property_name: str = Field(..., min_length=1)
    units: str = Field(..., min_length=1)
    direction: Literal["higher_is_better", "lower_is_better"]
    sign_convention: Optional[str] = None
    optimization_transform: Literal["identity", "negate"] = "identity"
    notes: Optional[str] = None

    @model_validator(mode="after")
    def validate_sign_and_direction_consistency(self) -> "ScoreSemantics":
        if self.sign_convention == DDG_SIGN_STABILIZING_NEGATIVE:
            if self.direction != "lower_is_better":
                raise ValueError(
                    "ddg_negative_stabilizing requires direction='lower_is_better' (negative ddG is stabilizing)."
                )
            if self.optimization_transform != "negate":
                raise ValueError(
                    "ddg_negative_stabilizing requires optimization_transform='negate' for maximization."
                )
        if self.direction == "higher_is_better" and self.optimization_transform != "identity":
            raise ValueError(
                "higher_is_better endpoints must preserve optimization_transform='identity'."
            )
        return self


class DatasetRegistryEntry(BaseModel):
    """Canonical metadata, provenance, column mapping, and protocol contract for a registered dataset."""

    dataset_id: str = Field(..., min_length=1)
    version: str = Field(..., min_length=1)
    source_family: Literal["proteingym", "fireprotdb"]
    benchmark_role: Literal[
        "established_dms",
        "combinatorial_dms",
        "frozen_phase10_reference",
        "independent_dms",
        "stability_ddg",
        "stability_dtm",
    ]
    protein_name: str = Field(..., min_length=1)
    uniprot_accession: Optional[str] = None
    organism: Optional[str] = None
    leakage_group: str = Field(..., min_length=1)
    reference_fasta_path: Optional[str] = None
    reference_sequence_sha256: Optional[str] = None
    raw_data_path: str = Field(..., min_length=1)
    processed_data_path: Optional[str] = None
    raw_data_sha256: Optional[str] = None
    publication: str = Field(..., min_length=1)
    dataset_url: str = Field(..., min_length=1)
    license: str = Field(..., min_length=1)
    assay_name: str = Field(..., min_length=1)
    experimental_conditions: Dict[str, Any] = Field(default_factory=dict)
    column_mapping: Dict[str, str] = Field(default_factory=dict)
    mutation_notation: str = Field(..., min_length=1)
    coordinate_mapping: str = Field(..., min_length=1)
    score_semantics: ScoreSemantics
    replicate_policy: Literal[
        "mean_by_canonical_mutation",
        "median_by_canonical_mutation",
        "keep_raw_with_group_id",
    ]
    validation_policy: Dict[str, Any] = Field(default_factory=dict)
    supported_split_protocols: List[SplitProtocolName] = Field(..., min_length=1)
    exclusions: List[str] = Field(default_factory=list)
    prior_phase_exposure: List[str] = Field(default_factory=list)
    status: Literal["ACTIVE", "FROZEN_BENCHMARK_REFERENCE"] = "ACTIVE"

    @model_validator(mode="after")
    def validate_scientific_contracts(self) -> "DatasetRegistryEntry":
        # Prevent YAP1 from being quietly marked as an untouched external target after Phase 10
        if self.dataset_id == "YAP1_HUMAN_Araya_2012":
            if self.benchmark_role != "frozen_phase10_reference" or self.status != "FROZEN_BENCHMARK_REFERENCE":
                raise ValueError(
                    "YAP1_HUMAN_Araya_2012 must remain benchmark_role='frozen_phase10_reference' and "
                    "status='FROZEN_BENCHMARK_REFERENCE' following Phase 10 evaluation."
                )
            if "Phase 10" not in self.prior_phase_exposure:
                raise ValueError("YAP1_HUMAN_Araya_2012 must declare 'Phase 10' in prior_phase_exposure.")

        # Enforce explicit FireProtDB ddG vs dTm endpoint separation
        if self.source_family == "fireprotdb":
            if self.benchmark_role == "stability_ddg":
                if self.score_semantics.score_column != "ddG":
                    raise ValueError("stability_ddg entries must map score_column='ddG'.")
                if self.score_semantics.property_name != "thermodynamic_stability_ddg":
                    raise ValueError("stability_ddg entries must use property_name='thermodynamic_stability_ddg'.")
            elif self.benchmark_role == "stability_dtm":
                if self.score_semantics.score_column != "dTm":
                    raise ValueError("stability_dtm entries must map score_column='dTm'.")
                if self.score_semantics.property_name != "thermal_stability_dtm":
                    raise ValueError("stability_dtm entries must use property_name='thermal_stability_dtm'.")
                if self.score_semantics.direction != "higher_is_better":
                    raise ValueError("stability_dtm must have direction='higher_is_better'.")
            else:
                raise ValueError(
                    f"FireProtDB entry '{self.dataset_id}' must use benchmark_role 'stability_ddg' or 'stability_dtm'."
                )
        return self


class DatasetRegistryManifest(BaseModel):
    """Root registry manifest referencing all qualified dataset YAML definitions."""

    registry_version: str = "1.0"
    created_utc: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    artifact_retention_policy: Dict[str, Any] = Field(default_factory=dict)
    dataset_files: List[str] = Field(..., min_length=1)


class BenchmarkSplitManifest(BaseModel):
    """Reproducible, SHA-256-verified dataset split manifest with protocol-specific leakage checks."""

    dataset_id: str
    protocol: SplitProtocolName
    research_question: str
    train_order: List[int] = Field(default_factory=list)
    validation_order: List[int] = Field(default_factory=list)
    test_order: List[int] = Field(default_factory=list)
    seed: int
    dataset_sha256: str
    train_ids_sha256: str
    validation_ids_sha256: str
    test_ids_sha256: str
    n_train: int = 0
    n_val: int = 0
    n_test: int = 0
    compact_mode: bool = False
    regeneration_command: Optional[str] = None
    train_variant_ids: List[str] = Field(default_factory=list)
    validation_variant_ids: List[str] = Field(default_factory=list)
    test_variant_ids: List[str] = Field(default_factory=list)
    leakage_verification: Dict[str, int] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    protocol_version: str = "1.1"

    @model_validator(mode="after")
    def validate_protocol_specific_leakage(self) -> "BenchmarkSplitManifest":
        if self.n_train == 0 and self.train_variant_ids:
            self.n_train = len(self.train_variant_ids)
        if self.n_val == 0 and self.validation_variant_ids:
            self.n_val = len(self.validation_variant_ids)
        if self.n_test == 0 and self.test_variant_ids:
            self.n_test = len(self.test_variant_ids)

        required_keys = PROTOCOL_LEAKAGE_REQUIREMENTS[self.protocol]
        missing = [k for k in required_keys if k not in self.leakage_verification]
        if missing:
            raise ValueError(
                f"BenchmarkSplitManifest for protocol '{self.protocol}' missing leakage checks: {missing}"
            )
        nonzero = {k: self.leakage_verification[k] for k in required_keys if self.leakage_verification[k] != 0}
        if nonzero:
            raise ValueError(
                f"Protocol '{self.protocol}' failed zero-leakage verification: {nonzero}"
            )
        return self


class ModelCapabilityDeclaration(BaseModel):
    """Explicit capability contract declaring supported split protocols and model requirements."""

    model_name: str
    category: Literal[
        "non_learning",
        "statistical",
        "linear",
        "ensemble",
        "gradient_boosting",
        "plm_zero_shot",
        "surrogate",
        "hybrid_plm_surrogate",
    ]
    supported_protocols: List[SplitProtocolName]
    requires_single_mutants_in_train: bool = False
    requires_embeddings_or_plm: bool = False
    provides_uncertainty: bool = False
    notes: Optional[str] = None


class BenchmarkMetricRecord(BaseModel):
    """Coverage-aware regression, ranking, uncertainty, and compute record for one model run."""

    dataset_id: str
    assay_property: str
    protocol: SplitProtocolName
    seed: int
    model_name: str
    model_category: str
    status: Literal["COMPLETED", "UNSUPPORTED", "FAILED"]
    unsupported_reason: Optional[str] = None
    n_train: int = 0
    n_val: int = 0
    n_test_total: int = 0
    n_valid_predictions: int = 0
    coverage: float = Field(0.0, ge=0.0, le=1.0)
    mae: Optional[float] = None
    rmse: Optional[float] = None
    pearson_r: Optional[float] = None
    spearman_rho: Optional[float] = None
    r2: Optional[float] = None
    ndcg_at_50: Optional[float] = None
    ndcg_at_100: Optional[float] = None
    top5pct_enrichment: Optional[float] = None
    top10pct_enrichment: Optional[float] = None
    top5pct_hit_rate: Optional[float] = None
    top10pct_hit_rate: Optional[float] = None
    precision_at_20: Optional[float] = None
    calibration_ece: Optional[float] = None
    pi_coverage_95: Optional[float] = None
    pi_width_95: Optional[float] = None
    uncertainty_error_spearman: Optional[float] = None
    ood_auroc: Optional[float] = None
    runtime_sec: float = 0.0
    peak_memory_mb: Optional[float] = None
    forward_passes: Optional[int] = None
    unique_sequences_evaluated: int = 0
    target_transform_mode: str = "identity"
    target_transform_params: Dict[str, Any] = Field(default_factory=dict)


class SearchBenchmarkRecord(BaseModel):
    """Standardized search evaluation record separating blind-library vs. de novo discovery."""

    dataset_id: str
    experiment_type: Literal["blind_library_screening", "unconstrained_de_novo"]
    surrogate_name: str
    algorithm: str
    enable_memory: bool
    status: Literal["COMPLETED", "UNSUPPORTED", "FAILED"] = "COMPLETED"
    unsupported_reason: Optional[str] = None
    n_seeds: int = 0
    budget_evaluations: int = 0
    measured_coverage: float = Field(0.0, ge=0.0, le=1.0)
    measured_top1_mean: Optional[float] = None
    measured_top1_ci95: Optional[float] = None
    measured_archive_mean: Optional[float] = None
    measured_archive_ci95: Optional[float] = None
    top5pct_hit_rate: Optional[float] = None
    beats_best_single_rate: Optional[float] = None
    hypervolume_mean: Optional[float] = None
    unique_candidates_per_budget: Optional[float] = None
    paired_p_raw: Optional[float] = None
    paired_p_holm: Optional[float] = None
    wilcoxon_p: Optional[float] = None
    paired_cohens_dz: Optional[float] = None
    comparison_scope: str = "unconditional_all_measured"


class FireProtQualificationReport(BaseModel):
    """Per-endpoint FireProtDB qualification summary (strictly separating ddG and dTm)."""

    endpoint: Literal["ddG", "dTm"]
    source_csv_sha256: str
    total_rows_with_endpoint: int
    curated_rows: int
    uncurated_rows: int
    valid_mapped_rows: int
    excluded_rows: int
    unique_proteins_total: int
    qualified_proteins_count: int
    conflicting_variant_groups: int
    sign_convention: str
    units: str
