"""Typed Pydantic V2 schemas for all six Semantic Evolutionary Memory subsystems."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from evanthea.memory.semantic.ontology import (
    ABLATION_PRESETS,
    EpistasisClass,
    MemoryControlMode,
    MemorySubsystem,
)
from evanthea.memory.semantic.provenance import MemoryEvidenceProvenance


class SemanticMemoryRecord(BaseModel):
    """Generic versioned semantic memory envelope."""

    record_id: str
    subsystem: MemorySubsystem
    provenance: MemoryEvidenceProvenance
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    evidence_count: int = Field(1, ge=1)
    payload: Dict[str, Any] = Field(default_factory=dict)


class MutationEvidence(BaseModel):
    """Context-dependent single-substitution evidence conditioned on sequence background & target."""

    mutation_key: str
    position_1based: int = Field(..., ge=1)
    ref_residue: str = Field(..., min_length=1, max_length=1)
    mut_residue: str = Field(..., min_length=1, max_length=1)
    background_hash: str
    background_mutations: List[str] = Field(default_factory=list)
    raw_delta: float
    normalized_effect: float
    uncertainty: float = Field(0.0, ge=0.0)
    biophysical_deltas: Dict[str, float] = Field(default_factory=dict)
    evidence_count: int = Field(1, ge=1)
    provenance: MemoryEvidenceProvenance


class InteractionEvidence(BaseModel):
    """Pairwise or higher-order epistatic interaction evidence vs. additive expectation."""

    combination_key: str
    order: int = Field(..., ge=2)
    component_mutations: List[str]
    background_hash: str
    expected_additive_effect: float
    observed_combined_effect: float
    epistasis_residual: float
    epistasis_class: EpistasisClass
    supporting_singles_found: int = Field(0, ge=0)
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    evidence_count: int = Field(1, ge=1)
    provenance: MemoryEvidenceProvenance


class LineageEvidence(BaseModel):
    """Trajectory step linking parent -> child mutations, operator applied, feasibility & outcome."""

    trajectory_id: str
    parent_hash: str
    child_hash: str
    parent_mutations: List[str] = Field(default_factory=list)
    added_mutations: List[str] = Field(default_factory=list)
    operator_applied: str
    parent_fitness: float
    child_fitness: float
    delta_fitness: float
    normalized_delta: float
    is_feasible: bool = True
    generation: int = Field(0, ge=0)
    budget_used: int = Field(0, ge=0)
    outcome_label: str = "neutral"
    provenance: MemoryEvidenceProvenance


class PopulationSnapshot(BaseModel):
    """Generational summary of population diversity, entropy, Pareto front & stagnation."""

    generation: int = Field(..., ge=0)
    population_size: int = Field(..., ge=0)
    unique_fraction: float = Field(0.0, ge=0.0, le=1.0)
    mean_hamming_diversity: float = Field(0.0, ge=0.0)
    position_entropy: float = Field(0.0, ge=0.0)
    best_fitness: float = 0.0
    mean_fitness: float = 0.0
    fitness_std: float = 0.0
    pareto_front_size: int = 0
    hypervolume: float = 0.0
    stagnation_streak: int = 0
    collapse_detected: bool = False


class LandscapeRegion(BaseModel):
    """Clustered sequence-neighborhood state capturing local exploitation vs. unexplored potential."""

    region_id: str
    centroid_mutations: List[str] = Field(default_factory=list)
    centroid_hash: str
    anchor_positions: List[int] = Field(default_factory=list)
    sample_count: int = Field(1, ge=1)
    best_fitness: float
    mean_fitness: float
    uncertainty_mean: float = 0.0
    stagnation_score: float = 0.0
    exploration_priority: float = 0.0
    provenance: MemoryEvidenceProvenance


class MemoryRetrievalItem(BaseModel):
    """One ranked evidence item returned by semantic retrieval."""

    evidence_id: str
    subsystem: MemorySubsystem
    summary: str
    score: float
    relevance: float
    provenance_status: str
    payload: Dict[str, Any] = Field(default_factory=dict)


class MemoryRetrievalResult(BaseModel):
    """Explainable retrieval packet traceable to contributing memory records."""

    query_description: str
    target_id: str
    subsystems_queried: List[MemorySubsystem] = Field(default_factory=list)
    items: List[MemoryRetrievalItem] = Field(default_factory=list)
    contributing_evidence_ids: List[str] = Field(default_factory=list)
    provenance_counts: Dict[str, int] = Field(default_factory=dict)
    aggregate_signal: float = 0.0
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    latency_ms: float = Field(0.0, ge=0.0)
    rationale: str = ""
    control_mode_active: MemoryControlMode = "none"


class SemanticMemoryConfig(BaseModel):
    """Configuration controlling which semantic subsystems, controls & frozen weights are active."""

    mode_label: str = "M2_full_semantic_memory"
    target_id: str = "TARGET_PROTEIN"
    assay_property: str = "fitness"
    enable_exact_cache: bool = True
    enable_mutation_memory: bool = True
    enable_interaction_memory: bool = True
    enable_lineage_memory: bool = True
    enable_population_memory: bool = True
    enable_landscape_memory: bool = True
    online_updates: bool = True
    control_mode: MemoryControlMode = "none"
    seed: int = 42

    # Frozen semantic hyperparameters (developed on GFP/GB1, frozen for YAP1)
    mutation_context_weight: float = 0.60
    mutation_same_site_weight: float = 0.40
    mutation_ucb_weight: float = 0.50
    min_observations_for_epistasis: int = 1
    min_supporting_singles_fraction: float = 1.0
    max_interaction_order: int = 3
    epistasis_magnitude_threshold: float = 0.25
    interaction_policy_weight: float = 0.45
    lineage_success_weight: float = 0.30
    lineage_stagnation_penalty: float = 0.25
    diversity_collapse_threshold: float = 0.025
    entropy_collapse_threshold: float = 0.35
    stagnation_generations_trigger: int = 2
    novelty_boost_on_collapse: float = 0.40
    landscape_cluster_radius: int = 2
    uncertainty_discount_alpha: float = 0.30
    top_k_retrieval: int = 8

    @classmethod
    def from_ablation_group(
        cls,
        group_name: str,
        target_id: str = "TARGET_PROTEIN",
        assay_property: str = "fitness",
        seed: int = 42,
    ) -> "SemanticMemoryConfig":
        if group_name not in ABLATION_PRESETS:
            raise ValueError(f"Unknown ablation preset '{group_name}'. Valid: {sorted(ABLATION_PRESETS)}")
        preset = ABLATION_PRESETS[group_name]
        return cls(target_id=target_id, assay_property=assay_property, seed=seed, **preset)
