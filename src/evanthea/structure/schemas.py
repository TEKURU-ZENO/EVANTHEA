"""Phase 15 Typed Structural Evidence, Provenance, Mapping, QC, Impact, Interaction & Ensemble Schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional, Tuple
from pydantic import BaseModel, Field


class StructuralEvidenceClass(str, Enum):
    """Strict 6-level Phase 15 structural evidence hierarchy."""

    EXPERIMENTAL_STRUCTURE = "EXPERIMENTAL_STRUCTURE"
    PREDICTED_STRUCTURE = "PREDICTED_STRUCTURE"
    TEMPLATE_DERIVED = "TEMPLATE_DERIVED"
    COMPUTED_FEATURE = "COMPUTED_FEATURE"
    INFERRED_FEATURE = "INFERRED_FEATURE"
    UNAVAILABLE = "UNAVAILABLE"


StructureSourceType = Literal[
    "rcsb_pdb_xray",
    "rcsb_pdb_nmr_ensemble",
    "alphafolddb_v6",
    "openmm_amber14_relaxed",
    "openmm_amber14_md_frame",
    "template_threaded",
    "unavailable",
]

QCSuitabilityStatus = Literal["ACCEPT", "WARN", "REJECT"]


class StructureProvenance(BaseModel):
    """Full audit trail for any structural coordinate set or derived computational feature."""

    structure_id: str
    evidence_class: StructuralEvidenceClass
    source_type: StructureSourceType
    accession: Optional[str] = None
    chain_id: str = "A"
    model_index: int = 0
    file_path: Optional[str] = None
    file_sha256: Optional[str] = None
    resolution_angstrom: Optional[float] = None
    experimental_method: Optional[str] = None
    retrieval_or_build_version: str = "phase15_v1"
    preprocessing_steps: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)


class ResidueMappingEntry(BaseModel):
    """Explicit 1-based canonical sequence index <-> PDB residue coordinate mapping."""

    canonical_pos_1based: int = Field(..., gt=0)
    canonical_aa: str = Field(..., min_length=1, max_length=1)
    structure_res_id: Optional[int] = None
    structure_icode: str = ""
    structure_aa: Optional[str] = None
    chain_id: str = "A"
    is_mapped: bool = False
    has_missing_backbone: bool = False
    is_nonstandard_converted: bool = False
    bfactor_or_plddt: Optional[float] = None


class StructureSequenceMapping(BaseModel):
    """Auditable alignment between canonical target sequence and parsed structure chain."""

    structure_id: str
    chain_id: str
    canonical_length: int
    mapped_count: int
    exact_identity_count: int
    sequence_identity: float
    coverage_fraction: float
    canonical_to_struct_resnum: Dict[int, int] = Field(default_factory=dict)
    entries: List[ResidueMappingEntry] = Field(default_factory=list)
    unmapped_regions: List[Tuple[int, int]] = Field(default_factory=list)


class StructuralQCReport(BaseModel):
    """Multi-dimensional structural quality-control assessment without opaque single-number collapse."""

    structure_id: str
    evidence_class: StructuralEvidenceClass
    suitability_status: QCSuitabilityStatus
    sequence_identity: float
    coverage_fraction: float
    resolution_angstrom: Optional[float] = None
    coordinate_integrity_rate: float
    chain_break_count: int = 0
    severe_geometry_anomalies: int = 0
    missing_backbone_residues: int = 0
    mean_confidence: Optional[float] = None  # Explicit None for experimental X-ray/NMR (B-factor != pLDDT)
    confidence_kind: Literal["plddt", "bfactor_only", "none"] = "none"
    has_ligands_or_cofactors: bool = False
    ligand_names: List[str] = Field(default_factory=list)
    assembly_note: str = "primary_chain_extracted"
    warnings: List[str] = Field(default_factory=list)
    exclusion_reasons: List[str] = Field(default_factory=list)


class ResidueEnvironment(BaseModel):
    """Standardized 3D microenvironment descriptor anchored to a canonical 1-based sequence position."""

    canonical_pos_1based: int
    residue_aa: str
    is_mapped: bool
    evidence_class: StructuralEvidenceClass
    phi_deg: Optional[float] = None
    psi_deg: Optional[float] = None
    omega_deg: Optional[float] = None
    secondary_structure: Literal["H", "E", "C", "UNMAPPED"] = "UNMAPPED"
    sasa_angstrom2: Optional[float] = None
    relative_sasa: Optional[float] = None
    exposure_class: Literal["buried", "intermediate", "exposed", "UNMAPPED"] = "UNMAPPED"
    residue_depth_angstrom: Optional[float] = None
    ca_neighbors_8a: int = 0
    heavy_neighbors_5a: int = 0
    local_contact_order: float = 0.0
    hydrophobic_neighbor_fraction: float = 0.0
    polar_neighbor_fraction: float = 0.0
    charged_neighbor_fraction: float = 0.0
    near_ligand_or_cofactor: bool = False
    confidence_plddt: Optional[float] = None


class MutationImpactReport(BaseModel):
    """Mutation-aware structural impact distinguishing WT-context vs Tier-3 OpenMM relaxed hypothesis."""

    variant_id: str
    mutations: List[str]
    scoring_regime: Literal["wt_context_scoring", "relaxed_mutant_model", "independent_predicted_model", "UNAVAILABLE"]
    evidence_class: StructuralEvidenceClass
    mapped_mutation_fraction: float = 0.0
    volume_delta_mean: float = 0.0
    hydrophobicity_delta_mean: float = 0.0
    abs_charge_delta: float = 0.0
    buried_volume_strain: float = 0.0
    packing_compatibility_score: float = 0.0
    hbond_disruption_risk: float = 0.0
    salt_bridge_disruption_risk: float = 0.0
    steric_clash_score: float = 0.0
    secondary_structure_compatibility: float = 0.0
    exposure_mismatch_score: float = 0.0
    # Tier-3 OpenMM AMBER14/OBC2 physics observables (explicit None when relaxation not run)
    amber_energy_delta_kj_mol: Optional[float] = None
    relaxed_local_rmsd_angstrom: Optional[float] = None
    relaxed_clash_count: Optional[int] = None
    structural_plausibility: float = 0.0
    structural_uncertainty: float = 1.0
    limitations: List[str] = Field(default_factory=list)


class StructuralInteractionEdge(BaseModel):
    """Chemically & geometrically qualified residue-residue interaction edge."""

    res1_pos_1based: int
    res2_pos_1based: int
    interaction_type: Literal["hbond", "salt_bridge", "hydrophobic", "aromatic", "disulfide", "steric_clash", "ca_contact"]
    distance_angstrom: float
    evidence_class: StructuralEvidenceClass


class InteractionPerturbationReport(BaseModel):
    """Graph-theoretic summary of local interaction network disruption across mutation sites."""

    mutations: List[str]
    evidence_class: StructuralEvidenceClass
    site_mean_degree: float = 0.0
    site_mean_clustering: float = 0.0
    site_mean_betweenness: float = 0.0
    estimated_contacts_lost: float = 0.0
    estimated_hbonds_perturbed: float = 0.0
    estimated_salt_bridges_perturbed: float = 0.0
    network_preservation_score: float = 1.0
    uncertainty: float = 0.5


class EnsembleSummary(BaseModel):
    """Multi-model NMR, OpenMM Langevin MD, and cross-model structural variability summary."""

    target_id: str
    ensemble_source: Literal["nmr_experimental_models", "openmm_amber14_md", "cross_model_exp_vs_afdb", "single_snapshot"]
    evidence_class: StructuralEvidenceClass
    n_models: int = 1
    mean_pairwise_ca_rmsd: float = 0.0
    per_residue_rmsf: Dict[int, float] = Field(default_factory=dict)
    contact_persistence_mean: float = 1.0
    per_residue_contact_persistence: Dict[int, float] = Field(default_factory=dict)
    per_residue_rsa_std: Dict[int, float] = Field(default_factory=dict)
    conformational_clusters: int = 1
    cross_model_rmsd_exp_vs_afdb: Optional[float] = None


class StructuralVariantDossier(BaseModel):
    """Complete structured evidence dossier produced for top evolved protein variants (Phase 15 -> 17)."""

    variant_id: str
    target_id: str
    mutations: List[str]
    provenance: StructureProvenance
    qc_report: StructuralQCReport
    mutation_impact: MutationImpactReport
    interaction_perturbation: InteractionPerturbationReport
    ensemble_robustness: float
    structural_objectives: Dict[str, Optional[float]] = Field(default_factory=dict)
    structural_uncertainty: float
    limitations: List[str] = Field(default_factory=list)
